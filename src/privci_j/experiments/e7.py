"""E7 experiment runner: B3 data-quality corruption scenarios (label leakage, imputation, selection bias)."""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import warnings

from mbi import Domain
import numpy as np
import pandas as pd

from privci_j.benchmarks.data_quality import (
    B3_CORRUPTIONS,
    B3_DEFAULT_STRENGTHS,
    DataQualityScenario,
    b3_scenario_name,
    load_b3_scenario,
)
from privci_j.constraints import load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    base_family,
    build_synthesizer,
    configure_single_thread_env,
    copy_ledger_with_post,
    format_eps_token,
    get_git_commit,
    is_hard_structural,
    is_run_cached,
    load_cached_structure_json,
    load_existing_csv,
    make_config_hash,
    make_csv_row,
    make_process_pool,
    maybe_clear_jax_caches,
    measure_peak_mb_end,
    measure_peak_mb_start,
    merge_and_save_csv,
    method_variant,
    parse_csv_list,
    privcir_supports_constraints,
    resolve_aim_kwargs,
    resolve_config_path,
    resolve_out_dir,
    resolve_privbayes_kwargs,
    write_structure_json,
)
from privci_j.ledger import PrivacyLedger, eps_delta_to_rho
from privci_j.methods.aim import default_workload
from privci_j.methods.base import FitResult
from privci_j.metrics.constraint import evaluate_constraints
from privci_j.metrics.downstream import evaluate_downstream
from privci_j.metrics.fidelity import kl_exact, tvd, tvd_k, tvd_to_clean, workload_error
from privci_j.metrics.structure import summarize_structure
from privci_j.metrics.theory import compute_best_split
from privci_j.models import ProbModel, empirical_marginal
from privci_j.repair import sequential_repair_table

E7_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS

DEFAULT_E7_METHODS: tuple[str, ...] = (
    "privci_mst",
    "mst+repair",
    "mst",
    "privci_aim",
    "aim+repair",
    "aim",
    "privci_privbayes",
    "privbayes+repair",
    "privbayes",
    "prefair_g",
    "privcir",
)


def _is_table_repair_method(method: str) -> bool:
    return (
        method.endswith("+repair")
        or method.endswith("+repair_c3")
        or method.endswith("+decouple")
    )


def resolve_e7_scenario_grid(
    e7_cfg: Mapping[str, Any],
    *,
    datasets: Sequence[str] | None = None,
    corruptions: Sequence[str] | None = None,
    strengths: Sequence[float] | None = None,
) -> list[tuple[str, str, float, list[float]]]:
    """Resolve (source_dataset, corruption, strength, configured_levels) combinations."""
    target_datasets = (
        [str(d).strip().lower() for d in datasets]
        if datasets is not None
        else [str(d).strip().lower() for d in e7_cfg.get("datasets", ["adult", "law"])]
    )
    target_corruptions = (
        [str(c).strip().lower() for c in corruptions]
        if corruptions is not None
        else [str(c).strip().lower() for c in e7_cfg.get("corruptions", B3_CORRUPTIONS)]
    )
    if not target_datasets:
        raise ValueError("No datasets configured or provided for E7.")
    if not target_corruptions:
        raise ValueError("No corruptions configured or provided for E7.")

    by_corr_cfg = e7_cfg.get("strengths_by_corruption") or {}
    fallback_strengths = e7_cfg.get("strengths")

    grid: list[tuple[str, str, float, list[float]]] = []
    for ds in target_datasets:
        for corr in target_corruptions:
            if corr not in B3_CORRUPTIONS:
                raise ValueError(
                    f"Unknown B3 corruption {corr!r}; expected one of {B3_CORRUPTIONS}."
                )
            if strengths is not None:
                levels = [float(s) for s in strengths]
            elif corr in by_corr_cfg and by_corr_cfg[corr]:
                levels = [float(s) for s in by_corr_cfg[corr]]
            elif fallback_strengths:
                levels = [float(s) for s in fallback_strengths]
            else:
                levels = [float(s) for s in B3_DEFAULT_STRENGTHS[corr]]
            for q in levels:
                grid.append((ds, corr, float(q), list(levels)))
    return grid


def _evaluate_and_emit(
    *,
    scenario: DataQualityScenario,
    method: str,
    variant: str,
    eps: float,
    delta: float,
    rho: float,
    seed: int,
    run_id: str,
    synth_df: pd.DataFrame,
    model: ProbModel | None,
    structure: dict[str, Any],
    ledger: PrivacyLedger,
    timings: Mapping[str, float],
    peak_mem_mb: float,
    unconstrained_structure: Mapping[str, Any] | None,
    workload: Sequence[Any],
    classifiers: Sequence[str],
    repair_fallback_rates: Mapping[str, float] | None,
    repair_logs: list[dict[str, Any]] | None,
    config_hash: str,
    git_commit: str,
    max_exact_cells: int = 1_000_000,
    track_memory: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dom: Domain = scenario.domain
    c = scenario.constraint
    constraints = (c,)
    n_train = scenario.n_corrupt
    is_structural = is_hard_structural(method)
    is_repair_table = _is_table_repair_method(method)
    fam = base_family(method)

    ledger.assert_within_budget()
    rho_spent = float(ledger.spent)
    if math.isfinite(rho) and rho_spent > rho + 1e-12:
        raise RuntimeError(
            f"Budget exceeded for {run_id}: rho_spent={rho_spent:.12g} > rho={rho:.12g}."
        )

    model_for_cmi = None if is_repair_table else model
    ci_eval = evaluate_constraints(
        constraints,
        synth_df=synth_df,
        domain=dom,
        model=model_for_cmi,
        seed=seed,
    )
    c_stats = ci_eval["per_constraint"][c.name]
    if is_structural and float(c_stats["model_cmi"]) > 1e-8:
        raise RuntimeError(
            f"Structural method {method} violated CI '{c.name}' on {run_id}: "
            f"model_cmi={c_stats['model_cmi']:.3e} > 1e-8."
        )

    max_k = min(3, len(dom.attrs))
    tvd_clean_vals = {
        str(k): tvd_to_clean(scenario.clean_train.df, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    tvd_clean_vals["workload"] = workload_error(
        scenario.clean_train.df, synth_df, dom, workload
    )
    tvd_clean_vals["target_pair"] = tvd(
        empirical_marginal(scenario.clean_train.df, dom, (scenario.attr_a, scenario.attr_b)),
        empirical_marginal(synth_df, dom, (scenario.attr_a, scenario.attr_b)),
    )
    tvd_corrupt_2 = tvd_k(scenario.corrupt_train.df, synth_df, dom, 2, seed=seed)

    kl_clean_val: float | None = None
    if model_for_cmi is not None and dom.size() <= max_exact_cells:
        cand_clean = kl_exact(
            scenario.clean_train.df, model_for_cmi, dom, max_cells=max_exact_cells
        )
        if cand_clean is not None and math.isfinite(cand_clean):
            kl_clean_val = float(cand_clean)

    downstream_res = (
        evaluate_downstream(
            synth_df,
            scenario.clean_test.df,
            dom,
            scenario.spec,
            classifiers=classifiers,
            seed=seed,
        )
        if classifiers and scenario.spec.ml
        else {}
    )

    compute_mi_sum = fam in ("mst", "prefair", "privcir") and not is_repair_table
    struct_summary = summarize_structure(
        structure,
        unconstrained_structure=unconstrained_structure,
        real_df=scenario.corrupt_train.df if compute_mi_sum else None,
        domain=dom if compute_mi_sum else None,
    )

    rows: list[dict[str, Any]] = []

    def _add(metric: str, metric_key: str, val: float) -> None:
        rows.append(
            make_csv_row(
                experiment="e7",
                benchmark="B3",
                dataset=scenario.name,
                constraint_set=c.name,
                method=method,
                variant=variant,
                eps=eps,
                delta=delta,
                rho=rho,
                n_frac=1.0,
                n_train=n_train,
                seed=seed,
                fold=int(scenario.fold),
                metric=metric,
                metric_key=metric_key,
                value=val,
                run_id=run_id,
            )
        )

    for k_str, v in tvd_clean_vals.items():
        _add("tvd_to_clean", k_str, v)
    _add("tvd_k", "2", tvd_corrupt_2)
    if kl_clean_val is not None:
        _add("kl_exact", "clean", kl_clean_val)

    if not is_repair_table and "model_cmi" in c_stats:
        _add("model_cmi", c.name, float(c_stats["model_cmi"]))
    _add("table_cmi", c.name, float(c_stats["table_cmi"]))
    _add("cmi_floor", c.name, float(c_stats["cmi_floor"]))
    _add("ci_pvalue", c.name, float(c_stats["ci_pvalue"]))
    _add("clean_cmi", c.name, float(scenario.clean_cmi))
    _add("corrupt_cmi", c.name, float(scenario.corrupt_cmi))

    for clf_name, dres in downstream_res.items():
        _add("auc", clf_name, dres.auc)
        _add("acc", clf_name, dres.acc)
        _add("dp_gap", clf_name, dres.dp_gap)
        _add("eo_gap", clf_name, dres.eo_gap)

    _add("n_rejected_total", "all", float(struct_summary["n_rejected_total"]))
    if "jaccard_vs_unconstrained" in struct_summary:
        _add("jaccard_vs_unconstrained", "all", float(struct_summary["jaccard_vs_unconstrained"]))
    if compute_mi_sum and "mi_sum" in struct_summary:
        _add("mi_sum", "all", float(struct_summary["mi_sum"]))

    if repair_fallback_rates is not None:
        for fk, fv in repair_fallback_rates.items():
            _add("repair_fallback_rate", fk, float(fv))

    _add("rho_spent", "ledger", rho_spent)
    for phase, t_val in timings.items():
        _add("runtime_s", str(phase), float(t_val))
    if track_memory:
        _add("peak_mem_mb", "total", float(peak_mem_mb))

    payload: dict[str, Any] = {
        "run_id": run_id,
        "experiment": "e7",
        "benchmark": "B3",
        "dataset": scenario.name,
        "source_dataset": scenario.source_dataset,
        "corruption": scenario.corruption,
        "strength": float(scenario.strength),
        "severity": scenario.severity,
        "attr_a": scenario.attr_a,
        "attr_b": scenario.attr_b,
        "attr_z": list(scenario.attr_z),
        "n_clean": int(scenario.n_clean),
        "n_corrupt": int(scenario.n_corrupt),
        "clean_cmi": float(scenario.clean_cmi),
        "corrupt_cmi": float(scenario.corrupt_cmi),
        "constraint_set": c.name,
        "constraints": [c.to_dict()],
        "method": method,
        "variant": variant,
        "fold": int(scenario.fold),
        "n_frac": 1.0,
        "n_train": int(n_train),
        "seed": int(seed),
        "eps": None if math.isinf(eps) else float(eps),
        "delta": float(delta),
        "rho": None if math.isinf(rho) else float(rho),
        "domain": {attr: int(dom[attr]) for attr in dom.attrs},
        "scopes": structure.get("scopes", []),
        "edges": structure.get("edges", []),
        "dag_parents": structure.get("dag_parents"),
        "side": structure.get("side", {}),
        "n_rejected_total": int(structure.get("n_rejected_total", 0)),
        "repair_logs": repair_logs,
        "ledger": ledger.to_dict(),
        "timings": {str(k): float(v) for k, v in timings.items()},
        "peak_mem_mb": float(peak_mem_mb),
        "metrics_summary": {
            "tvd_to_clean_2": float(tvd_clean_vals.get("2", tvd_clean_vals["1"])),
            "tvd_to_clean_workload": float(tvd_clean_vals["workload"]),
            "kl_exact_clean": kl_clean_val,
            "table_cmi": float(c_stats["table_cmi"]),
            "model_cmi": (
                float(c_stats["model_cmi"])
                if "model_cmi" in c_stats and not is_repair_table
                else None
            ),
            "downstream": {k: v.to_dict() for k, v in downstream_res.items()},
        },
        "config_hash": config_hash,
        "git_commit": git_commit,
    }
    return rows, payload


def _emit_reference_rows(
    *,
    scenario: DataQualityScenario,
    ref_method: str,
    ref_df: pd.DataFrame,
    ref_cmi: float,
    seed: int,
    run_id: str,
    workload: Sequence[Any],
    classifiers: Sequence[str],
    config_hash: str,
    git_commit: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dom = scenario.domain
    c = scenario.constraint
    tvd2_clean = tvd_to_clean(scenario.clean_train.df, ref_df, dom, 2, seed=seed)
    w_clean = workload_error(scenario.clean_train.df, ref_df, dom, workload)
    target_pair_clean = tvd(
        empirical_marginal(scenario.clean_train.df, dom, (scenario.attr_a, scenario.attr_b)),
        empirical_marginal(ref_df, dom, (scenario.attr_a, scenario.attr_b)),
    )
    downstream_res = (
        evaluate_downstream(
            ref_df,
            scenario.clean_test.df,
            dom,
            scenario.spec,
            classifiers=classifiers,
            seed=seed,
        )
        if classifiers and scenario.spec.ml
        else {}
    )

    rows: list[dict[str, Any]] = []

    def _add(metric: str, metric_key: str, val: float) -> None:
        rows.append(
            make_csv_row(
                experiment="e7",
                benchmark="B3",
                dataset=scenario.name,
                constraint_set=c.name,
                method=ref_method,
                variant="reference",
                eps=float("inf"),
                delta=0.0,
                rho=float("inf"),
                n_frac=1.0,
                n_train=len(ref_df),
                seed=seed,
                fold=int(scenario.fold),
                metric=metric,
                metric_key=metric_key,
                value=val,
                run_id=run_id,
            )
        )

    _add("tvd_to_clean", "2", tvd2_clean)
    _add("tvd_to_clean", "workload", w_clean)
    _add("tvd_to_clean", "target_pair", target_pair_clean)
    _add("table_cmi", c.name, float(ref_cmi))
    _add("clean_cmi", c.name, float(scenario.clean_cmi))
    _add("corrupt_cmi", c.name, float(scenario.corrupt_cmi))
    for clf_name, dres in downstream_res.items():
        _add("auc", clf_name, dres.auc)
        _add("acc", clf_name, dres.acc)
        _add("dp_gap", clf_name, dres.dp_gap)
        _add("eo_gap", clf_name, dres.eo_gap)

    payload: dict[str, Any] = {
        "run_id": run_id,
        "experiment": "e7",
        "benchmark": "B3",
        "dataset": scenario.name,
        "source_dataset": scenario.source_dataset,
        "corruption": scenario.corruption,
        "strength": float(scenario.strength),
        "severity": scenario.severity,
        "method": ref_method,
        "variant": "reference",
        "fold": int(scenario.fold),
        "seed": int(seed),
        "clean_cmi": float(scenario.clean_cmi),
        "corrupt_cmi": float(scenario.corrupt_cmi),
        "config_hash": config_hash,
        "git_commit": git_commit,
    }
    return rows, payload


def run_e7_cell(
    scenario: DataQualityScenario,
    *,
    methods: Sequence[str],
    eps: float,
    delta: float,
    seed: int,
    classifiers: Sequence[str] = ("lr", "xgb"),
    aim_kwargs: Mapping[str, Any] | None = None,
    mst_kwargs: Mapping[str, Any] | None = None,
    privbayes_kwargs: Mapping[str, Any] | None = None,
    privcir_kwargs: Mapping[str, Any] | None = None,
    config_hash: str,
    git_commit: str,
    structures_dir: Path,
    overwrite: bool = False,
    cached_run_ids: set[str] | None = None,
    max_exact_cells: int = 1_000_000,
    track_memory: bool = True,
) -> tuple[list[dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    """Run all requested E7 methods for one (B3 scenario, eps, seed) cell."""
    dom = scenario.domain
    c = scenario.constraint
    constraints = (c,)
    n_train = scenario.n_corrupt
    rho = eps_delta_to_rho(float(eps), float(delta))
    eps_tok = format_eps_token(eps)
    cached = cached_run_ids or set()

    method_list: list[str] = []
    for raw_m in methods:
        m_norm = str(raw_m).strip().lower()
        if m_norm == "privcir" and not privcir_supports_constraints(constraints):
            warnings.warn(
                f"Skipping privcir on {scenario.name}: PrivCIR requires singleton X and Y.",
                UserWarning,
                stacklevel=2,
            )
            continue
        method_list.append(m_norm)

    run_ids = {
        m: f"e7_B3_{scenario.name}_f{scenario.fold}_e{eps_tok}_s{int(seed)}_{m}_{method_variant(m)}"
        for m in method_list
    }
    uncached = [
        m
        for m in method_list
        if not is_run_cached(
            run_ids[m],
            structures_dir,
            cached,
            overwrite,
            expected_config_hash=config_hash,
        )
    ]

    ref_ids = {
        "clean_real": f"e7_B3_{scenario.name}_f{scenario.fold}_s{int(seed)}_clean_real_reference",
        "corrupt_real": f"e7_B3_{scenario.name}_f{scenario.fold}_s{int(seed)}_corrupt_real_reference",
    }
    uncached_refs = [
        rm
        for rm, r_rid in ref_ids.items()
        if not is_run_cached(
            r_rid,
            structures_dir,
            cached,
            overwrite,
            expected_config_hash=config_hash,
        )
    ]

    if not uncached and not uncached_refs:
        return [], []

    ak = resolve_aim_kwargs(aim_kwargs, len(dom.attrs))
    mk = dict(mst_kwargs or {})
    pbk = resolve_privbayes_kwargs(privbayes_kwargs, len(dom.attrs))
    pck = dict(privcir_kwargs or {})
    aim_degree = int(ak.get("degree", 3))
    aim_max_cells = int(ak.get("max_cells", 10_000))
    workload = default_workload(dom, degree=aim_degree, max_cells=aim_max_cells)

    all_rows: list[dict[str, Any]] = []
    all_payloads: list[tuple[Path, dict[str, Any]]] = []

    for ref_m in uncached_refs:
        ref_df = scenario.clean_train.df if ref_m == "clean_real" else scenario.corrupt_train.df
        ref_cmi = scenario.clean_cmi if ref_m == "clean_real" else scenario.corrupt_cmi
        r_rows, r_pay = _emit_reference_rows(
            scenario=scenario,
            ref_method=ref_m,
            ref_df=ref_df,
            ref_cmi=ref_cmi,
            seed=int(seed),
            run_id=ref_ids[ref_m],
            workload=workload,
            classifiers=classifiers,
            config_hash=config_hash,
            git_commit=git_commit,
        )
        all_rows.extend(r_rows)
        all_payloads.append((structures_dir / f"{ref_ids[ref_m]}.json", r_pay))

    if not uncached:
        return all_rows, all_payloads

    base_cache: dict[str, tuple[FitResult, pd.DataFrame, float, float]] = {}
    unc_structures: dict[str, Mapping[str, Any]] = {}

    for fam in ("mst", "aim", "privbayes"):
        fam_base_methods = {fam, f"{fam}+repair", f"{fam}+decouple"}
        need_base = any(m in fam_base_methods for m in uncached)
        base_rid = (
            f"e7_B3_{scenario.name}_f{scenario.fold}_e{eps_tok}_s{int(seed)}_{fam}_unconstrained"
        )
        base_json_path = structures_dir / f"{base_rid}.json"
        if not need_base and base_json_path.is_file():
            loaded_unc = load_cached_structure_json(
                base_json_path, expected_config_hash=config_hash
            )
            if loaded_unc is not None:
                unc_structures[fam] = loaded_unc
                continue
        if not need_base:
            continue

        mem_state = measure_peak_mb_start(track_memory)
        base_synth = build_synthesizer(
            fam,
            aim_kwargs=ak,
            mst_kwargs=mk,
            privbayes_kwargs=pbk,
            privcir_kwargs=pck,
        )
        base_res = base_synth.fit(scenario.corrupt_train, dom, [], rho, int(seed))
        t_s0 = time.perf_counter()
        base_synth_df = base_res.sample(n_train)
        t_base_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        base_cache[fam] = (base_res, base_synth_df, t_base_sample, peak_mb)
        unc_structures[fam] = base_res.structure

    for m in uncached:
        rid = run_ids[m]
        variant = method_variant(m)
        fam = base_family(m)

        if m in ("mst", "aim", "privbayes"):
            base_res, base_synth_df, t_base_sample, peak_mb = base_cache[fam]
            timings = dict(base_res.timings)
            timings["sample"] = float(t_base_sample)
            timings["total"] = float(timings.get("total", 0.0)) + float(t_base_sample)
            rows, payload = _evaluate_and_emit(
                scenario=scenario,
                method=m,
                variant=variant,
                eps=float(eps),
                delta=float(delta),
                rho=float(rho),
                seed=int(seed),
                run_id=rid,
                synth_df=base_synth_df,
                model=base_res.model,
                structure=dict(base_res.structure),
                ledger=base_res.ledger,
                timings=timings,
                peak_mem_mb=peak_mb,
                unconstrained_structure=base_res.structure,
                workload=workload,
                classifiers=classifiers,
                repair_fallback_rates=None,
                repair_logs=None,
                config_hash=config_hash,
                git_commit=git_commit,
                max_exact_cells=max_exact_cells,
                track_memory=track_memory,
            )
            all_rows.extend(rows)
            all_payloads.append((structures_dir / f"{rid}.json", payload))
            continue

        if m.endswith("+repair"):
            base_res, base_synth_df, t_base_sample, peak_mb = base_cache[fam]
            repair_rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), 0x52455041])
            )
            t_r0 = time.perf_counter()
            rep_df, rep_logs = sequential_repair_table(
                base_synth_df,
                constraints,
                method="optimal",
                cycles=1,
                n=n_train,
                domain=dom,
                rng=repair_rng,
            )
            t_repair = time.perf_counter() - t_r0

            timings = dict(base_res.timings)
            timings["repair"] = float(t_repair)
            timings["sample"] = float(t_base_sample) + float(t_repair)
            timings["total"] = (
                float(timings.get("total", 0.0)) + float(t_base_sample) + float(t_repair)
            )
            rep_structure = dict(base_res.structure)
            rep_structure["repair_method"] = "optimal"
            rep_structure["repair_constraints"] = [c.name]
            rep_ledger = copy_ledger_with_post(base_res.ledger, "post_optimal")

            last_log = rep_logs[-1] if rep_logs else {}
            denom = float(max(1, int(last_log.get("n_rows", n_train))))
            fb_rates = {
                "xz": float(last_log.get("fallback_xz", 0)) / denom,
                "z": float(last_log.get("fallback_z", 0)) / denom,
                "global": float(last_log.get("fallback_global", 0)) / denom,
            }

            rows, payload = _evaluate_and_emit(
                scenario=scenario,
                method=m,
                variant=variant,
                eps=float(eps),
                delta=float(delta),
                rho=float(rho),
                seed=int(seed),
                run_id=rid,
                synth_df=rep_df,
                model=None,
                structure=rep_structure,
                ledger=rep_ledger,
                timings=timings,
                peak_mem_mb=peak_mb,
                unconstrained_structure=base_res.structure,
                workload=workload,
                classifiers=classifiers,
                repair_fallback_rates=fb_rates,
                repair_logs=rep_logs,
                config_hash=config_hash,
                git_commit=git_commit,
                max_exact_cells=max_exact_cells,
                track_memory=track_memory,
            )
            all_rows.extend(rows)
            all_payloads.append((structures_dir / f"{rid}.json", payload))
            continue

        if m.endswith("+decouple"):
            base_res, base_synth_df, t_base_sample, peak_mb = base_cache[fam]
            decouple_rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), 0x4445434F])
            )
            t_d0 = time.perf_counter()
            sides: dict[str, dict[str, str]] = {}
            free_cols = c.free_attrs(dom.attrs)
            if len(free_cols) <= 16:
                sides[c.name] = compute_best_split(base_synth_df, dom, c).side
            dec_df, dec_logs = sequential_repair_table(
                base_synth_df,
                constraints,
                method="decouple",
                cycles=1,
                n=n_train,
                domain=dom,
                sides=sides,
                rng=decouple_rng,
            )
            t_decouple = time.perf_counter() - t_d0

            timings = dict(base_res.timings)
            timings["repair"] = float(t_decouple)
            timings["sample"] = float(t_base_sample) + float(t_decouple)
            timings["total"] = (
                float(timings.get("total", 0.0)) + float(t_base_sample) + float(t_decouple)
            )
            dec_structure = dict(base_res.structure)
            dec_structure["repair_method"] = "decouple"
            dec_structure["repair_constraints"] = [c.name]
            dec_structure["side"] = dict(sides.get(c.name, {}))
            dec_ledger = copy_ledger_with_post(base_res.ledger, "post_decouple")

            rows, payload = _evaluate_and_emit(
                scenario=scenario,
                method=m,
                variant=variant,
                eps=float(eps),
                delta=float(delta),
                rho=float(rho),
                seed=int(seed),
                run_id=rid,
                synth_df=dec_df,
                model=None,
                structure=dec_structure,
                ledger=dec_ledger,
                timings=timings,
                peak_mem_mb=peak_mb,
                unconstrained_structure=base_res.structure,
                workload=workload,
                classifiers=classifiers,
                repair_fallback_rates=None,
                repair_logs=dec_logs,
                config_hash=config_hash,
                git_commit=git_commit,
                max_exact_cells=max_exact_cells,
                track_memory=track_memory,
            )
            all_rows.extend(rows)
            all_payloads.append((structures_dir / f"{rid}.json", payload))
            continue

        mem_state = measure_peak_mb_start(track_memory)
        synth = build_synthesizer(
            m,
            aim_kwargs=ak,
            mst_kwargs=mk,
            privbayes_kwargs=pbk,
            privcir_kwargs=pck,
        )
        res = synth.fit(scenario.corrupt_train, dom, constraints, rho, int(seed))
        t_s0 = time.perf_counter()
        synth_df = res.sample(n_train)
        t_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        unc_key = "mst" if fam in ("prefair", "privcir") else fam
        timings = dict(res.timings)
        timings["sample"] = float(t_sample)
        timings["total"] = float(timings.get("total", 0.0)) + float(t_sample)

        rows, payload = _evaluate_and_emit(
            scenario=scenario,
            method=m,
            variant=variant,
            eps=float(eps),
            delta=float(delta),
            rho=float(rho),
            seed=int(seed),
            run_id=rid,
            synth_df=synth_df,
            model=res.model,
            structure=dict(res.structure),
            ledger=res.ledger,
            timings=timings,
            peak_mem_mb=peak_mb,
            unconstrained_structure=unc_structures.get(unc_key),
            workload=workload,
            classifiers=classifiers,
            repair_fallback_rates=None,
            repair_logs=None,
            config_hash=config_hash,
            git_commit=git_commit,
            max_exact_cells=max_exact_cells,
            track_memory=track_memory,
        )
        all_rows.extend(rows)
        all_payloads.append((structures_dir / f"{rid}.json", payload))

    return all_rows, all_payloads


def _worker_init() -> None:
    configure_single_thread_env()


def _run_cell_worker(task: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    cfg = task["cfg"]
    repo_root = Path(task["repo_root"])
    seed = int(task["seed"])
    scenario = load_b3_scenario(
        cfg,
        str(task["source_dataset"]),
        int(task["fold"]),
        str(task["corruption"]),
        float(task["strength"]),
        seed=seed,
        repo_root=repo_root,
        strict_domain=True,
        configured_levels=task["configured_levels"],
    )
    rows, payloads = run_e7_cell(
        scenario,
        methods=task["methods"],
        eps=float(task["eps"]),
        delta=float(task["delta"]),
        seed=seed,
        classifiers=task["classifiers"],
        aim_kwargs=task["aim_kwargs"],
        mst_kwargs=task["mst_kwargs"],
        privbayes_kwargs=task["privbayes_kwargs"],
        privcir_kwargs=task["privcir_kwargs"],
        config_hash=str(task["config_hash"]),
        git_commit=str(task["git_commit"]),
        structures_dir=Path(task["structures_dir"]),
        overwrite=bool(task["overwrite"]),
        cached_run_ids=set(task["cached_run_ids"]),
        max_exact_cells=int(task["max_exact_cells"]),
        track_memory=bool(task["track_memory"]),
    )
    maybe_clear_jax_caches()
    return rows, [(str(p), pay) for p, pay in payloads]


def run_e7(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    corruptions: Sequence[str] | None = None,
    strengths: Sequence[float] | None = None,
    folds: Sequence[int] | None = None,
    methods: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    workers: int = 1,
    overwrite: bool = False,
    track_memory: bool | None = None,
) -> Path:
    """Run E7 across configured B3 data-quality scenarios, folds, epsilons, and seeds."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}
    e7_cfg = cfg.get("e7") or {}

    scenario_grid = resolve_e7_scenario_grid(
        e7_cfg,
        datasets=datasets,
        corruptions=corruptions,
        strengths=strengths,
    )
    target_folds = (
        [int(f) for f in folds]
        if folds is not None
        else [int(f) for f in e7_cfg.get("folds", [1])]
    )
    target_methods = (
        [str(m).strip().lower() for m in methods]
        if methods is not None
        else [str(m).strip().lower() for m in e7_cfg.get("methods", DEFAULT_E7_METHODS)]
    )
    target_eps = (
        [float(e) for e in eps_list]
        if eps_list is not None
        else [float(e) for e in e7_cfg.get("eps", exp_cfg.get("eps", [0.5, 5.0]))]
    )
    target_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in e7_cfg.get("seeds", exp_cfg.get("seeds", [0, 1]))]
    )

    delta = float(e7_cfg.get("delta", exp_cfg.get("delta", 1e-9)))
    classifiers = [str(c) for c in e7_cfg.get("classifiers", ["lr", "xgb"])]
    aim_kwargs = dict(e7_cfg.get("aim") or {})
    mst_kwargs = dict(e7_cfg.get("mst") or {})
    privbayes_kwargs = dict(e7_cfg.get("privbayes") or {})
    privcir_kwargs = dict(e7_cfg.get("privcir") or {})
    max_exact_cells = int(e7_cfg.get("max_exact_cells", 1_000_000))
    use_track_memory = (
        bool(track_memory)
        if track_memory is not None
        else bool(e7_cfg.get("track_memory", True))
    )

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e7.csv"

    existing_df = load_existing_csv(csv_path, E7_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )

    config_hash = make_config_hash(cfg, experiment="e7")
    git_commit = get_git_commit(repo_root)

    tasks: list[tuple[str, str, float, list[float], int, float, int]] = []
    for ds_name, corr, q_val, levels in scenario_grid:
        sc_name = b3_scenario_name(ds_name, corr, q_val)
        for fold in target_folds:
            for eps_val in target_eps:
                eps_tok = format_eps_token(eps_val)
                for seed_val in target_seeds:
                    rids = [
                        f"e7_B3_{sc_name}_f{fold}_e{eps_tok}_s{seed_val}_{m}_{method_variant(m)}"
                        for m in target_methods
                    ] + [
                        f"e7_B3_{sc_name}_f{fold}_s{seed_val}_clean_real_reference",
                        f"e7_B3_{sc_name}_f{fold}_s{seed_val}_corrupt_real_reference",
                    ]
                    if not all(
                        is_run_cached(
                            rid,
                            structures_dir,
                            cached_run_ids,
                            overwrite,
                            expected_config_hash=config_hash,
                        )
                        for rid in rids
                    ):
                        tasks.append(
                            (ds_name, corr, float(q_val), levels, int(fold), float(eps_val), int(seed_val))
                        )

    if not tasks:
        if not csv_path.is_file():
            merge_and_save_csv(csv_path, existing_df, [], columns=E7_CSV_COLUMNS)
        return csv_path

    configure_single_thread_env()
    if workers == 1:
        for ds_name, corr, q_val, levels, fold, eps_val, seed_val in tasks:
            scenario = load_b3_scenario(
                cfg,
                ds_name,
                fold,
                corr,
                q_val,
                seed=seed_val,
                repo_root=repo_root,
                strict_domain=True,
                configured_levels=levels,
            )
            rows, payloads = run_e7_cell(
                scenario,
                methods=target_methods,
                eps=eps_val,
                delta=delta,
                seed=seed_val,
                classifiers=classifiers,
                aim_kwargs=aim_kwargs,
                mst_kwargs=mst_kwargs,
                privbayes_kwargs=privbayes_kwargs,
                privcir_kwargs=privcir_kwargs,
                config_hash=config_hash,
                git_commit=git_commit,
                structures_dir=structures_dir,
                overwrite=overwrite,
                cached_run_ids=cached_run_ids,
                max_exact_cells=max_exact_cells,
                track_memory=use_track_memory,
            )
            for jpath, payload in payloads:
                write_structure_json(jpath, payload)
                cached_run_ids.add(str(payload["run_id"]))
            if rows:
                existing_df = merge_and_save_csv(
                    csv_path, existing_df, rows, columns=E7_CSV_COLUMNS
                )
            maybe_clear_jax_caches()
    else:
        payload_tasks = [
            {
                "cfg": cfg,
                "repo_root": str(repo_root),
                "source_dataset": ds_name,
                "corruption": corr,
                "strength": float(q_val),
                "configured_levels": levels,
                "fold": int(fold),
                "eps": float(eps_val),
                "delta": delta,
                "seed": int(seed_val),
                "methods": target_methods,
                "classifiers": classifiers,
                "aim_kwargs": aim_kwargs,
                "mst_kwargs": mst_kwargs,
                "privbayes_kwargs": privbayes_kwargs,
                "privcir_kwargs": privcir_kwargs,
                "config_hash": config_hash,
                "git_commit": git_commit,
                "structures_dir": str(structures_dir),
                "overwrite": overwrite,
                "cached_run_ids": sorted(cached_run_ids),
                "max_exact_cells": max_exact_cells,
                "track_memory": use_track_memory,
            }
            for ds_name, corr, q_val, levels, fold, eps_val, seed_val in tasks
        ]
        with make_process_pool(int(workers), initializer=_worker_init) as pool:
            futures = [pool.submit(_run_cell_worker, t) for t in payload_tasks]
            for fut in as_completed(futures):
                rows, payloads = fut.result()
                for jpath_str, payload in payloads:
                    write_structure_json(Path(jpath_str), payload)
                    cached_run_ids.add(str(payload["run_id"]))
                if rows:
                    existing_df = merge_and_save_csv(
                        csv_path, existing_df, rows, columns=E7_CSV_COLUMNS
                    )

    if not csv_path.is_file():
        merge_and_save_csv(csv_path, existing_df, [], columns=E7_CSV_COLUMNS)

    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run E7 B3 data-quality corruption scenarios."
    )
    parser.add_argument("--config", type=str, default="config/journal/fast.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--corruptions", type=str, default=None)
    parser.add_argument("--strengths", type=str, default=None)
    parser.add_argument("--folds", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    parser.add_argument("--eps", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-track-memory", action="store_true")
    args = parser.parse_args(argv)

    datasets = parse_csv_list(args.datasets)
    corruptions = parse_csv_list(args.corruptions)
    strengths_raw = parse_csv_list(args.strengths)
    strengths = [float(s) for s in strengths_raw] if strengths_raw is not None else None
    folds_raw = parse_csv_list(args.folds)
    folds = [int(f) for f in folds_raw] if folds_raw is not None else None
    methods = parse_csv_list(args.methods)
    eps_raw = parse_csv_list(args.eps)
    eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
    seeds_raw = parse_csv_list(args.seeds)
    seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

    out_csv = run_e7(
        args.config,
        out_dir=args.out_dir,
        datasets=datasets,
        corruptions=corruptions,
        strengths=strengths,
        folds=folds,
        methods=methods,
        eps_list=eps_list,
        seeds=seeds,
        workers=int(args.workers),
        overwrite=args.overwrite,
        track_memory=(False if args.no_track_memory else None),
    )
    print(f"E7 complete: {out_csv}")


if __name__ == "__main__":
    main()
