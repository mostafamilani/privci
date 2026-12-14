"""E5 experiment runner: multi-constraint structural enforcement vs. sequential repair (B2)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import as_completed
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import warnings

from mbi import Domain
import numpy as np
import pandas as pd

from privci_j.benchmarks.multi_ci import (
    MultiCIScenario,
    generate_b2_synthetic_scenario,
    load_b2_real_scenario,
    max_b2_constraints,
)
from privci_j.constraints import load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    base_family,
    build_synthesizer,
    configure_single_thread_env,
    copy_ledger_with_post,
    deterministic_seed_token,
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
from privci_j.metrics.fidelity import tvd_k, workload_error
from privci_j.metrics.structure import summarize_structure
from privci_j.metrics.theory import compute_best_split
from privci_j.models import ProbModel
from privci_j.repair import sequential_repair_table

E5_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS

DEFAULT_E5_METHODS: tuple[str, ...] = (
    "privci_mst",
    "mst+repair",
    "mst+repair_c3",
    "mst+decouple",
    "mst",
    "privci_aim",
    "aim+repair",
    "aim+repair_c3",
    "aim+decouple",
    "aim",
    "privci_privbayes",
    "privbayes+repair",
    "privbayes+repair_c3",
    "privbayes+decouple",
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


def _evaluate_and_emit(
    *,
    scenario: MultiCIScenario,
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
    track_memory: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dom: Domain = scenario.domain
    constraints = scenario.constraints
    n_train = len(scenario.train.df)
    is_structural = is_hard_structural(method)
    is_repair_table = _is_table_repair_method(method)
    fam = base_family(method)
    c_set_label = f"k{scenario.n_constraints}"

    ledger.assert_within_budget()
    rho_spent = float(ledger.spent)
    if rho_spent > rho + 1e-12:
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
    for c in constraints:
        c_stats = ci_eval["per_constraint"][c.name]
        if is_structural and float(c_stats["model_cmi"]) > 1e-8:
            raise RuntimeError(
                f"Structural method {method} violated CI '{c.name}' on {run_id}: "
                f"model_cmi={c_stats['model_cmi']:.3e} > 1e-8."
            )

    max_k = min(3, len(dom.attrs))
    tvd_train_vals = {
        str(k): tvd_k(scenario.train.df, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    w_err = workload_error(scenario.train.df, synth_df, dom, workload)

    downstream_res = (
        evaluate_downstream(
            synth_df,
            scenario.test.df,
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
        real_df=scenario.train.df if compute_mi_sum else None,
        domain=dom if compute_mi_sum else None,
    )

    rows: list[dict[str, Any]] = []

    def _add(metric: str, metric_key: str, val: float) -> None:
        rows.append(
            make_csv_row(
                experiment="e5",
                benchmark="B2",
                dataset=scenario.dataset,
                constraint_set=c_set_label,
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

    for k_str, v in tvd_train_vals.items():
        _add("tvd_k", k_str, v)
    _add("workload_err", "all", w_err)

    excess_vals: list[float] = []
    floor_vals: list[float] = []
    for c in constraints:
        c_stats = ci_eval["per_constraint"][c.name]
        if not is_repair_table and "model_cmi" in c_stats:
            _add("model_cmi", c.name, float(c_stats["model_cmi"]))
        t_cmi = float(c_stats["table_cmi"])
        c_fl = float(c_stats["cmi_floor"])
        ex_cmi = max(0.0, t_cmi - c_fl)
        excess_vals.append(ex_cmi)
        floor_vals.append(c_fl)
        _add("table_cmi", c.name, t_cmi)
        _add("cmi_floor", c.name, c_fl)
        _add("excess_table_cmi", c.name, ex_cmi)
        _add("ci_pvalue", c.name, float(c_stats["ci_pvalue"]))

    _add("max_table_cmi", "all", float(ci_eval["max_table_cmi"]))
    _add("max_excess_table_cmi", "all", float(max(excess_vals)) if excess_vals else 0.0)
    _add("max_cmi_floor", "all", float(max(floor_vals)) if floor_vals else 0.0)
    if not is_repair_table and "max_model_cmi" in ci_eval:
        _add("max_model_cmi", "all", float(ci_eval["max_model_cmi"]))
    _add("n_constraints", "all", float(scenario.n_constraints))

    if repair_logs:
        for step_idx, entry in enumerate(repair_logs, start=1):
            resid_step = entry.get("residual_cmi") or {}
            repaired_c = str(entry.get("constraint", ""))
            cyc = int(entry.get("cycle", 1))
            for c_name in scenario.constraint_order:
                if c_name in resid_step:
                    _add(
                        "repair_step_cmi",
                        f"s{step_idx:02d}_c{cyc}_{repaired_c}__{c_name}",
                        float(resid_step[c_name]),
                    )

        by_cycle: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for entry in repair_logs:
            by_cycle[int(entry["cycle"])].append(entry)
        for cyc in sorted(by_cycle):
            end_entry = by_cycle[cyc][-1]
            resid = end_entry.get("residual_cmi") or {}
            if resid:
                _add(
                    "repair_cycle_max_cmi",
                    f"cycle_{cyc}",
                    float(max(float(v) for v in resid.values())),
                )
                for c_name in scenario.constraint_order:
                    if c_name in resid:
                        _add(
                            "repair_cycle_cmi",
                            f"cycle_{cyc}_{c_name}",
                            float(resid[c_name]),
                        )

    for clf_name, dres in downstream_res.items():
        _add("auc", clf_name, dres.auc)
        _add("acc", clf_name, dres.acc)
        _add("dp_gap", clf_name, dres.dp_gap)
        _add("eo_gap", clf_name, dres.eo_gap)

    _add("n_rejected_total", "all", float(struct_summary["n_rejected_total"]))
    if "jaccard_vs_unconstrained" in struct_summary:
        _add(
            "jaccard_vs_unconstrained",
            "all",
            float(struct_summary["jaccard_vs_unconstrained"]),
        )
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
        "experiment": "e5",
        "benchmark": "B2",
        "dataset": scenario.dataset,
        "scenario_name": scenario.name,
        "constraint_set": c_set_label,
        "n_constraints": int(scenario.n_constraints),
        "constraint_order": list(scenario.constraint_order),
        "constraints": [c.to_dict() for c in constraints],
        "target_col": scenario.target_col,
        "sensitive_col": scenario.sensitive_col,
        "method": method,
        "variant": variant,
        "fold": int(scenario.fold),
        "n_train": int(n_train),
        "seed": int(seed),
        "eps": float(eps),
        "delta": float(delta),
        "rho": float(rho),
        "domain": {attr: int(dom[attr]) for attr in dom.attrs},
        "scopes": structure.get("scopes", []),
        "edges": structure.get("edges", []),
        "directed_edges": structure.get("directed_edges"),
        "dag_parents": structure.get("dag_parents"),
        "dag_order": structure.get("dag_order"),
        "side": structure.get("side", {}),
        "side_assignments": structure.get("side_assignments", {}),
        "n_rejected_per_round": structure.get("n_rejected_per_round", []),
        "n_rejected_total": int(structure.get("n_rejected_total", 0)),
        "repair_logs": repair_logs,
        "ledger": ledger.to_dict(),
        "timings": {str(k): float(v) for k, v in timings.items()},
        "peak_mem_mb": float(peak_mem_mb),
        "metrics_summary": {
            "tvd_2": float(tvd_train_vals.get("2", tvd_train_vals["1"])),
            "max_table_cmi": float(ci_eval["max_table_cmi"]),
            "max_model_cmi": (
                float(ci_eval["max_model_cmi"])
                if not is_repair_table and "max_model_cmi" in ci_eval
                else None
            ),
            "per_constraint": ci_eval["per_constraint"],
            "downstream": {k: v.to_dict() for k, v in downstream_res.items()},
        },
        "config_hash": config_hash,
        "git_commit": git_commit,
    }
    return rows, payload


def run_e5_cell(
    scenario: MultiCIScenario,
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
    track_memory: bool = True,
    shared_base_cache: dict[str, tuple[FitResult, pd.DataFrame, float, float]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    """Run all requested E5 methods for one (scenario, eps, seed) multi-CI cell."""
    dom = scenario.domain
    constraints = scenario.constraints
    n_train = len(scenario.train.df)
    rho = eps_delta_to_rho(float(eps), float(delta))
    eps_tok = format_eps_token(eps)
    cached = cached_run_ids or set()

    method_list: list[str] = []
    for raw_m in methods:
        m_norm = str(raw_m).strip().lower()
        if m_norm == "privcir" and not privcir_supports_constraints(constraints):
            warnings.warn(
                f"Skipping privcir on {scenario.name} (fold {scenario.fold}): "
                "PrivCIR supports at most 1 constraint with singleton X and Y.",
                UserWarning,
                stacklevel=2,
            )
            continue
        method_list.append(m_norm)

    run_ids = {
        m: f"e5_B2_{scenario.dataset}_k{scenario.n_constraints}_f{scenario.fold}_e{eps_tok}_s{int(seed)}_{m}_{method_variant(m)}"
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
    if not uncached:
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
    base_cache: dict[str, tuple[FitResult, pd.DataFrame, float, float]] = {}
    unc_structures: dict[str, Mapping[str, Any]] = {}

    for fam in ("mst", "aim", "privbayes"):
        fam_base_methods = {fam, f"{fam}+repair", f"{fam}+repair_c3", f"{fam}+decouple"}
        need_base = any(m in fam_base_methods for m in uncached)
        if need_base and shared_base_cache is not None and fam in shared_base_cache:
            base_res, base_synth_df, t_base_sample, peak_mb = shared_base_cache[fam]
            base_cache[fam] = (base_res, base_synth_df, t_base_sample, peak_mb)
            unc_structures[fam] = base_res.structure
            continue
        base_rid = (
            f"e5_B2_{scenario.dataset}_k{scenario.n_constraints}_f{scenario.fold}"
            f"_e{eps_tok}_s{int(seed)}_{fam}_unconstrained"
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
        base_res = base_synth.fit(scenario.train, dom, [], rho, int(seed))
        t_s0 = time.perf_counter()
        base_synth_df = base_res.sample(n_train)
        t_base_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        base_entry = (base_res, base_synth_df, t_base_sample, peak_mb)
        base_cache[fam] = base_entry
        if shared_base_cache is not None:
            shared_base_cache[fam] = base_entry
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
                track_memory=track_memory,
            )
            all_rows.extend(rows)
            all_payloads.append((structures_dir / f"{rid}.json", payload))
            continue

        if m.endswith("+repair") or m.endswith("+repair_c3"):
            cycles = 3 if m.endswith("+repair_c3") else 1
            op_name = "post_optimal_c3" if cycles == 3 else "post_optimal"
            base_res, base_synth_df, t_base_sample, peak_mb = base_cache[fam]
            repair_rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), 0x52455041])
            )
            t_r0 = time.perf_counter()
            rep_df, rep_logs = sequential_repair_table(
                base_synth_df,
                constraints,
                method="optimal",
                cycles=cycles,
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
            rep_structure["repair_cycles"] = int(cycles)
            rep_structure["repair_constraints"] = list(scenario.constraint_order)
            rep_ledger = copy_ledger_with_post(base_res.ledger, op_name)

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
            for c in constraints:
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
            dec_structure["repair_cycles"] = 1
            dec_structure["repair_constraints"] = list(scenario.constraint_order)
            primary = constraints[0]
            dec_structure["side"] = dict(sides.get(primary.name, {}))
            dec_structure["side_assignments"] = sides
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
                track_memory=track_memory,
            )
            all_rows.extend(rows)
            all_payloads.append((structures_dir / f"{rid}.json", payload))
            continue

        # Hard structural or soft-constrained method
        mem_state = measure_peak_mb_start(track_memory)
        synth = build_synthesizer(
            m,
            aim_kwargs=ak,
            mst_kwargs=mk,
            privbayes_kwargs=pbk,
            privcir_kwargs=pck,
        )
        res = synth.fit(scenario.train, dom, constraints, rho, int(seed))
        t_s0 = time.perf_counter()
        synth_df = res.sample(n_train)
        t_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        timings = dict(res.timings)
        timings["sample"] = float(t_sample)
        timings["total"] = float(timings.get("total", 0.0)) + float(t_sample)

        unc_key = "mst" if fam in ("prefair", "privcir") else fam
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
            track_memory=track_memory,
        )
        all_rows.extend(rows)
        all_payloads.append((structures_dir / f"{rid}.json", payload))

    return all_rows, all_payloads


def _worker_init() -> None:
    configure_single_thread_env()


def _load_scenario_for_task(
    cfg: Mapping[str, Any],
    repo_root: Path,
    ds_name: str,
    fold: int,
    n_constraints: int,
    b2_syn_cfg: Mapping[str, Any],
) -> MultiCIScenario:
    if ds_name == "b2_syn":
        syn_seed = int(
            b2_syn_cfg.get(
                "seed",
                deterministic_seed_token("e5_b2_syn", int(fold)),
            )
        )
        return generate_b2_synthetic_scenario(
            n_constraints=n_constraints,
            n=int(b2_syn_cfg.get("n", 2000)),
            n_test=int(b2_syn_cfg.get("n_test", 500)),
            k=int(b2_syn_cfg.get("k", 2)),
            n_protected=int(b2_syn_cfg.get("n_protected", 5)),
            proxy_strength=float(b2_syn_cfg.get("proxy_strength", 0.75)),
            corr_strength=float(b2_syn_cfg.get("corr_strength", 0.80)),
            seed=syn_seed,
        )
    return load_b2_real_scenario(
        cfg,
        ds_name,
        fold,
        n_constraints,
        repo_root=repo_root,
        strict_domain=True,
    )


def _run_cell_worker(
    task: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    nc_list = [int(c) for c in task.get("n_constraints_list", [task["n_constraints"]])]
    shared_base_cache: dict[str, tuple[FitResult, pd.DataFrame, float, float]] = {}
    cached_ids = set(task["cached_run_ids"])
    group_rows: list[dict[str, Any]] = []
    group_payloads: list[tuple[str, dict[str, Any]]] = []
    for nc in nc_list:
        scenario = _load_scenario_for_task(
            task["cfg"],
            Path(task["repo_root"]),
            str(task["dataset"]),
            int(task["fold"]),
            nc,
            task["b2_syn_cfg"],
        )
        rows, payloads = run_e5_cell(
            scenario,
            methods=task["methods"],
            eps=float(task["eps"]),
            delta=float(task["delta"]),
            seed=int(task["seed"]),
            classifiers=task["classifiers"],
            aim_kwargs=task["aim_kwargs"],
            mst_kwargs=task["mst_kwargs"],
            privbayes_kwargs=task["privbayes_kwargs"],
            privcir_kwargs=task["privcir_kwargs"],
            config_hash=str(task["config_hash"]),
            git_commit=str(task["git_commit"]),
            structures_dir=Path(task["structures_dir"]),
            overwrite=bool(task["overwrite"]),
            cached_run_ids=cached_ids,
            track_memory=bool(task["track_memory"]),
            shared_base_cache=shared_base_cache,
        )
        group_rows.extend(rows)
        for p, pay in payloads:
            cached_ids.add(str(pay["run_id"]))
            group_payloads.append((str(p), pay))
    maybe_clear_jax_caches()
    return group_rows, group_payloads


def run_e5(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    folds: Sequence[int] | None = None,
    n_constraints_list: Sequence[int] | None = None,
    methods: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    workers: int = 1,
    overwrite: bool = False,
    track_memory: bool | None = None,
) -> Path:
    """Run E5 multi-CI experiments across B2 real cascades and b2_syn."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}
    e5_cfg = cfg.get("e5") or {}

    target_datasets = (
        [str(d).strip().lower() for d in datasets]
        if datasets is not None
        else [str(d).strip().lower() for d in e5_cfg.get("datasets", ["german", "law", "b2_syn"])]
    )
    target_folds = (
        [int(f) for f in folds]
        if folds is not None
        else [int(f) for f in e5_cfg.get("folds", exp_cfg.get("folds", [1]))]
    )
    target_nc = (
        [int(c) for c in n_constraints_list]
        if n_constraints_list is not None
        else [int(c) for c in e5_cfg.get("n_constraints", [1, 2, 3, 5])]
    )
    target_methods = (
        [str(m).strip().lower() for m in methods]
        if methods is not None
        else [str(m).strip().lower() for m in e5_cfg.get("methods", DEFAULT_E5_METHODS)]
    )
    target_eps = (
        [float(e) for e in eps_list]
        if eps_list is not None
        else [float(e) for e in e5_cfg.get("eps", exp_cfg.get("eps", [1.0]))]
    )
    target_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in e5_cfg.get("seeds", exp_cfg.get("seeds", [0, 1, 2]))]
    )
    if not target_datasets:
        raise ValueError("No datasets configured or provided for E5.")

    delta = float(e5_cfg.get("delta", exp_cfg.get("delta", 1e-9)))
    classifiers = [str(c).strip().lower() for c in e5_cfg.get("classifiers", ["lr", "xgb"])]
    b2_syn_cfg = dict(e5_cfg.get("b2_syn") or {})
    b2_syn_max_c = int(b2_syn_cfg.get("n_protected", 5))
    aim_kwargs = dict(e5_cfg.get("aim") or {})
    mst_kwargs = dict(e5_cfg.get("mst") or {})
    privbayes_kwargs = dict(e5_cfg.get("privbayes") or {})
    privcir_kwargs = dict(e5_cfg.get("privcir") or {})
    use_track_memory = (
        bool(track_memory)
        if track_memory is not None
        else bool(e5_cfg.get("track_memory", True))
    )

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e5.csv"

    existing_df = load_existing_csv(csv_path, E5_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )

    config_hash = make_config_hash(cfg, experiment="e5")
    git_commit = get_git_commit(repo_root)

    tasks: list[tuple[str, int, int, float, int]] = []
    for ds_name in target_datasets:
        max_c = b2_syn_max_c if ds_name == "b2_syn" else max_b2_constraints(ds_name)
        ds_folds = [1] if ds_name == "b2_syn" else target_folds
        for nc in target_nc:
            if nc < 1 or nc > max_c:
                continue
            eff_methods = [
                m for m in target_methods if not (m == "privcir" and nc > 1)
            ]
            for fold in ds_folds:
                for eps_val in target_eps:
                    eps_tok = format_eps_token(eps_val)
                    for seed_val in target_seeds:
                        all_cached = all(
                            is_run_cached(
                                f"e5_B2_{ds_name}_k{nc}_f{fold}_e{eps_tok}_s{seed_val}_{m}_{method_variant(m)}",
                                structures_dir,
                                cached_run_ids,
                                overwrite,
                                expected_config_hash=config_hash,
                            )
                            for m in eff_methods
                        )
                        if not all_cached:
                            tasks.append(
                                (ds_name, int(fold), int(nc), float(eps_val), int(seed_val))
                            )

    if not tasks:
        if not csv_path.is_file():
            merge_and_save_csv(csv_path, existing_df, [], columns=E5_CSV_COLUMNS)
        return csv_path

    # Group tasks by (dataset, fold, eps, seed) so unconstrained fits are shared across n_constraints
    grouped_tasks: dict[tuple[str, int, float, int], list[int]] = defaultdict(list)
    for ds_name, fold, nc, eps_val, seed_val in tasks:
        grouped_tasks[(ds_name, fold, eps_val, seed_val)].append(nc)

    configure_single_thread_env()
    if workers == 1:
        scenario_cache: dict[tuple[str, int, int], MultiCIScenario] = {}
        for (ds_name, fold, eps_val, seed_val), nc_list in grouped_tasks.items():
            shared_base_cache: dict[str, tuple[FitResult, pd.DataFrame, float, float]] = {}
            for nc in nc_list:
                skey = (ds_name, fold, nc)
                if skey not in scenario_cache:
                    scenario_cache[skey] = _load_scenario_for_task(
                        cfg, repo_root, ds_name, fold, nc, b2_syn_cfg
                    )
                rows, payloads = run_e5_cell(
                    scenario_cache[skey],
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
                    track_memory=use_track_memory,
                    shared_base_cache=shared_base_cache,
                )
                for jpath, payload in payloads:
                    write_structure_json(jpath, payload)
                    cached_run_ids.add(str(payload["run_id"]))
                if rows:
                    existing_df = merge_and_save_csv(
                        csv_path, existing_df, rows, columns=E5_CSV_COLUMNS
                    )
            maybe_clear_jax_caches()
    else:
        worker_tasks = [
            {
                "cfg": cfg,
                "repo_root": str(repo_root),
                "dataset": ds_name,
                "fold": fold,
                "n_constraints": nc_list[0],
                "n_constraints_list": nc_list,
                "b2_syn_cfg": b2_syn_cfg,
                "methods": target_methods,
                "eps": eps_val,
                "delta": delta,
                "seed": seed_val,
                "classifiers": classifiers,
                "aim_kwargs": aim_kwargs,
                "mst_kwargs": mst_kwargs,
                "privbayes_kwargs": privbayes_kwargs,
                "privcir_kwargs": privcir_kwargs,
                "config_hash": config_hash,
                "git_commit": git_commit,
                "structures_dir": str(structures_dir),
                "overwrite": overwrite,
                "cached_run_ids": list(cached_run_ids),
                "track_memory": use_track_memory,
            }
            for (ds_name, fold, eps_val, seed_val), nc_list in grouped_tasks.items()
        ]
        with make_process_pool(int(workers), initializer=_worker_init) as ex:
            futures = [ex.submit(_run_cell_worker, t) for t in worker_tasks]
            for fut in as_completed(futures):
                rows, payloads = fut.result()
                for jpath_str, payload in payloads:
                    write_structure_json(Path(jpath_str), payload)
                    cached_run_ids.add(str(payload["run_id"]))
                if rows:
                    existing_df = merge_and_save_csv(
                        csv_path, existing_df, rows, columns=E5_CSV_COLUMNS
                    )

    if not csv_path.is_file():
        merge_and_save_csv(csv_path, existing_df, [], columns=E5_CSV_COLUMNS)
    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run E5 multi-CI experiment (B2).")
    parser.add_argument("--config", type=str, default="config/journal/fast.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--folds", type=str, default=None)
    parser.add_argument("--n-constraints", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    parser.add_argument("--eps", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-track-memory", action="store_true")
    args = parser.parse_args(argv)

    folds_raw = parse_csv_list(args.folds)
    nc_raw = parse_csv_list(args.n_constraints)
    eps_raw = parse_csv_list(args.eps)
    seeds_raw = parse_csv_list(args.seeds)

    out_csv = run_e5(
        args.config,
        out_dir=args.out_dir,
        datasets=parse_csv_list(args.datasets),
        folds=[int(f) for f in folds_raw] if folds_raw is not None else None,
        n_constraints_list=[int(c) for c in nc_raw] if nc_raw is not None else None,
        methods=parse_csv_list(args.methods),
        eps_list=[float(e) for e in eps_raw] if eps_raw is not None else None,
        seeds=[int(s) for s in seeds_raw] if seeds_raw is not None else None,
        workers=int(args.workers),
        overwrite=bool(args.overwrite),
        track_memory=False if args.no_track_memory else None,
    )
    print(f"E5 complete: {out_csv}")


if __name__ == "__main__":
    main()
