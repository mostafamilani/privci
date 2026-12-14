"""E3 experiment runner: structure vs. repair vs. constrained fitting on B1 real datasets."""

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

from privci_j.benchmarks.real import RealFoldData, load_real_fold
from privci_j.constraints import load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    base_family,
    build_synthesizer,
    configure_single_thread_env,
    copy_ledger_with_post,
    deterministic_seed_token,
    format_eps_token,
    format_nfrac_token,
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
from privci_j.metrics.constraint import cmi_floor_simulated_stats, evaluate_constraints
from privci_j.metrics.downstream import evaluate_downstream
from privci_j.metrics.fidelity import (
    build_opt_repair_reference,
    kl_exact,
    tvd_k,
    tvd_to_opt,
    workload_error,
)
from privci_j.metrics.structure import summarize_structure
from privci_j.metrics.theory import compute_best_split
from privci_j.models import ProbModel
from privci_j.repair import sequential_repair_table

E3_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS

DEFAULT_E3_METHODS: tuple[str, ...] = (
    "privci_mst",
    "mst+repair",
    "mst+decouple",
    "mst",
    "privci_aim",
    "aim+repair",
    "aim+decouple",
    "aim",
    "privci_privbayes",
    "privbayes+repair",
    "privbayes+decouple",
    "privbayes",
    "privcir",
    "prefair_g",
)


def compute_e3_simulated_floor_stats(
    fold_data: RealFoldData,
    *,
    n_floor_sims: int = 50,
) -> dict[str, dict[str, float]]:
    """Compute deterministic simulated CMI floor stats (mean, p05, p95) for E3."""
    if n_floor_sims <= 0:
        return {}
    n_train = len(fold_data.train.df)
    floors: dict[str, dict[str, float]] = {}
    for c in fold_data.spec.constraints:
        fl_seed = deterministic_seed_token(
            "e3_floor", fold_data.dataset, fold_data.fold, n_train, c.name
        )
        floors[c.name] = cmi_floor_simulated_stats(
            fold_data.train.df,
            fold_data.domain,
            c,
            n_train,
            n_sims=int(n_floor_sims),
            seed=fl_seed,
        )
    return floors


def _evaluate_and_emit(
    *,
    fold_data: RealFoldData,
    n_frac: float,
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
    opt_ref: ProbModel | pd.DataFrame,
    floor_sim_map: Mapping[str, float | Mapping[str, float]] | None = None,
    workload: Sequence[Any],
    classifiers: Sequence[str],
    repair_fallback_rates: Mapping[str, float] | None,
    repair_logs: list[dict[str, Any]] | None,
    config_hash: str,
    git_commit: str,
    max_exact_cells: int = 1_000_000,
    track_memory: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dom: Domain = fold_data.domain
    constraints = fold_data.spec.constraints
    primary = constraints[0]
    n_train = len(fold_data.train.df)
    is_structural = is_hard_structural(method)
    is_repair_table = method.endswith("+repair") or method.endswith("+decouple")
    fam = base_family(method)

    # Enforce privacy budget invariant
    ledger.assert_within_budget()
    rho_spent = float(ledger.spent)
    if rho_spent > rho + 1e-12:
        raise RuntimeError(
            f"Budget exceeded for {run_id}: rho_spent={rho_spent:.12g} > rho={rho:.12g}."
        )

    # Constraint evaluation (omit model_cmi for table-only repair methods)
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

    # Fidelity evaluation
    max_k = min(3, len(dom.attrs))
    tvd_train_vals = {
        str(k): tvd_k(fold_data.train.df, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    tvd_opt_vals = {
        str(k): tvd_to_opt(opt_ref, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    tvd_opt_vals["workload"] = workload_error(opt_ref, synth_df, dom, workload)
    w_err = workload_error(fold_data.train.df, synth_df, dom, workload)

    kl_train_val: float | None = None
    if model_for_cmi is not None and dom.size() <= max_exact_cells:
        cand_train = kl_exact(fold_data.train.df, model_for_cmi, dom, max_cells=max_exact_cells)
        if cand_train is not None and math.isfinite(cand_train):
            kl_train_val = float(cand_train)

    # Downstream ML evaluation on held-out real test fold
    downstream_res = (
        evaluate_downstream(
            synth_df,
            fold_data.test.df,
            dom,
            fold_data.spec,
            classifiers=classifiers,
            seed=seed,
        )
        if classifiers and fold_data.spec.ml
        else {}
    )

    # Structure summary
    compute_mi_sum = fam in ("mst", "prefair", "privcir") and not is_repair_table
    struct_summary = summarize_structure(
        structure,
        unconstrained_structure=unconstrained_structure,
        real_df=fold_data.train.df if compute_mi_sum else None,
        domain=dom if compute_mi_sum else None,
    )

    rows: list[dict[str, Any]] = []

    def _add(metric: str, metric_key: str, val: float) -> None:
        rows.append(
            make_csv_row(
                experiment="e3",
                benchmark="B1",
                dataset=fold_data.dataset,
                constraint_set=primary.name,
                method=method,
                variant=variant,
                eps=eps,
                delta=delta,
                rho=rho,
                n_frac=n_frac,
                n_train=n_train,
                seed=seed,
                fold=int(fold_data.fold),
                metric=metric,
                metric_key=metric_key,
                value=val,
                run_id=run_id,
            )
        )

    for k_str, v in tvd_train_vals.items():
        _add("tvd_k", k_str, v)
    for k_str, v in tvd_opt_vals.items():
        _add("tvd_to_opt", k_str, v)
    _add("workload_err", "all", w_err)

    if kl_train_val is not None:
        _add("kl_exact", "train", kl_train_val)

    floor_map = dict(floor_sim_map or {})
    for c in constraints:
        c_stats = ci_eval["per_constraint"][c.name]
        if not is_repair_table and "model_cmi" in c_stats:
            _add("model_cmi", c.name, float(c_stats["model_cmi"]))
        _add("table_cmi", c.name, float(c_stats["table_cmi"]))
        _add("cmi_floor", c.name, float(c_stats["cmi_floor"]))
        if c.name in floor_map:
            fl_entry = floor_map[c.name]
            if isinstance(fl_entry, Mapping):
                _add("cmi_floor_sim", c.name, float(fl_entry["mean"]))
                if "p05" in fl_entry:
                    _add("cmi_floor_sim_p05", c.name, float(fl_entry["p05"]))
                if "p95" in fl_entry:
                    _add("cmi_floor_sim_p95", c.name, float(fl_entry["p95"]))
            else:
                _add("cmi_floor_sim", c.name, float(fl_entry))
        _add("ci_pvalue", c.name, float(c_stats["ci_pvalue"]))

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
    if "colliders" in structure:
        _add("n_colliders", "all", float(len(structure.get("colliders") or ())))
        _add("n_proxy_colliders", "all", float(len(structure.get("proxy_colliders") or ())))

    if repair_fallback_rates is not None:
        for fk, fv in repair_fallback_rates.items():
            _add("repair_fallback_rate", fk, float(fv))

    _add("rho_spent", "ledger", rho_spent)
    _add("rho_n2", "all", float(rho) * float(n_train) ** 2)
    for phase, t_val in timings.items():
        _add("runtime_s", str(phase), float(t_val))
    if track_memory:
        _add("peak_mem_mb", "total", float(peak_mem_mb))

    primary_c_stats = ci_eval["per_constraint"][primary.name]
    primary_floor_entry = floor_map.get(primary.name)
    primary_floor_mean = (
        float(primary_floor_entry["mean"])
        if isinstance(primary_floor_entry, Mapping)
        else primary_floor_entry
    )
    payload_floor_map = {
        k: (dict(v) if isinstance(v, Mapping) else float(v))
        for k, v in floor_map.items()
    }
    payload: dict[str, Any] = {
        "run_id": run_id,
        "experiment": "e3",
        "benchmark": "B1",
        "dataset": fold_data.dataset,
        "constraint_set": primary.name,
        "constraints": [c.to_dict() for c in constraints],
        "method": method,
        "variant": variant,
        "fold": int(fold_data.fold),
        "n_frac": float(n_frac),
        "n_train": int(n_train),
        "seed": int(seed),
        "eps": float(eps),
        "delta": float(delta),
        "rho": float(rho),
        "rho_n2": float(rho) * float(n_train) ** 2,
        "domain": {attr: int(dom[attr]) for attr in dom.attrs},
        "domain_adjustments": {
            col: {"domain_json": int(old_k), "effective": int(new_k)}
            for col, (old_k, new_k) in fold_data.domain_adjustments.items()
        },
        "scopes": structure.get("scopes", []),
        "edges": structure.get("edges", []),
        "directed_edges": structure.get("directed_edges"),
        "dag_parents": structure.get("dag_parents"),
        "dag_order": structure.get("dag_order"),
        "colliders": structure.get("colliders"),
        "proxy_colliders": structure.get("proxy_colliders"),
        "side": structure.get("side", {}),
        "side_assignments": structure.get("side_assignments", {}),
        "n_rejected_per_round": structure.get("n_rejected_per_round", []),
        "n_rejected_total": int(structure.get("n_rejected_total", 0)),
        "cmi_floor_sim": payload_floor_map,
        "repair_logs": repair_logs,
        "ledger": ledger.to_dict(),
        "timings": {str(k): float(v) for k, v in timings.items()},
        "peak_mem_mb": float(peak_mem_mb),
        "metrics_summary": {
            "tvd_2": float(tvd_train_vals.get("2", tvd_train_vals["1"])),
            "tvd_to_opt_2": float(tvd_opt_vals.get("2", tvd_opt_vals["1"])),
            "tvd_to_opt_workload": float(tvd_opt_vals["workload"]),
            "kl_exact_train": kl_train_val,
            "table_cmi": float(primary_c_stats["table_cmi"]),
            "cmi_floor_sim": primary_floor_mean,
            "model_cmi": (
                float(primary_c_stats["model_cmi"])
                if "model_cmi" in primary_c_stats and not is_repair_table
                else None
            ),
            "downstream": {k: v.to_dict() for k, v in downstream_res.items()},
        },
        "config_hash": config_hash,
        "git_commit": git_commit,
    }
    return rows, payload


def run_e3_cell(
    fold_data: RealFoldData,
    *,
    n_frac: float,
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
    opt_ref: ProbModel | pd.DataFrame | None = None,
    n_floor_sims: int = 50,
    floor_sim_cache: Mapping[str, float | Mapping[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    """Run all requested E3 methods for one (dataset, fold, n_frac, eps, seed) cell."""
    dom = fold_data.domain
    constraints = fold_data.spec.constraints
    primary = constraints[0]
    n_train = len(fold_data.train.df)
    rho = eps_delta_to_rho(float(eps), float(delta))
    eps_tok = format_eps_token(eps)
    nf_tok = format_nfrac_token(n_frac)
    cached = cached_run_ids or set()

    method_list: list[str] = []
    for raw_m in methods:
        m_norm = str(raw_m).strip().lower()
        if m_norm == "privcir" and not privcir_supports_constraints(constraints):
            warnings.warn(
                f"Skipping privcir on {fold_data.dataset} (fold {fold_data.fold}): "
                "PrivCIR supports at most 1 constraint with singleton X and Y.",
                UserWarning,
                stacklevel=2,
            )
            continue
        method_list.append(m_norm)

    run_ids = {
        m: f"e3_B1_{fold_data.dataset}_f{fold_data.fold}_nf{nf_tok}_e{eps_tok}_s{int(seed)}_{m}_{method_variant(m)}"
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

    if floor_sim_cache is not None:
        floor_sim_map = dict(floor_sim_cache)
    elif int(n_floor_sims) > 0:
        floor_sim_map = compute_e3_simulated_floor_stats(
            fold_data, n_floor_sims=int(n_floor_sims)
        )
    else:
        floor_sim_map = {}

    if opt_ref is None:
        opt_seed = deterministic_seed_token("e3_opt", fold_data.dataset, fold_data.fold, nf_tok)
        opt_ref = build_opt_repair_reference(
            fold_data.train.df,
            dom,
            primary,
            seed=opt_seed,
            max_exact_cells=0,
        )

    all_rows: list[dict[str, Any]] = []
    all_payloads: list[tuple[Path, dict[str, Any]]] = []

    base_cache: dict[str, tuple[FitResult, pd.DataFrame, float, float]] = {}
    unc_structures: dict[str, Mapping[str, Any]] = {}

    for fam in ("mst", "aim", "privbayes"):
        fam_base_methods = {fam, f"{fam}+repair", f"{fam}+decouple"}
        need_base = any(m in fam_base_methods for m in uncached)
        base_rid = (
            f"e3_B1_{fold_data.dataset}_f{fold_data.fold}_nf{nf_tok}_e{eps_tok}_s{int(seed)}_{fam}_unconstrained"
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
        base_res = base_synth.fit(fold_data.train, dom, [], rho, int(seed))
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
                fold_data=fold_data,
                n_frac=float(n_frac),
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
                opt_ref=opt_ref,
                floor_sim_map=floor_sim_map,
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
            rep_structure["repair_constraints"] = [c.name for c in constraints]
            rep_ledger = copy_ledger_with_post(base_res.ledger, "post_optimal")

            last_log = rep_logs[-1] if rep_logs else {}
            denom = float(max(1, int(last_log.get("n_rows", n_train))))
            fb_rates = {
                "xz": float(last_log.get("fallback_xz", 0)) / denom,
                "z": float(last_log.get("fallback_z", 0)) / denom,
                "global": float(last_log.get("fallback_global", 0)) / denom,
            }

            rows, payload = _evaluate_and_emit(
                fold_data=fold_data,
                n_frac=float(n_frac),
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
                opt_ref=opt_ref,
                floor_sim_map=floor_sim_map,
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
            dec_structure["repair_constraints"] = [c.name for c in constraints]
            first_side = sides.get(primary.name, {})
            dec_structure["side"] = dict(first_side)
            dec_structure["side_assignments"] = sides
            dec_ledger = copy_ledger_with_post(base_res.ledger, "post_decouple")

            rows, payload = _evaluate_and_emit(
                fold_data=fold_data,
                n_frac=float(n_frac),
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
                opt_ref=opt_ref,
                floor_sim_map=floor_sim_map,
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

        # Structural or soft-constrained method
        mem_state = measure_peak_mb_start(track_memory)
        synth = build_synthesizer(
            m,
            aim_kwargs=ak,
            mst_kwargs=mk,
            privbayes_kwargs=pbk,
            privcir_kwargs=pck,
        )
        res = synth.fit(fold_data.train, dom, constraints, rho, int(seed))
        t_s0 = time.perf_counter()
        synth_df = res.sample(n_train)
        t_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        unc_key = "mst" if fam in ("prefair", "privcir") else fam
        timings = dict(res.timings)
        timings["sample"] = float(t_sample)
        timings["total"] = float(timings.get("total", 0.0)) + float(t_sample)

        rows, payload = _evaluate_and_emit(
            fold_data=fold_data,
            n_frac=float(n_frac),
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
            opt_ref=opt_ref,
            floor_sim_map=floor_sim_map,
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
    n_frac = float(task["n_frac"])
    seed = int(task["seed"])
    fold_data = load_real_fold(
        cfg,
        str(task["dataset"]),
        int(task["fold"]),
        n_frac=n_frac,
        seed=seed,
        repo_root=repo_root,
    )
    rows, payloads = run_e3_cell(
        fold_data,
        n_frac=n_frac,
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
        opt_ref=task.get("opt_ref"),
        n_floor_sims=int(task.get("n_floor_sims", 50)),
        floor_sim_cache=task.get("floor_sim_cache"),
    )
    maybe_clear_jax_caches()
    return rows, [(str(p), pay) for p, pay in payloads]


def run_e3(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    folds: Sequence[int] | None = None,
    n_fracs: Sequence[float] | None = None,
    methods: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    workers: int = 1,
    overwrite: bool = False,
    track_memory: bool | None = None,
) -> Path:
    """Run E3 across configured B1 datasets, folds, n_fracs, epsilons, and seeds."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}
    e3_cfg = cfg.get("e3") or {}

    target_datasets = (
        [str(d).strip().lower() for d in datasets]
        if datasets is not None
        else [str(d).strip().lower() for d in e3_cfg.get("datasets", exp_cfg.get("datasets", []))]
    )
    target_folds = (
        [int(f) for f in folds]
        if folds is not None
        else [int(f) for f in e3_cfg.get("folds", exp_cfg.get("folds", [1]))]
    )
    target_n_fracs = (
        [float(nf) for nf in n_fracs]
        if n_fracs is not None
        else [float(nf) for nf in e3_cfg.get("n_fracs", exp_cfg.get("n_fracs", [1.0]))]
    )
    target_methods = (
        [str(m).strip().lower() for m in methods]
        if methods is not None
        else [str(m).strip().lower() for m in e3_cfg.get("methods", DEFAULT_E3_METHODS)]
    )
    target_eps = (
        [float(e) for e in eps_list]
        if eps_list is not None
        else [float(e) for e in e3_cfg.get("eps", exp_cfg.get("eps", [0.5, 5.0]))]
    )
    target_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in e3_cfg.get("seeds", exp_cfg.get("seeds", [0, 1, 2]))]
    )
    if not target_datasets:
        raise ValueError("No datasets configured or provided for E3.")

    delta = float(e3_cfg.get("delta", exp_cfg.get("delta", 1e-9)))
    classifiers = [str(c) for c in e3_cfg.get("classifiers", ["lr", "xgb"])]
    aim_kwargs = dict(e3_cfg.get("aim") or {})
    mst_kwargs = dict(e3_cfg.get("mst") or {})
    privbayes_kwargs = dict(e3_cfg.get("privbayes") or {})
    privcir_kwargs = dict(e3_cfg.get("privcir") or {})
    max_exact_cells = int(e3_cfg.get("max_exact_cells", 1_000_000))
    n_floor_sims = int(e3_cfg.get("n_floor_sims", 50))
    use_track_memory = (
        bool(track_memory)
        if track_memory is not None
        else bool(e3_cfg.get("track_memory", True))
    )

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e3.csv"

    existing_df = load_existing_csv(csv_path, E3_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )

    config_hash = make_config_hash(cfg, experiment="e3")
    git_commit = get_git_commit(repo_root)

    from privci_j.constraints import load_constraints

    tasks: list[tuple[str, int, float, float, int]] = []
    for ds_name in target_datasets:
        ds_constraints = load_constraints(cfg, ds_name)
        eff_methods = [
            m
            for m in target_methods
            if not (m == "privcir" and not privcir_supports_constraints(ds_constraints))
        ]
        for fold in target_folds:
            for nf in target_n_fracs:
                nf_tok = format_nfrac_token(nf)
                for eps_val in target_eps:
                    eps_tok = format_eps_token(eps_val)
                    for seed_val in target_seeds:
                        all_cached = all(
                            is_run_cached(
                                f"e3_B1_{ds_name}_f{fold}_nf{nf_tok}_e{eps_tok}_s{seed_val}_{m}_{method_variant(m)}",
                                structures_dir,
                                cached_run_ids,
                                overwrite,
                                expected_config_hash=config_hash,
                            )
                            for m in eff_methods
                        )
                        if not all_cached:
                            tasks.append((ds_name, int(fold), float(nf), float(eps_val), int(seed_val)))

    if not tasks:
        if not csv_path.is_file():
            merge_and_save_csv(csv_path, existing_df, [], columns=E3_CSV_COLUMNS)
        return csv_path

    # Precompute OptRepair reference ONCE per needed (dataset, fold) on the full train fold
    opt_ref_by_fold: dict[tuple[str, int], pd.DataFrame] = {}
    for ds_name, fold in sorted({(d, f) for d, f, _, _, _ in tasks}):
        full_fd = load_real_fold(
            cfg,
            ds_name,
            fold,
            n_frac=1.0,
            seed=0,
            repo_root=repo_root,
        )
        opt_seed = deterministic_seed_token("e3_opt", ds_name, fold)
        opt_ref_by_fold[(ds_name, fold)] = build_opt_repair_reference(
            full_fd.train.df,
            full_fd.domain,
            full_fd.spec.constraints[0],
            seed=opt_seed,
            max_exact_cells=0,
        )

    # Precompute simulated CMI floors ONCE per needed (dataset, fold, n_frac)
    floor_sim_by_key: dict[tuple[str, int, float], dict[str, dict[str, float]]] = {}
    if n_floor_sims > 0:
        for ds_name, fold, nf in sorted({(d, f, n_f) for d, f, n_f, _, _ in tasks}):
            fl_fd = load_real_fold(
                cfg,
                ds_name,
                fold,
                n_frac=nf,
                seed=0,
                repo_root=repo_root,
            )
            floor_sim_by_key[(ds_name, fold, nf)] = compute_e3_simulated_floor_stats(
                fl_fd, n_floor_sims=n_floor_sims
            )

    configure_single_thread_env()
    if workers == 1:
        for ds_name, fold, nf, eps_val, seed_val in tasks:
            fold_data = load_real_fold(
                cfg,
                ds_name,
                fold,
                n_frac=nf,
                seed=seed_val,
                repo_root=repo_root,
            )
            rows, payloads = run_e3_cell(
                fold_data,
                n_frac=nf,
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
                opt_ref=opt_ref_by_fold[(ds_name, fold)],
                n_floor_sims=n_floor_sims,
                floor_sim_cache=floor_sim_by_key.get((ds_name, fold, nf), {}),
            )
            for jpath, payload in payloads:
                write_structure_json(jpath, payload)
                cached_run_ids.add(str(payload["run_id"]))
            if rows:
                existing_df = merge_and_save_csv(
                    csv_path, existing_df, rows, columns=E3_CSV_COLUMNS
                )
            maybe_clear_jax_caches()
    else:
        payload_tasks = [
            {
                "cfg": cfg,
                "repo_root": str(repo_root),
                "dataset": ds_name,
                "fold": fold,
                "n_frac": nf,
                "eps": eps_val,
                "delta": delta,
                "seed": seed_val,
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
                "opt_ref": opt_ref_by_fold[(ds_name, fold)],
                "n_floor_sims": n_floor_sims,
                "floor_sim_cache": floor_sim_by_key.get((ds_name, fold, nf), {}),
            }
            for ds_name, fold, nf, eps_val, seed_val in tasks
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
                        csv_path, existing_df, rows, columns=E3_CSV_COLUMNS
                    )

    if not csv_path.is_file():
        merge_and_save_csv(csv_path, existing_df, [], columns=E3_CSV_COLUMNS)

    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run E3 structure vs. repair vs. constrained fitting on B1 datasets."
    )
    parser.add_argument("--config", type=str, default="config/journal/fast.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--folds", type=str, default=None)
    parser.add_argument("--n-fracs", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    parser.add_argument("--eps", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-track-memory", action="store_true")
    args = parser.parse_args(argv)

    datasets = parse_csv_list(args.datasets)
    folds_raw = parse_csv_list(args.folds)
    folds = [int(f) for f in folds_raw] if folds_raw is not None else None
    nf_raw = parse_csv_list(args.n_fracs)
    n_fracs = [float(nf) for nf in nf_raw] if nf_raw is not None else None
    methods = parse_csv_list(args.methods)
    eps_raw = parse_csv_list(args.eps)
    eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
    seeds_raw = parse_csv_list(args.seeds)
    seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

    out_csv = run_e3(
        args.config,
        out_dir=args.out_dir,
        datasets=datasets,
        folds=folds,
        n_fracs=n_fracs,
        methods=methods,
        eps_list=eps_list,
        seeds=seeds,
        workers=int(args.workers),
        overwrite=args.overwrite,
        track_memory=(False if args.no_track_memory else None),
    )
    print(f"E3 complete: {out_csv}")


if __name__ == "__main__":
    main()
