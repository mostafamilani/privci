"""E2 experiment runner: controlled crossover on synthetic B4 benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import warnings

from mbi import Domain
import numpy as np
import pandas as pd

from privci_j.benchmarks.synthetic import (
    B4Spec,
    SyntheticBenchmarkData,
    default_b4_scenarios,
    generate_b4_dataset,
    parse_b4_spec,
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
from privci_j.methods.references import ChowLiu, ChowLiuCI
from privci_j.metrics.constraint import evaluate_constraints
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
from privci_j.repair import (
    optimal_repair_model,
    optimal_repair_table,
    simple_decouple_table,
)

E2_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS

DEFAULT_E2_METHODS: tuple[str, ...] = (
    "privci_aim",
    "aim+repair",
    "aim+decouple",
    "privci_mst",
    "mst+repair",
    "mst+decouple",
    "aim",
    "mst",
)


_method_variant = method_variant
_base_family = base_family
_copy_ledger_with_post = copy_ledger_with_post


def _evaluate_and_emit(
    *,
    b4_data: SyntheticBenchmarkData,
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
    workload: Sequence[Any],
    repair_fallback_rates: Mapping[str, float] | None,
    repair_logs: list[dict[str, Any]] | None,
    config_hash: str,
    git_commit: str,
    max_exact_cells: int = 1_000_000,
    track_memory: bool = True,
    tvd_opt_target: ProbModel | pd.DataFrame | None = None,
    cell_ref_mi_sums: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dom: Domain = b4_data.domain
    primary = b4_data.spec.constraints[0]
    n_train = len(b4_data.train.df)
    is_structural = is_hard_structural(method)
    is_repair_table = method.endswith("+repair") or method.endswith("+decouple")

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
        [primary],
        synth_df=synth_df,
        domain=dom,
        model=model_for_cmi,
        seed=seed,
    )
    c_stats = ci_eval["per_constraint"][primary.name]
    if is_structural and float(c_stats["model_cmi"]) > 1e-8:
        raise RuntimeError(
            f"Structural method {method} violated CI on {run_id}: "
            f"model_cmi={c_stats['model_cmi']:.3e} > 1e-8."
        )

    # Fidelity evaluation
    max_k = min(3, len(dom.attrs))
    tvd_train_vals = {
        str(k): tvd_k(b4_data.train.df, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    opt_target = tvd_opt_target if tvd_opt_target is not None else synth_df
    tvd_opt_vals = {
        str(k): tvd_to_opt(opt_ref, opt_target, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    tvd_opt_vals["workload"] = workload_error(opt_ref, opt_target, dom, workload)
    w_err = workload_error(b4_data.train.df, synth_df, dom, workload)

    kl_true_val: float | None = None
    kl_train_val: float | None = None
    if model is not None and dom.size() <= max_exact_cells:
        cand_true = kl_exact(b4_data.true_model, model, dom, max_cells=max_exact_cells)
        if cand_true is not None and math.isfinite(cand_true):
            kl_true_val = float(cand_true)
        cand_train = kl_exact(b4_data.train.df, model, dom, max_cells=max_exact_cells)
        if cand_train is not None and math.isfinite(cand_train):
            kl_train_val = float(cand_train)

    # Structure summary
    compute_mi_sum = _base_family(method) in ("mst", "prefair", "privcir") and not is_repair_table
    struct_summary = summarize_structure(
        structure,
        unconstrained_structure=unconstrained_structure,
        real_df=b4_data.train.df if compute_mi_sum else None,
        domain=dom if compute_mi_sum else None,
    )

    rows: list[dict[str, Any]] = []

    def _add(metric: str, metric_key: str, val: float) -> None:
        rows.append(
            make_csv_row(
                experiment="e2",
                benchmark="B4",
                dataset=b4_data.dataset,
                constraint_set=primary.name,
                method=method,
                variant=variant,
                eps=eps,
                delta=delta,
                rho=rho,
                n_frac=1.0,
                n_train=n_train,
                seed=seed,
                fold=0,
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

    if kl_true_val is not None:
        _add("kl_exact", "true", kl_true_val)
    if kl_train_val is not None:
        _add("kl_exact", "train", kl_train_val)

    if not is_repair_table and "model_cmi" in c_stats:
        _add("model_cmi", primary.name, float(c_stats["model_cmi"]))
    _add("table_cmi", primary.name, float(c_stats["table_cmi"]))
    _add("cmi_floor", primary.name, float(c_stats["cmi_floor"]))
    _add("ci_pvalue", primary.name, float(c_stats["ci_pvalue"]))

    _add("n_rejected_total", "all", float(struct_summary["n_rejected_total"]))
    if "jaccard_vs_unconstrained" in struct_summary:
        _add("jaccard_vs_unconstrained", "all", float(struct_summary["jaccard_vs_unconstrained"]))
    if compute_mi_sum and "mi_sum" in struct_summary:
        _add("mi_sum", "all", float(struct_summary["mi_sum"]))
        if cell_ref_mi_sums is not None:
            _add("ref_cl_ci_mi_sum", "all", float(cell_ref_mi_sums[0]))
            _add("ref_cl_mi_sum", "all", float(cell_ref_mi_sums[1]))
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

    payload: dict[str, Any] = {
        "run_id": run_id,
        "experiment": "e2",
        "benchmark": "B4",
        "dataset": b4_data.dataset,
        "constraint_set": primary.name,
        "constraints": [c.to_dict() for c in b4_data.spec.constraints],
        "method": method,
        "variant": variant,
        "fold": 0,
        "n_frac": 1.0,
        "n_train": int(n_train),
        "seed": int(seed),
        "eps": float(eps),
        "delta": float(delta),
        "rho": float(rho),
        "rho_n2": float(rho) * float(n_train) ** 2,
        "domain": {attr: int(dom[attr]) for attr in dom.attrs},
        "b4_params": b4_data.b4_spec.to_dict(),
        "b4_truth": dict(b4_data.truth),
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
        "repair_logs": repair_logs,
        "ledger": ledger.to_dict(),
        "timings": {str(k): float(v) for k, v in timings.items()},
        "peak_mem_mb": float(peak_mem_mb),
        "metrics_summary": {
            "tvd_to_opt_2": float(tvd_opt_vals.get("2", tvd_opt_vals["1"])),
            "tvd_to_opt_workload": float(tvd_opt_vals["workload"]),
            "kl_exact_true": kl_true_val,
            "table_cmi": float(c_stats["table_cmi"]),
            "model_cmi": float(c_stats["model_cmi"]) if "model_cmi" in c_stats and not is_repair_table else None,
        },
        "config_hash": config_hash,
        "git_commit": git_commit,
    }
    return rows, payload


def run_e2_cell(
    b4_data: SyntheticBenchmarkData,
    *,
    methods: Sequence[str],
    eps: float,
    delta: float,
    seed: int,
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
    """Run all requested E2 methods for one (B4 scenario, N, eps, seed) cell."""
    dom = b4_data.domain
    primary = b4_data.spec.constraints[0]
    n_train = len(b4_data.train.df)
    rho = eps_delta_to_rho(float(eps), float(delta))
    eps_tok = format_eps_token(eps)
    cached = cached_run_ids or set()

    method_list: list[str] = []
    for raw_m in methods:
        m_norm = str(raw_m).strip().lower()
        if m_norm == "privcir" and not privcir_supports_constraints(b4_data.spec.constraints):
            warnings.warn(
                f"Skipping privcir on {b4_data.dataset}: unsupported constraint configuration.",
                UserWarning,
                stacklevel=2,
            )
            continue
        method_list.append(m_norm)

    run_ids = {
        m: f"e2_B4_{b4_data.dataset}_n{n_train}_e{eps_tok}_s{int(seed)}_{m}_{_method_variant(m)}"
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

    opt_ref = (
        b4_data.true_opt_repair
        if b4_data.true_opt_repair is not None
        else build_opt_repair_reference(
            b4_data.train.df,
            dom,
            primary,
            exact_model=b4_data.true_model,
            seed=int(seed),
            max_exact_cells=max_exact_cells,
        )
    )

    all_rows: list[dict[str, Any]] = []
    all_payloads: list[tuple[Path, dict[str, Any]]] = []

    need_tree_refs = any(
        _base_family(m) in ("mst", "prefair", "privcir")
        and not (m.endswith("+repair") or m.endswith("+decouple"))
        for m in uncached
    )
    cell_ref_mi_sums: tuple[float, float] | None = None
    if need_tree_refs:
        cl_ci_ref = ChowLiuCI().fit(b4_data.train, dom, [primary], rho=0.0, seed=0)
        cl_unc_ref = ChowLiu().fit(b4_data.train, dom, [], rho=0.0, seed=0)
        cell_ref_mi_sums = (
            float(cl_ci_ref.structure["mi_sum"]),
            float(cl_unc_ref.structure["mi_sum"]),
        )

    # Cache unconstrained base fits & single sample draw per family ("aim", "mst", "privbayes")
    base_cache: dict[str, tuple[FitResult, pd.DataFrame, float, float]] = {}
    unc_structures: dict[str, Mapping[str, Any]] = {}

    for fam in ("aim", "mst", "privbayes"):
        fam_base_methods = {fam, f"{fam}+repair", f"{fam}+decouple"}
        need_base = any(m in fam_base_methods for m in uncached)
        base_rid = (
            f"e2_B4_{b4_data.dataset}_n{n_train}_e{eps_tok}_s{int(seed)}_{fam}_unconstrained"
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
        base_res = base_synth.fit(b4_data.train, dom, [], rho, int(seed))
        t_s0 = time.perf_counter()
        base_synth_df = base_res.sample(n_train)
        t_base_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        base_cache[fam] = (base_res, base_synth_df, t_base_sample, peak_mb)
        unc_structures[fam] = base_res.structure

    for m in uncached:
        rid = run_ids[m]
        variant = _method_variant(m)
        fam = _base_family(m)

        if m in ("aim", "mst", "privbayes"):
            base_res, base_synth_df, t_base_sample, peak_mb = base_cache[fam]
            timings = dict(base_res.timings)
            timings["sample"] = float(t_base_sample)
            timings["total"] = float(timings.get("total", 0.0)) + float(t_base_sample)
            rows, payload = _evaluate_and_emit(
                b4_data=b4_data,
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
                workload=workload,
                repair_fallback_rates=None,
                repair_logs=None,
                config_hash=config_hash,
                git_commit=git_commit,
                max_exact_cells=max_exact_cells,
                track_memory=track_memory,
                tvd_opt_target=base_res.model if base_res.model is not None else base_synth_df,
                cell_ref_mi_sums=cell_ref_mi_sums,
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
            rep_df, rep_stats = optimal_repair_table(
                base_synth_df,
                primary,
                n=n_train,
                rng=repair_rng,
            )
            t_repair = time.perf_counter() - t_r0

            rep_model: ProbModel | None = None
            if base_res.model is not None and dom.size() <= max_exact_cells:
                rep_model = optimal_repair_model(
                    base_res.model, primary, max_cells=max_exact_cells
                )

            timings = dict(base_res.timings)
            timings["repair"] = float(t_repair)
            timings["sample"] = float(t_base_sample) + float(t_repair)
            timings["total"] = float(timings.get("total", 0.0)) + float(t_base_sample) + float(t_repair)

            rep_structure = dict(base_res.structure)
            rep_structure["repair_method"] = "optimal"
            rep_structure["repair_constraints"] = [primary.name]
            rep_ledger = _copy_ledger_with_post(base_res.ledger, "post_optimal")

            denom = float(max(1, rep_stats.n_rows))
            fb_rates = {
                "xz": float(rep_stats.fallback_xz) / denom,
                "z": float(rep_stats.fallback_z) / denom,
                "global": float(rep_stats.fallback_global) / denom,
            }
            rep_logs = [{"cycle": 1, "constraint": primary.name, "method": "optimal", **rep_stats.to_dict()}]

            rows, payload = _evaluate_and_emit(
                b4_data=b4_data,
                method=m,
                variant=variant,
                eps=float(eps),
                delta=float(delta),
                rho=float(rho),
                seed=int(seed),
                run_id=rid,
                synth_df=rep_df,
                model=rep_model,
                structure=rep_structure,
                ledger=rep_ledger,
                timings=timings,
                peak_mem_mb=peak_mb,
                unconstrained_structure=base_res.structure,
                opt_ref=opt_ref,
                workload=workload,
                repair_fallback_rates=fb_rates,
                repair_logs=rep_logs,
                config_hash=config_hash,
                git_commit=git_commit,
                max_exact_cells=max_exact_cells,
                track_memory=track_memory,
                tvd_opt_target=rep_model if rep_model is not None else rep_df,
                cell_ref_mi_sums=cell_ref_mi_sums,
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
            free_cols = primary.free_attrs(dom.attrs)
            # DP Golden Rule: compute BestSplit side strictly from DP synthetic table base_synth_df
            decouple_side = (
                compute_best_split(base_synth_df, dom, primary).side
                if len(free_cols) <= 16
                else {}
            )
            dec_df = simple_decouple_table(
                base_synth_df,
                primary,
                side=decouple_side if decouple_side else None,
                domain=dom,
                rng=decouple_rng,
            )
            t_decouple = time.perf_counter() - t_d0

            timings = dict(base_res.timings)
            timings["repair"] = float(t_decouple)
            timings["sample"] = float(t_base_sample) + float(t_decouple)
            timings["total"] = float(timings.get("total", 0.0)) + float(t_base_sample) + float(t_decouple)

            dec_structure = dict(base_res.structure)
            dec_structure["repair_method"] = "decouple"
            dec_structure["repair_constraints"] = [primary.name]
            dec_structure["side"] = dict(decouple_side)
            dec_structure["side_assignments"] = {primary.name: dict(decouple_side)}
            dec_ledger = _copy_ledger_with_post(base_res.ledger, "post_decouple")
            dec_logs = [{"cycle": 1, "constraint": primary.name, "method": "decouple", "n_rows": len(dec_df)}]

            n_eval_dec = max(n_train, 25_000)
            if n_train >= n_eval_dec:
                dec_eval_target = dec_df
            else:
                eval_rng = np.random.default_rng(
                    np.random.SeedSequence([int(seed), 0x4556414C])
                )
                eval_raw = base_res.sample(n_eval_dec)
                dec_eval_target = simple_decouple_table(
                    eval_raw,
                    primary,
                    side=decouple_side if decouple_side else None,
                    domain=dom,
                    rng=eval_rng,
                )

            rows, payload = _evaluate_and_emit(
                b4_data=b4_data,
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
                workload=workload,
                repair_fallback_rates=None,
                repair_logs=dec_logs,
                config_hash=config_hash,
                git_commit=git_commit,
                max_exact_cells=max_exact_cells,
                track_memory=track_memory,
                tvd_opt_target=dec_eval_target,
                cell_ref_mi_sums=cell_ref_mi_sums,
            )
            all_rows.extend(rows)
            all_payloads.append((structures_dir / f"{rid}.json", payload))
            continue

        # Structural, ablation, or soft-constrained methods
        mem_state = measure_peak_mb_start(track_memory)
        synth = build_synthesizer(
            m,
            aim_kwargs=ak,
            mst_kwargs=mk,
            privbayes_kwargs=pbk,
            privcir_kwargs=pck,
        )
        res = synth.fit(b4_data.train, dom, [primary], rho, int(seed))
        t_s0 = time.perf_counter()
        synth_df = res.sample(n_train)
        t_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        unc_key = "mst" if fam in ("prefair", "privcir") else fam
        timings = dict(res.timings)
        timings["sample"] = float(t_sample)
        timings["total"] = float(timings.get("total", 0.0)) + float(t_sample)

        rows, payload = _evaluate_and_emit(
            b4_data=b4_data,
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
            workload=workload,
            repair_fallback_rates=None,
            repair_logs=None,
            config_hash=config_hash,
            git_commit=git_commit,
            max_exact_cells=max_exact_cells,
            track_memory=track_memory,
            tvd_opt_target=res.model if res.model is not None else synth_df,
            cell_ref_mi_sums=cell_ref_mi_sums,
        )
        all_rows.extend(rows)
        all_payloads.append((structures_dir / f"{rid}.json", payload))

    return all_rows, all_payloads


def _worker_init() -> None:
    configure_single_thread_env()


def _run_cell_worker(task: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    spec = parse_b4_spec(task["spec"])
    b4_data = generate_b4_dataset(
        spec,
        n=int(task["n_train"]),
        seed=int(task["seed"]),
        max_exact_cells=int(task["max_exact_cells"]),
    )
    rows, payloads = run_e2_cell(
        b4_data,
        methods=task["methods"],
        eps=float(task["eps"]),
        delta=float(task["delta"]),
        seed=int(task["seed"]),
        aim_kwargs=task["aim_kwargs"],
        mst_kwargs=task["mst_kwargs"],
        privbayes_kwargs=task.get("privbayes_kwargs"),
        privcir_kwargs=task.get("privcir_kwargs"),
        config_hash=str(task["config_hash"]),
        git_commit=str(task["git_commit"]),
        structures_dir=Path(task["structures_dir"]),
        overwrite=bool(task["overwrite"]),
        cached_run_ids=set(task["cached_run_ids"]),
        max_exact_cells=int(task["max_exact_cells"]),
        track_memory=bool(task.get("track_memory", True)),
    )
    maybe_clear_jax_caches()
    return rows, [(str(p), pay) for p, pay in payloads]


def run_e2(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    scenarios: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
    n_list: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
    workers: int = 1,
    overwrite: bool = False,
    track_memory: bool | None = None,
) -> Path:
    """Run E2 controlled crossover across B4 scenarios, sample sizes, epsilons, and seeds."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}
    e2_cfg = cfg.get("e2") or {}

    if e2_cfg.get("scenarios"):
        all_specs = [parse_b4_spec(item) for item in e2_cfg["scenarios"]]
    else:
        all_specs = default_b4_scenarios("fast")

    if scenarios is not None:
        wanted = {str(s).strip() for s in scenarios}
        specs = [
            sp
            for sp in all_specs
            if sp.to_dict() and any(
                key in wanted
                for key in (
                    f"b4_a{sp.a:g}_b{sp.b:g}_c{sp.c:g}_m{sp.m}_k{sp.k}_d{sp.d}",
                    __import__("privci_j.benchmarks.synthetic", fromlist=["b4_scenario_name"]).b4_scenario_name(sp),
                )
            )
        ]
        if not specs:
            raise ValueError(f"No B4 scenarios matched {sorted(wanted)}.")
    else:
        specs = all_specs

    target_methods = (
        [str(m).strip().lower() for m in methods]
        if methods is not None
        else [str(m).strip().lower() for m in e2_cfg.get("methods", DEFAULT_E2_METHODS)]
    )
    target_eps = (
        [float(e) for e in eps_list]
        if eps_list is not None
        else [float(e) for e in e2_cfg.get("eps", exp_cfg.get("eps", [0.5, 5.0]))]
    )
    target_n = (
        [int(n) for n in n_list]
        if n_list is not None
        else [int(n) for n in e2_cfg.get("n_list", [1000, 10000])]
    )
    target_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in e2_cfg.get("seeds", exp_cfg.get("seeds", [0, 1, 2]))]
    )
    delta = float(e2_cfg.get("delta", exp_cfg.get("delta", 1e-9)))
    aim_kwargs = dict(e2_cfg.get("aim") or {})
    mst_kwargs = dict(e2_cfg.get("mst") or {})
    privbayes_kwargs = dict(e2_cfg.get("privbayes") or {})
    privcir_kwargs = dict(e2_cfg.get("privcir") or {})
    max_exact_cells = int(e2_cfg.get("max_exact_cells", 1_000_000))
    use_track_memory = (
        bool(track_memory)
        if track_memory is not None
        else bool(e2_cfg.get("track_memory", True))
    )

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e2.csv"

    existing_df = load_existing_csv(csv_path, E2_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )

    config_hash = make_config_hash(cfg, experiment="e2")
    git_commit = get_git_commit(repo_root)

    from privci_j.benchmarks.synthetic import b4_scenario_name

    # Build list of cell tasks, skipping cells where every requested method is already cached
    tasks: list[tuple[B4Spec, int, float, int]] = []
    for sp in specs:
        ds_name = b4_scenario_name(sp)
        for n_val in target_n:
            for eps_val in target_eps:
                eps_tok = format_eps_token(eps_val)
                for seed_val in target_seeds:
                    all_cached = all(
                        is_run_cached(
                            f"e2_B4_{ds_name}_n{n_val}_e{eps_tok}_s{seed_val}_{m}_{_method_variant(m)}",
                            structures_dir,
                            cached_run_ids,
                            overwrite,
                            expected_config_hash=config_hash,
                        )
                        for m in target_methods
                    )
                    if not all_cached:
                        tasks.append((sp, int(n_val), float(eps_val), int(seed_val)))

    if not tasks:
        if not csv_path.is_file():
            merge_and_save_csv(csv_path, existing_df, [], columns=E2_CSV_COLUMNS)
        return csv_path

    configure_single_thread_env()
    if workers == 1:
        for sp, n_val, eps_val, seed_val in tasks:
            b4_data = generate_b4_dataset(
                sp, n=n_val, seed=seed_val, max_exact_cells=max_exact_cells
            )
            rows, payloads = run_e2_cell(
                b4_data,
                methods=target_methods,
                eps=eps_val,
                delta=delta,
                seed=seed_val,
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
                    csv_path, existing_df, rows, columns=E2_CSV_COLUMNS
                )
            maybe_clear_jax_caches()
    else:
        payload_tasks = [
            {
                "spec": sp.to_dict(),
                "n_train": n_val,
                "eps": eps_val,
                "delta": delta,
                "seed": seed_val,
                "methods": target_methods,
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
            for sp, n_val, eps_val, seed_val in tasks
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
                        csv_path, existing_df, rows, columns=E2_CSV_COLUMNS
                    )

    if not csv_path.is_file():
        merge_and_save_csv(csv_path, existing_df, [], columns=E2_CSV_COLUMNS)

    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run E2 controlled crossover experiment on B4 synthetic benchmark."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/journal/fast.yaml",
        help="Path to journal YAML config (e.g. config/journal/fast.yaml).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory override (defaults to config output_dir or results/journal).",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Optional comma-separated B4 scenario names.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=None,
        help="Optional comma-separated method subset.",
    )
    parser.add_argument(
        "--eps",
        type=str,
        default=None,
        help="Optional comma-separated epsilon list (e.g. '0.5,5.0').",
    )
    parser.add_argument(
        "--n-list",
        type=str,
        default=None,
        help="Optional comma-separated sample sizes (e.g. '1000,10000').",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated seed list (e.g. '0,1,2').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even when cached structure JSON and CSV rows exist.",
    )
    parser.add_argument(
        "--no-track-memory",
        action="store_true",
        help="Disable tracemalloc memory tracking to avoid JAX tracing overhead.",
    )
    args = parser.parse_args(argv)

    scenarios = parse_csv_list(args.scenarios)
    methods = parse_csv_list(args.methods)
    eps_raw = parse_csv_list(args.eps)
    eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
    n_raw = parse_csv_list(args.n_list)
    n_list = [int(n) for n in n_raw] if n_raw is not None else None
    seeds_raw = parse_csv_list(args.seeds)
    seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

    out_csv = run_e2(
        args.config,
        out_dir=args.out_dir,
        scenarios=scenarios,
        methods=methods,
        eps_list=eps_list,
        n_list=n_list,
        seeds=seeds,
        workers=int(args.workers),
        overwrite=args.overwrite,
        track_memory=(False if args.no_track_memory else None),
    )
    print(f"E2 complete: {out_csv}")


if __name__ == "__main__":
    main()
