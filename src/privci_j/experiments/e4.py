"""E4 experiment runner: exact certification and wrong-graph / moral-graph ablations on B1."""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import warnings

from mbi import Domain
import pandas as pd

from privci_j.benchmarks.real import RealFoldData, load_real_fold
from privci_j.constraints import load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    base_family,
    build_synthesizer,
    configure_single_thread_env,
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
from privci_j.metrics.constraint import (
    cmi_floor_simulated,
    cmi_floor_simulated_stats,
    evaluate_constraints,
)
from privci_j.metrics.fidelity import (
    build_opt_repair_reference,
    tvd_k,
    tvd_to_opt,
)
from privci_j.metrics.structure import summarize_structure
from privci_j.models import ProbModel

E4_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS

DEFAULT_E4_METHODS: tuple[str, ...] = (
    "privci_mst",
    "privci_aim",
    "privci_aim_direct_only",
    "privci_aim_triangulated",
    "privci_privbayes",
    "privci_privbayes_moral",
    "prefair_g",
    "mst",
    "aim",
    "privbayes",
    "privcir",
)


def compute_e4_simulated_floor_stats(
    fold_data: RealFoldData,
    *,
    n_floor_sims: int = 50,
) -> dict[str, dict[str, float]]:
    """Compute deterministic simulated CMI floor stats (mean, p05, p95) seeded by (dataset, fold, constraint)."""
    if n_floor_sims <= 0:
        return {}
    n_train = len(fold_data.train.df)
    floors: dict[str, dict[str, float]] = {}
    for c in fold_data.spec.constraints:
        fl_seed = deterministic_seed_token("e4_floor", fold_data.dataset, fold_data.fold, c.name)
        floors[c.name] = cmi_floor_simulated_stats(
            fold_data.train.df,
            fold_data.domain,
            c,
            n_train,
            n_sims=int(n_floor_sims),
            seed=fl_seed,
        )
    return floors


def compute_e4_simulated_floors(
    fold_data: RealFoldData,
    *,
    n_floor_sims: int = 50,
) -> dict[str, float]:
    """Compute deterministic simulated CMI floors seeded purely by (dataset, fold, constraint)."""
    stats = compute_e4_simulated_floor_stats(fold_data, n_floor_sims=n_floor_sims)
    return {k: float(v["mean"]) for k, v in stats.items()}


def _evaluate_and_emit(
    *,
    fold_data: RealFoldData,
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
    floor_sim_map: Mapping[str, float | Mapping[str, float]],
    extra_rejections_vs_sep: int | None,
    extra_rejections_vs_dsep: int | None,
    config_hash: str,
    git_commit: str,
    track_memory: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dom: Domain = fold_data.domain
    constraints = fold_data.spec.constraints
    primary = constraints[0]
    n_train = len(fold_data.train.df)
    is_structural = is_hard_structural(method)
    fam = base_family(method)

    ledger.assert_within_budget()
    rho_spent = float(ledger.spent)
    if rho_spent > rho + 1e-12:
        raise RuntimeError(
            f"Budget exceeded for {run_id}: rho_spent={rho_spent:.12g} > rho={rho:.12g}."
        )

    ci_eval = evaluate_constraints(
        constraints,
        synth_df=synth_df,
        domain=dom,
        model=model,
        seed=seed,
    )
    for c in constraints:
        c_stats = ci_eval["per_constraint"][c.name]
        if is_structural and float(c_stats["model_cmi"]) > 1e-8:
            raise RuntimeError(
                f"Structural method {method} violated CI '{c.name}' on {run_id}: "
                f"model_cmi={c_stats['model_cmi']:.3e} > 1e-8."
            )

    max_k = min(2, len(dom.attrs))
    tvd_vals = {
        str(k): tvd_k(fold_data.train.df, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    tvd_opt_2 = tvd_to_opt(opt_ref, synth_df, dom, max_k, seed=seed)

    struct_summary = summarize_structure(
        structure,
        unconstrained_structure=unconstrained_structure,
        real_df=fold_data.train.df if fam in ("mst", "prefair", "privcir") else None,
        domain=dom if fam in ("mst", "prefair", "privcir") else None,
    )

    rows: list[dict[str, Any]] = []

    def _add(metric: str, metric_key: str, val: float) -> None:
        rows.append(
            make_csv_row(
                experiment="e4",
                benchmark="B1",
                dataset=fold_data.dataset,
                constraint_set=primary.name,
                method=method,
                variant=variant,
                eps=eps,
                delta=delta,
                rho=rho,
                n_frac=1.0,
                n_train=n_train,
                seed=seed,
                fold=int(fold_data.fold),
                metric=metric,
                metric_key=metric_key,
                value=val,
                run_id=run_id,
            )
        )

    for c in constraints:
        c_stats = ci_eval["per_constraint"][c.name]
        if "model_cmi" in c_stats:
            m_cmi = float(c_stats["model_cmi"])
            _add("model_cmi", c.name, m_cmi)
            _add("model_ci_violated", c.name, 1.0 if m_cmi > 1e-8 else 0.0)
        _add("table_cmi", c.name, float(c_stats["table_cmi"]))
        _add("cmi_floor", c.name, float(c_stats["cmi_floor"]))
        if c.name in floor_sim_map:
            fl_entry = floor_sim_map[c.name]
            if isinstance(fl_entry, Mapping):
                _add("cmi_floor_sim", c.name, float(fl_entry["mean"]))
                if "p05" in fl_entry:
                    _add("cmi_floor_sim_p05", c.name, float(fl_entry["p05"]))
                if "p95" in fl_entry:
                    _add("cmi_floor_sim_p95", c.name, float(fl_entry["p95"]))
            else:
                _add("cmi_floor_sim", c.name, float(fl_entry))
        _add("ci_pvalue", c.name, float(c_stats["ci_pvalue"]))

    for k_str, v in tvd_vals.items():
        _add("tvd_k", k_str, v)
    _add("tvd_to_opt", str(max_k), tvd_opt_2)

    _add("n_rejected_total", "all", float(struct_summary["n_rejected_total"]))
    if extra_rejections_vs_sep is not None:
        _add("extra_rejections_vs_sep", "all", float(extra_rejections_vs_sep))
    if extra_rejections_vs_dsep is not None:
        _add("extra_rejections_vs_dsep", "all", float(extra_rejections_vs_dsep))
    if "colliders" in structure:
        _add("n_colliders", "all", float(len(structure.get("colliders") or ())))
        _add("n_proxy_colliders", "all", float(len(structure.get("proxy_colliders") or ())))

    _add("rho_spent", "ledger", rho_spent)
    for phase, t_val in timings.items():
        _add("runtime_s", str(phase), float(t_val))
    if track_memory:
        _add("peak_mem_mb", "total", float(peak_mem_mb))

    primary_c_stats = ci_eval["per_constraint"][primary.name]
    primary_floor_entry = floor_sim_map.get(primary.name)
    primary_floor_mean = (
        float(primary_floor_entry["mean"])
        if isinstance(primary_floor_entry, Mapping)
        else primary_floor_entry
    )
    payload_floor_map = {
        k: (dict(v) if isinstance(v, Mapping) else float(v))
        for k, v in floor_sim_map.items()
    }
    payload: dict[str, Any] = {
        "run_id": run_id,
        "experiment": "e4",
        "benchmark": "B1",
        "dataset": fold_data.dataset,
        "constraint_set": primary.name,
        "constraints": [c.to_dict() for c in constraints],
        "method": method,
        "variant": variant,
        "fold": int(fold_data.fold),
        "n_frac": 1.0,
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
        "extra_rejections_vs_sep": extra_rejections_vs_sep,
        "extra_rejections_vs_dsep": extra_rejections_vs_dsep,
        "cmi_floor_sim": payload_floor_map,
        "ledger": ledger.to_dict(),
        "timings": {str(k): float(v) for k, v in timings.items()},
        "peak_mem_mb": float(peak_mem_mb),
        "metrics_summary": {
            "model_cmi": (
                float(primary_c_stats["model_cmi"]) if "model_cmi" in primary_c_stats else None
            ),
            "table_cmi": float(primary_c_stats["table_cmi"]),
            "cmi_floor": float(primary_c_stats["cmi_floor"]),
            "cmi_floor_sim": primary_floor_mean,
            "tvd_2": float(tvd_vals.get("2", tvd_vals["1"])),
            "tvd_to_opt_2": float(tvd_opt_2),
            "n_rejected_total": int(struct_summary["n_rejected_total"]),
        },
        "config_hash": config_hash,
        "git_commit": git_commit,
    }
    return rows, payload


def run_e4_cell(
    fold_data: RealFoldData,
    *,
    methods: Sequence[str],
    eps: float,
    delta: float,
    seed: int,
    n_floor_sims: int = 50,
    floor_sim_cache: Mapping[str, float | Mapping[str, float]] | None = None,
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
    opt_ref: ProbModel | pd.DataFrame | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    """Run all requested E4 certification & ablation methods for one (dataset, fold, eps, seed)."""
    dom = fold_data.domain
    constraints = fold_data.spec.constraints
    primary = constraints[0]
    n_train = len(fold_data.train.df)
    rho = eps_delta_to_rho(float(eps), float(delta))
    eps_tok = format_eps_token(eps)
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

    # Order baselines before ablations so rejection counts are available cleanly
    priority = {
        "privci_aim": 0,
        "privci_privbayes": 1,
        "mst": 2,
        "aim": 3,
        "privbayes": 4,
    }
    method_list = sorted(method_list, key=lambda m: (priority.get(m, 10), method_list.index(m)))

    def _rid(m: str) -> str:
        return f"e4_B1_{fold_data.dataset}_f{fold_data.fold}_e{eps_tok}_s{int(seed)}_{m}_{method_variant(m)}"

    run_ids = {m: _rid(m) for m in method_list}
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

    if floor_sim_cache is not None:
        floor_sim_map = dict(floor_sim_cache)
    else:
        floor_sim_map = compute_e4_simulated_floor_stats(fold_data, n_floor_sims=n_floor_sims)

    if opt_ref is None:
        opt_seed = deterministic_seed_token("e4_opt", fold_data.dataset, fold_data.fold)
        opt_ref = build_opt_repair_reference(
            fold_data.train.df,
            dom,
            primary,
            seed=opt_seed,
            max_exact_cells=0,
        )

    rej_cache: dict[str, int] = {}
    unc_structures: dict[str, Mapping[str, Any]] = {}
    for probe in ("privci_aim", "privci_privbayes", "aim", "mst", "privbayes"):
        probe_path = structures_dir / f"{_rid(probe)}.json"
        if probe not in uncached:
            loaded = load_cached_structure_json(probe_path, expected_config_hash=config_hash)
            if loaded is not None:
                rej_cache[probe] = int(loaded.get("n_rejected_total", 0))
                if probe in ("aim", "mst", "privbayes"):
                    unc_structures[probe] = loaded

    all_rows: list[dict[str, Any]] = []
    all_payloads: list[tuple[Path, dict[str, Any]]] = []

    for m in uncached:
        rid = run_ids[m]
        variant = method_variant(m)
        fam = base_family(m)
        is_unc = m in ("mst", "aim", "privbayes")
        fit_constraints = [] if is_unc else constraints

        mem_state = measure_peak_mb_start(track_memory)
        synth = build_synthesizer(
            m,
            aim_kwargs=ak,
            mst_kwargs=mk,
            privbayes_kwargs=pbk,
            privcir_kwargs=pck,
        )
        res = synth.fit(fold_data.train, dom, fit_constraints, rho, int(seed))
        t_s0 = time.perf_counter()
        synth_df = res.sample(n_train)
        t_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        if is_unc:
            unc_structures[m] = res.structure
        rej_cache[m] = int(res.structure.get("n_rejected_total", 0))

        extra_vs_sep: int | None = None
        if m == "privci_aim_triangulated" and "privci_aim" in rej_cache:
            extra_vs_sep = int(rej_cache[m] - rej_cache["privci_aim"])

        extra_vs_dsep: int | None = None
        if m == "privci_privbayes_moral" and "privci_privbayes" in rej_cache:
            extra_vs_dsep = int(rej_cache[m] - rej_cache["privci_privbayes"])

        unc_key = "mst" if fam in ("prefair", "privcir") else fam
        timings = dict(res.timings)
        timings["sample"] = float(t_sample)
        timings["total"] = float(timings.get("total", 0.0)) + float(t_sample)

        rows, payload = _evaluate_and_emit(
            fold_data=fold_data,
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
            extra_rejections_vs_sep=extra_vs_sep,
            extra_rejections_vs_dsep=extra_vs_dsep,
            config_hash=config_hash,
            git_commit=git_commit,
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
    fold_data = load_real_fold(
        cfg,
        str(task["dataset"]),
        int(task["fold"]),
        n_frac=1.0,
        seed=0,
        repo_root=repo_root,
    )
    rows, payloads = run_e4_cell(
        fold_data,
        methods=task["methods"],
        eps=float(task["eps"]),
        delta=float(task["delta"]),
        seed=int(task["seed"]),
        n_floor_sims=int(task["n_floor_sims"]),
        floor_sim_cache=task["floor_sim_cache"],
        aim_kwargs=task["aim_kwargs"],
        mst_kwargs=task["mst_kwargs"],
        privbayes_kwargs=task["privbayes_kwargs"],
        privcir_kwargs=task["privcir_kwargs"],
        config_hash=str(task["config_hash"]),
        git_commit=str(task["git_commit"]),
        structures_dir=Path(task["structures_dir"]),
        overwrite=bool(task["overwrite"]),
        cached_run_ids=set(task["cached_run_ids"]),
        track_memory=bool(task["track_memory"]),
        opt_ref=task.get("opt_ref"),
    )
    maybe_clear_jax_caches()
    return rows, [(str(p), pay) for p, pay in payloads]


def run_e4(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    folds: Sequence[int] | None = None,
    methods: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    workers: int = 1,
    overwrite: bool = False,
    track_memory: bool | None = None,
) -> Path:
    """Run E4 certification and wrong-graph / moral-graph ablations on B1 datasets."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}
    e4_cfg = cfg.get("e4") or {}

    target_datasets = (
        [str(d).strip().lower() for d in datasets]
        if datasets is not None
        else [str(d).strip().lower() for d in e4_cfg.get("datasets", exp_cfg.get("datasets", []))]
    )
    target_folds = (
        [int(f) for f in folds]
        if folds is not None
        else [int(f) for f in e4_cfg.get("folds", exp_cfg.get("folds", [1]))]
    )
    target_methods = (
        [str(m).strip().lower() for m in methods]
        if methods is not None
        else [str(m).strip().lower() for m in e4_cfg.get("methods", DEFAULT_E4_METHODS)]
    )
    target_eps = (
        [float(e) for e in eps_list]
        if eps_list is not None
        else [float(e) for e in e4_cfg.get("eps", exp_cfg.get("eps", [0.5, 5.0]))]
    )
    target_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in e4_cfg.get("seeds", exp_cfg.get("seeds", [0, 1, 2]))]
    )
    if not target_datasets:
        raise ValueError("No datasets configured or provided for E4.")

    delta = float(e4_cfg.get("delta", exp_cfg.get("delta", 1e-9)))
    n_floor_sims = int(e4_cfg.get("n_floor_sims", 50))
    aim_kwargs = dict(e4_cfg.get("aim") or {})
    mst_kwargs = dict(e4_cfg.get("mst") or {})
    privbayes_kwargs = dict(e4_cfg.get("privbayes") or {})
    privcir_kwargs = dict(e4_cfg.get("privcir") or {})
    use_track_memory = (
        bool(track_memory)
        if track_memory is not None
        else bool(e4_cfg.get("track_memory", True))
    )

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e4.csv"

    existing_df = load_existing_csv(csv_path, E4_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )

    config_hash = make_config_hash(cfg, experiment="e4")
    git_commit = get_git_commit(repo_root)

    from privci_j.constraints import load_constraints

    tasks: list[tuple[str, int, float, int]] = []
    for ds_name in target_datasets:
        ds_constraints = load_constraints(cfg, ds_name)
        eff_methods = [
            m
            for m in target_methods
            if not (m == "privcir" and not privcir_supports_constraints(ds_constraints))
        ]
        for fold in target_folds:
            for eps_val in target_eps:
                eps_tok = format_eps_token(eps_val)
                for seed_val in target_seeds:
                    all_cached = all(
                        is_run_cached(
                            f"e4_B1_{ds_name}_f{fold}_e{eps_tok}_s{seed_val}_{m}_{method_variant(m)}",
                            structures_dir,
                            cached_run_ids,
                            overwrite,
                            expected_config_hash=config_hash,
                        )
                        for m in eff_methods
                    )
                    if not all_cached:
                        tasks.append((ds_name, int(fold), float(eps_val), int(seed_val)))

    if not tasks:
        if not csv_path.is_file():
            merge_and_save_csv(csv_path, existing_df, [], columns=E4_CSV_COLUMNS)
        return csv_path

    # Precompute deterministic simulated CMI floors and OptRepair reference once per needed (dataset, fold)
    floor_cache: dict[tuple[str, int], dict[str, dict[str, float]]] = {}
    fold_cache: dict[tuple[str, int], RealFoldData] = {}
    opt_cache: dict[tuple[str, int], pd.DataFrame] = {}
    needed_folds = sorted({(ds_name, fold) for ds_name, fold, _, _ in tasks})
    for ds_name, fold in needed_folds:
        fd = load_real_fold(cfg, ds_name, fold, n_frac=1.0, seed=0, repo_root=repo_root)
        fold_cache[(ds_name, fold)] = fd
        floor_cache[(ds_name, fold)] = compute_e4_simulated_floor_stats(
            fd, n_floor_sims=n_floor_sims
        )
        opt_seed = deterministic_seed_token("e4_opt", ds_name, fold)
        opt_cache[(ds_name, fold)] = build_opt_repair_reference(
            fd.train.df,
            fd.domain,
            fd.spec.constraints[0],
            seed=opt_seed,
            max_exact_cells=0,
        )

    configure_single_thread_env()
    if workers == 1:
        for ds_name, fold, eps_val, seed_val in tasks:
            fkey = (ds_name, fold)
            rows, payloads = run_e4_cell(
                fold_cache[fkey],
                methods=target_methods,
                eps=eps_val,
                delta=delta,
                seed=seed_val,
                n_floor_sims=n_floor_sims,
                floor_sim_cache=floor_cache[fkey],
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
                opt_ref=opt_cache[fkey],
            )
            for jpath, payload in payloads:
                write_structure_json(jpath, payload)
                cached_run_ids.add(str(payload["run_id"]))
            if rows:
                existing_df = merge_and_save_csv(
                    csv_path, existing_df, rows, columns=E4_CSV_COLUMNS
                )
            maybe_clear_jax_caches()
    else:
        payload_tasks = [
            {
                "cfg": cfg,
                "repo_root": str(repo_root),
                "dataset": ds_name,
                "fold": fold,
                "eps": eps_val,
                "delta": delta,
                "seed": seed_val,
                "methods": target_methods,
                "n_floor_sims": n_floor_sims,
                "floor_sim_cache": floor_cache[(ds_name, fold)],
                "opt_ref": opt_cache[(ds_name, fold)],
                "aim_kwargs": aim_kwargs,
                "mst_kwargs": mst_kwargs,
                "privbayes_kwargs": privbayes_kwargs,
                "privcir_kwargs": privcir_kwargs,
                "config_hash": config_hash,
                "git_commit": git_commit,
                "structures_dir": str(structures_dir),
                "overwrite": overwrite,
                "cached_run_ids": sorted(cached_run_ids),
                "track_memory": use_track_memory,
            }
            for ds_name, fold, eps_val, seed_val in tasks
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
                        csv_path, existing_df, rows, columns=E4_CSV_COLUMNS
                    )

    if not csv_path.is_file():
        merge_and_save_csv(csv_path, existing_df, [], columns=E4_CSV_COLUMNS)

    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run E4 certification and wrong-graph / moral-graph ablations on B1."
    )
    parser.add_argument("--config", type=str, default="config/journal/fast.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--folds", type=str, default=None)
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
    methods = parse_csv_list(args.methods)
    eps_raw = parse_csv_list(args.eps)
    eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
    seeds_raw = parse_csv_list(args.seeds)
    seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

    out_csv = run_e4(
        args.config,
        out_dir=args.out_dir,
        datasets=datasets,
        folds=folds,
        methods=methods,
        eps_list=eps_list,
        seeds=seeds,
        workers=int(args.workers),
        overwrite=args.overwrite,
        track_memory=(False if args.no_track_memory else None),
    )
    print(f"E4 complete: {out_csv}")


if __name__ == "__main__":
    main()
