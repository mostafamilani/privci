"""E9 experiment runner: scalability over d, k, N, and |C| (B5) plus admission micro-benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping, Sequence
import warnings

from mbi import Domain
import numpy as np
import pandas as pd

from privci_j.benchmarks.scalability import (
    B5Spec,
    b5_scenario_name,
    benchmark_admission_overhead,
    default_b5_scenarios,
    generate_b5_dataset,
    parse_b5_spec,
)
from privci_j.benchmarks.synthetic import SyntheticBenchmarkData
from privci_j.constraints import CISpec, load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    atomic_replace_with_retry,
    base_family,
    build_synthesizer,
    configure_single_thread_env,
    format_eps_token,
    get_git_commit,
    is_hard_structural,
    is_run_cached,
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
    resolve_aim_kwargs,
    resolve_config_path,
    resolve_out_dir,
    resolve_privbayes_kwargs,
    write_structure_json,
)
from privci_j.ledger import eps_delta_to_rho
from privci_j.metrics.constraint import model_cmi, table_cmi
from privci_j.metrics.fidelity import tvd_k
from privci_j.models import ProbModel

E9_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS

DEFAULT_E9_METHODS: tuple[str, ...] = (
    "privci_mst",
    "mst",
    "privci_aim",
    "aim",
    "privci_privbayes",
    "privbayes",
)

MICROBENCH_COLUMNS: tuple[str, ...] = (
    "d",
    "n_constraints",
    "n_queries",
    "multi_sep_total_s",
    "multi_sep_us_per_call",
    "dsep_total_s",
    "dsep_us_per_call",
    "dsep_over_sep_ratio",
    "legacy_path_total_s",
    "legacy_path_us_per_call",
    "legacy_over_sep_ratio",
)


def _safe_model_cmis(
    model: ProbModel | None,
    constraints: Sequence[CISpec],
    *,
    is_structural: bool,
    method: str,
    run_id: str,
) -> dict[str, float] | None:
    """Compute low-order model_cmi(X U Y U Z) per constraint without full k^d materialization."""
    if model is None:
        return None
    out: dict[str, float] = {}
    for c in constraints:
        try:
            val = model_cmi(model, c)
        except (MemoryError, ValueError, RuntimeError) as exc:
            warnings.warn(
                f"Skipping model_cmi for '{c.name}' on {run_id} ({type(exc).__name__}: {exc}).",
                UserWarning,
                stacklevel=2,
            )
            return None
        if val is None or not math.isfinite(float(val)):
            return None
        fval = float(val)
        if is_structural and fval > 1e-8:
            raise RuntimeError(
                f"Structural method {method} violated CI '{c.name}' on {run_id}: "
                f"model_cmi={fval:.3e} > 1e-8."
            )
        out[c.name] = fval
    return out


def _save_microbench_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows), columns=list(MICROBENCH_COLUMNS))
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            df.to_csv(f, index=False)
        atomic_replace_with_retry(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _family_max_dim(
    fam: str,
    aim_kwargs: Mapping[str, Any] | None,
    mst_kwargs: Mapping[str, Any] | None,
    privbayes_kwargs: Mapping[str, Any] | None,
) -> int | None:
    src = {
        "aim": aim_kwargs,
        "mst": mst_kwargs,
        "privbayes": privbayes_kwargs,
    }.get(fam)
    if src is None or src.get("max_dim") is None:
        return None
    return int(src["max_dim"])


def run_e9_cell(
    b5_data: SyntheticBenchmarkData,
    spec: B5Spec,
    *,
    methods: Sequence[str],
    eps: float,
    delta: float,
    seed: int,
    aim_kwargs: Mapping[str, Any] | None = None,
    mst_kwargs: Mapping[str, Any] | None = None,
    privbayes_kwargs: Mapping[str, Any] | None = None,
    config_hash: str,
    git_commit: str,
    structures_dir: Path,
    overwrite: bool = False,
    cached_run_ids: set[str] | None = None,
    track_memory: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    """Run all requested E9 scalability methods for one (B5Spec, eps, seed) cell."""
    dom: Domain = b5_data.domain
    constraints = b5_data.spec.constraints
    ds_name = b5_scenario_name(spec)
    n_train = len(b5_data.train.df)
    rho = eps_delta_to_rho(float(eps), float(delta))
    eps_tok = format_eps_token(eps)
    c_set_label = f"k{spec.n_constraints}"
    cached = cached_run_ids or set()

    method_list: list[str] = []
    for raw_m in methods:
        m_norm = str(raw_m).strip().lower()
        max_d = _family_max_dim(
            base_family(m_norm), aim_kwargs, mst_kwargs, privbayes_kwargs
        )
        if max_d is not None and spec.d > max_d:
            warnings.warn(
                f"Skipping {m_norm} on {ds_name}: d={spec.d} > max_dim={max_d}.",
                UserWarning,
                stacklevel=2,
            )
            continue
        method_list.append(m_norm)

    run_ids = {
        m: f"e9_B5_{ds_name}_e{eps_tok}_s{int(seed)}_{m}_{method_variant(m)}"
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
    ak.pop("max_dim", None)
    mk = dict(mst_kwargs or {})
    mk.pop("max_dim", None)
    pbk = resolve_privbayes_kwargs(privbayes_kwargs, len(dom.attrs))
    pbk.pop("max_dim", None)
    resolved_privbayes_degree = int(pbk.get("degree", 2))
    resolved_aim_degree = int(ak.get("degree", 3))
    resolved_aim_rounds = (
        int(ak["rounds"])
        if ak.get("rounds") is not None
        else 16 * len(dom.attrs)
    )

    all_rows: list[dict[str, Any]] = []
    all_payloads: list[tuple[Path, dict[str, Any]]] = []

    for m in uncached:
        rid = run_ids[m]
        variant = method_variant(m)
        fam = base_family(m)
        is_structural = is_hard_structural(m)
        is_unc = m in ("mst", "aim", "privbayes")
        fit_constraints = [] if is_unc else constraints

        mem_state = measure_peak_mb_start(track_memory)
        synth = build_synthesizer(
            m,
            aim_kwargs=ak,
            mst_kwargs=mk,
            privbayes_kwargs=pbk,
        )
        res = synth.fit(b5_data.train, dom, fit_constraints, rho, int(seed))
        t_s0 = time.perf_counter()
        synth_df = res.sample(n_train)
        t_sample = time.perf_counter() - t_s0
        peak_mb = measure_peak_mb_end(mem_state)

        res.ledger.assert_within_budget()
        rho_spent = float(res.ledger.spent)
        if rho_spent > rho + 1e-12:
            raise RuntimeError(
                f"Budget exceeded for {rid}: rho_spent={rho_spent:.12g} > rho={rho:.12g}."
            )

        timings = {str(k): float(v) for k, v in res.timings.items()}
        timings["sample"] = float(t_sample)
        timings["total"] = float(timings.get("total", 0.0)) + float(t_sample)
        total_s = float(timings.get("total", 0.0))
        adm_s = float(timings.get("admission", 0.0))
        adm_frac = float(adm_s / total_s) if total_s > 0.0 else 0.0

        table_cmis = {
            c.name: float(table_cmi(synth_df, c, domain=dom)) for c in constraints
        }
        max_tbl_cmi = float(max(table_cmis.values())) if table_cmis else 0.0
        model_cmis = _safe_model_cmis(
            res.model,
            constraints,
            is_structural=is_structural,
            method=m,
            run_id=rid,
        )
        max_mod_cmi = (
            float(max(model_cmis.values())) if model_cmis else None
        )

        tvd_1 = tvd_k(b5_data.train.df, synth_df, dom, 1, max_scopes=200, seed=seed)
        tvd_2 = tvd_k(b5_data.train.df, synth_df, dom, 2, max_scopes=200, seed=seed)

        rej_per_round = [int(x) for x in (res.structure.get("n_rejected_per_round") or ())]
        n_rej_total = int(res.structure.get("n_rejected_total", sum(rej_per_round)))
        mean_rej = (
            float(np.mean(rej_per_round)) if rej_per_round else 0.0
        )

        rows: list[dict[str, Any]] = []

        def _add(metric: str, metric_key: str, val: float) -> None:
            rows.append(
                make_csv_row(
                    experiment="e9",
                    benchmark="B5",
                    dataset=ds_name,
                    constraint_set=c_set_label,
                    method=m,
                    variant=variant,
                    eps=float(eps),
                    delta=float(delta),
                    rho=float(rho),
                    n_frac=1.0,
                    n_train=n_train,
                    seed=int(seed),
                    fold=0,
                    metric=metric,
                    metric_key=metric_key,
                    value=val,
                    run_id=rid,
                )
            )

        _add("tvd_k", "1", tvd_1)
        _add("tvd_k", "2", tvd_2)
        for c_name, t_cmi in table_cmis.items():
            _add("table_cmi", c_name, t_cmi)
        _add("max_table_cmi", "all", max_tbl_cmi)
        if model_cmis is not None and max_mod_cmi is not None:
            for c_name, m_cmi in model_cmis.items():
                _add("model_cmi", c_name, m_cmi)
            _add("max_model_cmi", "all", max_mod_cmi)

        for phase, t_val in timings.items():
            _add("runtime_s", phase, t_val)
        _add("admission_overhead_frac", "all", adm_frac)
        _add("n_rejected_total", "all", float(n_rej_total))
        _add("mean_rejected_per_round", "all", mean_rej)
        if "rounds_completed" in res.structure:
            _add("rounds_completed", "all", float(res.structure["rounds_completed"]))

        _add("dim_d", "all", float(spec.d))
        _add("card_k", "all", float(spec.k))
        _add("n_constraints", "all", float(spec.n_constraints))
        if fam == "privbayes":
            _add("privbayes_degree", "all", float(resolved_privbayes_degree))
        elif fam == "aim":
            _add("aim_degree", "all", float(resolved_aim_degree))
            _add("aim_rounds", "all", float(resolved_aim_rounds))

        _add("rho_spent", "ledger", rho_spent)
        if track_memory:
            _add("peak_mem_mb", "total", float(peak_mb))

        payload: dict[str, Any] = {
            "run_id": rid,
            "experiment": "e9",
            "benchmark": "B5",
            "dataset": ds_name,
            "constraint_set": c_set_label,
            "b5_spec": spec.to_dict(),
            "constraints": [c.to_dict() for c in constraints],
            "method": m,
            "variant": variant,
            "n_train": int(n_train),
            "seed": int(seed),
            "eps": float(eps),
            "delta": float(delta),
            "rho": float(rho),
            "privbayes_degree": resolved_privbayes_degree if fam == "privbayes" else None,
            "aim_degree": resolved_aim_degree if fam == "aim" else None,
            "aim_rounds": resolved_aim_rounds if fam == "aim" else None,
            "scopes": res.structure.get("scopes", []),
            "edges": res.structure.get("edges", []),
            "dag_parents": res.structure.get("dag_parents"),
            "n_rejected_per_round": rej_per_round,
            "n_rejected_total": n_rej_total,
            "mean_rejected_per_round": mean_rej,
            "rounds_completed": res.structure.get("rounds_completed"),
            "ledger": res.ledger.to_dict(),
            "timings": timings,
            "admission_overhead_frac": adm_frac,
            "peak_mem_mb": float(peak_mb),
            "metrics_summary": {
                "tvd_1": tvd_1,
                "tvd_2": tvd_2,
                "max_table_cmi": max_tbl_cmi,
                "max_model_cmi": max_mod_cmi,
            },
            "config_hash": config_hash,
            "git_commit": git_commit,
        }
        all_rows.extend(rows)
        all_payloads.append((structures_dir / f"{rid}.json", payload))

    return all_rows, all_payloads


def _worker_init() -> None:
    configure_single_thread_env()


def _run_cell_worker(
    task: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    spec = parse_b5_spec(task["spec_dict"])
    b5_data = generate_b5_dataset(spec, seed=int(task["seed"]))
    rows, payloads = run_e9_cell(
        b5_data,
        spec,
        methods=task["methods"],
        eps=float(task["eps"]),
        delta=float(task["delta"]),
        seed=int(task["seed"]),
        aim_kwargs=task["aim_kwargs"],
        mst_kwargs=task["mst_kwargs"],
        privbayes_kwargs=task["privbayes_kwargs"],
        config_hash=str(task["config_hash"]),
        git_commit=str(task["git_commit"]),
        structures_dir=Path(task["structures_dir"]),
        overwrite=bool(task["overwrite"]),
        cached_run_ids=set(task["cached_run_ids"]),
        track_memory=bool(task["track_memory"]),
    )
    maybe_clear_jax_caches()
    return rows, [(str(p), pay) for p, pay in payloads]


def run_e9(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    scenarios: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    workers: int = 1,
    overwrite: bool = False,
    track_memory: bool | None = None,
) -> Path:
    """Run E9 B5 scalability sweeps plus the standalone admission micro-benchmark."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}
    e9_cfg = cfg.get("e9") or {}

    raw_scenarios = e9_cfg.get("scenarios")
    if raw_scenarios:
        all_specs = [parse_b5_spec(item) for item in raw_scenarios]
    else:
        all_specs = default_b5_scenarios("fast")

    if scenarios is not None:
        wanted = {str(s).strip() for s in scenarios}
        target_specs = [sp for sp in all_specs if b5_scenario_name(sp) in wanted]
        if not target_specs:
            raise ValueError(
                f"No E9 scenarios matched {sorted(wanted)}; "
                f"available: {[b5_scenario_name(sp) for sp in all_specs]}."
            )
    else:
        target_specs = all_specs

    target_methods = (
        [str(m).strip().lower() for m in methods]
        if methods is not None
        else [str(m).strip().lower() for m in e9_cfg.get("methods", DEFAULT_E9_METHODS)]
    )
    target_eps = (
        [float(e) for e in eps_list]
        if eps_list is not None
        else [float(e) for e in e9_cfg.get("eps", [1.0])]
    )
    target_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in e9_cfg.get("seeds", [0, 1])]
    )
    delta = float(e9_cfg.get("delta", exp_cfg.get("delta", 1e-9)))
    aim_kwargs = dict(e9_cfg.get("aim") or {})
    mst_kwargs = dict(e9_cfg.get("mst") or {})
    privbayes_kwargs = dict(e9_cfg.get("privbayes") or {})
    use_track_memory = (
        bool(track_memory)
        if track_memory is not None
        else bool(e9_cfg.get("track_memory", False))
    )

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e9.csv"
    micro_path = resolved_out / "e9_admission_microbench.csv"

    micro_cfg = dict(e9_cfg.get("admission_microbench") or {})
    if overwrite or not micro_path.is_file():
        d_list = tuple(int(d) for d in micro_cfg.get("d_list", (10, 20, 50, 100)))
        nc_list = tuple(
            int(c) for c in micro_cfg.get("n_constraints_list", (1, 2, 3, 5))
        )
        n_q = int(micro_cfg.get("n_queries", 200))
        micro_rows = benchmark_admission_overhead(
            d_list=d_list,
            n_constraints_list=nc_list,
            n_queries=n_q,
            seed=0,
        )
        _save_microbench_csv(micro_path, micro_rows)

    existing_df = load_existing_csv(csv_path, E9_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )

    config_hash = make_config_hash(cfg, experiment="e9")
    git_commit = get_git_commit(repo_root)

    tasks: list[tuple[B5Spec, float, int]] = []
    for sp in target_specs:
        ds_name = b5_scenario_name(sp)
        eff_methods = [
            m
            for m in target_methods
            if (
                (max_d := _family_max_dim(base_family(m), aim_kwargs, mst_kwargs, privbayes_kwargs)) is None
                or sp.d <= max_d
            )
        ]
        for eps_val in target_eps:
            eps_tok = format_eps_token(eps_val)
            for seed_val in target_seeds:
                all_cached = all(
                    is_run_cached(
                        f"e9_B5_{ds_name}_e{eps_tok}_s{seed_val}_{m}_{method_variant(m)}",
                        structures_dir,
                        cached_run_ids,
                        overwrite,
                        expected_config_hash=config_hash,
                    )
                    for m in eff_methods
                )
                if not all_cached:
                    tasks.append((sp, float(eps_val), int(seed_val)))

    if not tasks:
        if not csv_path.is_file():
            merge_and_save_csv(csv_path, existing_df, [], columns=E9_CSV_COLUMNS)
        return csv_path

    configure_single_thread_env()
    if workers == 1:
        for sp, eps_val, seed_val in tasks:
            b5_data = generate_b5_dataset(sp, seed=seed_val)
            rows, payloads = run_e9_cell(
                b5_data,
                sp,
                methods=target_methods,
                eps=eps_val,
                delta=delta,
                seed=seed_val,
                aim_kwargs=aim_kwargs,
                mst_kwargs=mst_kwargs,
                privbayes_kwargs=privbayes_kwargs,
                config_hash=config_hash,
                git_commit=git_commit,
                structures_dir=structures_dir,
                overwrite=overwrite,
                cached_run_ids=cached_run_ids,
                track_memory=use_track_memory,
            )
            for jpath, payload in payloads:
                write_structure_json(jpath, payload)
                cached_run_ids.add(str(payload["run_id"]))
            if rows:
                existing_df = merge_and_save_csv(
                    csv_path, existing_df, rows, columns=E9_CSV_COLUMNS
                )
            maybe_clear_jax_caches()
    else:
        worker_tasks = [
            {
                "spec_dict": sp.to_dict(),
                "methods": target_methods,
                "eps": eps_val,
                "delta": delta,
                "seed": seed_val,
                "aim_kwargs": aim_kwargs,
                "mst_kwargs": mst_kwargs,
                "privbayes_kwargs": privbayes_kwargs,
                "config_hash": config_hash,
                "git_commit": git_commit,
                "structures_dir": str(structures_dir),
                "overwrite": overwrite,
                "cached_run_ids": list(cached_run_ids),
                "track_memory": use_track_memory,
            }
            for sp, eps_val, seed_val in tasks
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
                        csv_path, existing_df, rows, columns=E9_CSV_COLUMNS
                    )

    if not csv_path.is_file():
        merge_and_save_csv(csv_path, existing_df, [], columns=E9_CSV_COLUMNS)
    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run E9 scalability experiment (B5).")
    parser.add_argument("--config", type=str, default="config/journal/fast.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--scenarios", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    parser.add_argument("--eps", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    mem_group = parser.add_mutually_exclusive_group()
    mem_group.add_argument("--track-memory", action="store_true")
    mem_group.add_argument("--no-track-memory", action="store_true")
    args = parser.parse_args(argv)

    eps_raw = parse_csv_list(args.eps)
    seeds_raw = parse_csv_list(args.seeds)
    track_override: bool | None = None
    if args.track_memory:
        track_override = True
    elif args.no_track_memory:
        track_override = False

    out_csv = run_e9(
        args.config,
        out_dir=args.out_dir,
        scenarios=parse_csv_list(args.scenarios),
        methods=parse_csv_list(args.methods),
        eps_list=[float(e) for e in eps_raw] if eps_raw is not None else None,
        seeds=[int(s) for s in seeds_raw] if seeds_raw is not None else None,
        workers=int(args.workers),
        overwrite=bool(args.overwrite),
        track_memory=track_override,
    )
    print(f"E9 complete: {out_csv}")


if __name__ == "__main__":
    main()
