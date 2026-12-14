"""E1 experiment runner: non-private price of structure & reference tree analysis (B1 & B4)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from mbi import Dataset, Domain
import pandas as pd

from privci_j.benchmarks.real import RealFoldData, load_real_fold
from privci_j.benchmarks.synthetic import (
    B4Spec,
    SyntheticBenchmarkData,
    default_b4_scenarios,
    generate_b4_dataset,
    parse_b4_spec,
)
from privci_j.constraints import CISpec, load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    get_git_commit,
    is_run_cached,
    load_existing_csv,
    make_config_hash,
    make_csv_row,
    merge_and_save_csv,
    parse_csv_list,
    resolve_config_path,
    resolve_out_dir,
    write_structure_json,
)
from privci_j.ledger import PrivacyLedger
from privci_j.methods.references import ChowLiu, ChowLiuCI
from privci_j.metrics.theory import (
    BestSplit,
    bestsplit_permutation_null,
    bestsplit_waterfall,
    structural_cost,
)
from privci_j.models import exact_model_cmi

E1_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS
_E1_METHODS: tuple[str, ...] = ("best_split", "chow_liu", "chow_liu_ci")


def _make_e1_row(
    *,
    benchmark: str,
    dataset: str,
    constraint_set: str,
    method: str,
    variant: str,
    n_train: int,
    fold: int,
    metric: str,
    metric_key: str,
    value: float,
    run_id: str,
) -> dict[str, Any]:
    return make_csv_row(
        experiment="e1",
        benchmark=benchmark,
        dataset=dataset,
        constraint_set=constraint_set,
        method=method,
        variant=variant,
        eps=float("inf"),
        delta=0.0,
        rho=float("inf"),
        n_frac=1.0,
        n_train=int(n_train),
        seed=0,
        fold=int(fold),
        metric=metric,
        metric_key=metric_key,
        value=value,
        run_id=run_id,
    )


def _run_e1_on_dataset(
    *,
    benchmark: str,
    dataset_name: str,
    fold: int,
    train: Dataset,
    domain: Domain,
    constraints: Sequence[CISpec],
    domain_adjustments: Mapping[str, tuple[int, int]],
    run_id_prefix: str,
    extra_json: Mapping[str, Any] | None,
    config_hash: str,
    git_commit: str,
    structures_dir: Path,
    overwrite: bool,
    cached_run_ids: set[str],
) -> list[dict[str, Any]]:
    if not constraints:
        raise ValueError(f"Dataset '{dataset_name}' defines no CI constraints.")

    primary = constraints[0]
    constraint_set = primary.name
    n_train = len(train.df)
    dom_dict = {attr: int(domain[attr]) for attr in domain.attrs}
    adj_dict = {
        col: {"domain_json": int(old_k), "effective": int(new_k)}
        for col, (old_k, new_k) in domain_adjustments.items()
    }
    constraints_list = [c.to_dict() for c in constraints]
    extra = dict(extra_json or {})
    rows: list[dict[str, Any]] = []

    # 1. BestSplit + additive waterfall decomposition
    bs_run_id = f"{run_id_prefix}_best_split"
    if not is_run_cached(bs_run_id, structures_dir, cached_run_ids, overwrite):
        t0 = time.perf_counter()
        bs = BestSplit().fit(train, domain, primary)
        t_bs = time.perf_counter() - t0

        t1 = time.perf_counter()
        waterfall = bestsplit_waterfall(train, domain, bs)
        t_wf = time.perf_counter() - t1

        t2 = time.perf_counter()
        null_stats = bestsplit_permutation_null(
            train, domain, bs, n_perms=30, seed=int(fold)
        )
        t_null = time.perf_counter() - t2
        total_t = t_bs + t_wf + t_null

        bs_ledger = PrivacyLedger(0.0)
        bs_ledger.record_post_processing("best_split_non_private")

        rows.extend(
            [
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="repair_cost",
                    metric_key=constraint_set,
                    value=bs.repair_cost,
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="bestsplit_cost",
                    metric_key=constraint_set,
                    value=bs.bestsplit_cost,
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="price",
                    metric_key=constraint_set,
                    value=bs.price,
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="bestsplit_null",
                    metric_key=constraint_set,
                    value=null_stats["bestsplit_null_mean"],
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="repair_null",
                    metric_key=constraint_set,
                    value=null_stats["repair_null_mean"],
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="bestsplit_debiased",
                    metric_key=constraint_set,
                    value=null_stats["bestsplit_debiased"],
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="repair_debiased",
                    metric_key=constraint_set,
                    value=null_stats["repair_debiased"],
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="price_debiased",
                    metric_key=constraint_set,
                    value=null_stats["price_debiased"],
                    run_id=bs_run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="runtime_s",
                    metric_key="total",
                    value=total_t,
                    run_id=bs_run_id,
                ),
            ]
        )

        for attr, delta_val in bs.per_attr_delta.items():
            rows.append(
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="per_attr_delta",
                    metric_key=attr,
                    value=delta_val,
                    run_id=bs_run_id,
                )
            )

        for attr, wf_val in waterfall.items():
            rows.append(
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method="best_split",
                    variant="exact",
                    n_train=n_train,
                    fold=fold,
                    metric="waterfall_delta",
                    metric_key=attr,
                    value=wf_val,
                    run_id=bs_run_id,
                )
            )

        bs_json: dict[str, Any] = {
            "run_id": bs_run_id,
            "experiment": "e1",
            "benchmark": benchmark,
            "dataset": dataset_name,
            "constraint_set": constraint_set,
            "constraints": constraints_list,
            "method": "best_split",
            "variant": "exact",
            "fold": int(fold),
            "n_frac": 1.0,
            "n_train": int(n_train),
            "seed": 0,
            "eps": None,
            "delta": 0.0,
            "rho": None,
            "domain": dom_dict,
            "domain_adjustments": adj_dict,
            "scopes": [list(bs.L + bs.Z), list(bs.R + bs.Z)],
            "edges": [],
            "dag_parents": None,
            "side": dict(bs.side),
            "side_assignments": {constraint_set: dict(bs.side)},
            "n_rejected_per_round": [],
            "n_rejected_total": 0,
            "ledger": bs_ledger.to_dict(),
            "timings": {
                "best_split": float(t_bs),
                "waterfall": float(t_wf),
                "perm_null": float(t_null),
                "total": float(total_t),
            },
            "metrics_summary": {
                "repair_cost": float(bs.repair_cost),
                "bestsplit_cost": float(bs.bestsplit_cost),
                "price": float(bs.price),
                "bestsplit_null_mean": float(null_stats["bestsplit_null_mean"]),
                "bestsplit_null_p95": float(null_stats["bestsplit_null_p95"]),
                "repair_null_mean": float(null_stats["repair_null_mean"]),
                "bestsplit_debiased": float(null_stats["bestsplit_debiased"]),
                "repair_debiased": float(null_stats["repair_debiased"]),
                "price_debiased": float(null_stats["price_debiased"]),
                "per_attr_delta": {k: float(v) for k, v in bs.per_attr_delta.items()},
                "waterfall_delta": {k: float(v) for k, v in waterfall.items()},
                "waterfall_order": list(waterfall.keys()),
            },
            "config_hash": config_hash,
            "git_commit": git_commit,
        }
        bs_json.update(extra)
        write_structure_json(structures_dir / f"{bs_run_id}.json", bs_json)

    # 2 & 3. ChowLiu and ChowLiu-CI
    tree_specs = (
        ("chow_liu", ChowLiu(), []),
        ("chow_liu_ci", ChowLiuCI(), [primary]),
    )
    for method_name, solver, method_constraints in tree_specs:
        run_id = f"{run_id_prefix}_{method_name}"
        if is_run_cached(run_id, structures_dir, cached_run_ids, overwrite):
            continue

        res = solver.fit(
            train,
            domain,
            method_constraints,
            rho=0.0,
            seed=0,
        )
        assert res.model is not None
        variant = str(res.structure.get("solver_mode", "exact"))
        mi_sum = float(res.structure["mi_sum"])

        t_sc = time.perf_counter()
        sc_val = structural_cost(
            train,
            domain,
            res.structure["scopes"],
        )
        sc_time = time.perf_counter() - t_sc

        cmi_val = exact_model_cmi(res.model, primary)
        if method_name == "chow_liu_ci" and cmi_val > 1e-8:
            raise RuntimeError(
                f"ChowLiuCI violated constraint on {dataset_name} fold {fold}: "
                f"model_cmi={cmi_val:.3e} > 1e-8."
            )

        timings = dict(res.timings)
        timings["structural_cost"] = float(sc_time)
        total_runtime = float(timings.get("total", 0.0))

        rows.extend(
            [
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method=method_name,
                    variant=variant,
                    n_train=n_train,
                    fold=fold,
                    metric="mi_sum",
                    metric_key="all",
                    value=mi_sum,
                    run_id=run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method=method_name,
                    variant=variant,
                    n_train=n_train,
                    fold=fold,
                    metric="structural_cost",
                    metric_key="all",
                    value=sc_val,
                    run_id=run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method=method_name,
                    variant=variant,
                    n_train=n_train,
                    fold=fold,
                    metric="model_cmi",
                    metric_key=constraint_set,
                    value=cmi_val,
                    run_id=run_id,
                ),
                _make_e1_row(
                    benchmark=benchmark,
                    dataset=dataset_name,
                    constraint_set=constraint_set,
                    method=method_name,
                    variant=variant,
                    n_train=n_train,
                    fold=fold,
                    metric="runtime_s",
                    metric_key="total",
                    value=total_runtime,
                    run_id=run_id,
                ),
            ]
        )

        struct_json: dict[str, Any] = {
            "run_id": run_id,
            "experiment": "e1",
            "benchmark": benchmark,
            "dataset": dataset_name,
            "constraint_set": constraint_set,
            "constraints": constraints_list,
            "method": method_name,
            "variant": variant,
            "fold": int(fold),
            "n_frac": 1.0,
            "n_train": int(n_train),
            "seed": 0,
            "eps": None,
            "delta": 0.0,
            "rho": None,
            "domain": dom_dict,
            "domain_adjustments": adj_dict,
            "scopes": res.structure["scopes"],
            "edges": res.structure["edges"],
            "dag_parents": None,
            "side": res.structure.get("side", {}),
            "side_assignments": res.structure.get("side_assignments", {}),
            "n_rejected_per_round": [],
            "n_rejected_total": 0,
            "ledger": res.ledger.to_dict(),
            "timings": timings,
            "metrics_summary": {
                "mi_sum": mi_sum,
                "structural_cost": float(sc_val),
                "model_cmi": float(cmi_val),
            },
            "config_hash": config_hash,
            "git_commit": git_commit,
        }
        struct_json.update(extra)
        write_structure_json(structures_dir / f"{run_id}.json", struct_json)

    return rows


def run_e1_dataset_fold(
    fold_data: RealFoldData,
    *,
    config_hash: str,
    git_commit: str,
    structures_dir: Path,
    overwrite: bool = False,
    cached_run_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run non-private E1 references (best_split, chow_liu, chow_liu_ci) on one B1 fold."""
    return _run_e1_on_dataset(
        benchmark="B1",
        dataset_name=fold_data.dataset,
        fold=int(fold_data.fold),
        train=fold_data.train,
        domain=fold_data.domain,
        constraints=fold_data.spec.constraints,
        domain_adjustments=fold_data.domain_adjustments,
        run_id_prefix=f"e1_B1_{fold_data.dataset}_f{fold_data.fold}",
        extra_json=None,
        config_hash=config_hash,
        git_commit=git_commit,
        structures_dir=structures_dir,
        overwrite=overwrite,
        cached_run_ids=cached_run_ids or set(),
    )


def run_e1_b4_scenario(
    b4_data: SyntheticBenchmarkData,
    *,
    config_hash: str,
    git_commit: str,
    structures_dir: Path,
    overwrite: bool = False,
    cached_run_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run non-private E1 references on one B4 controlled synthetic scenario."""
    n_train = len(b4_data.train.df)
    return _run_e1_on_dataset(
        benchmark="B4",
        dataset_name=b4_data.dataset,
        fold=0,
        train=b4_data.train,
        domain=b4_data.domain,
        constraints=b4_data.spec.constraints,
        domain_adjustments={},
        run_id_prefix=f"e1_B4_{b4_data.dataset}_n{n_train}",
        extra_json={
            "b4_params": b4_data.b4_spec.to_dict(),
            "b4_truth": dict(b4_data.truth),
        },
        config_hash=config_hash,
        git_commit=git_commit,
        structures_dir=structures_dir,
        overwrite=overwrite,
        cached_run_ids=cached_run_ids or set(),
    )


def run_e1(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    benchmark: str = "B1",
    datasets: Sequence[str] | None = None,
    folds: Sequence[int] | None = None,
    b4_scenarios: Sequence[B4Spec] | None = None,
    b4_n: int | None = None,
    b4_seed: int = 0,
    overwrite: bool = False,
) -> Path:
    """Run E1 across configured B1 and/or B4 targets, writing e1.csv and structures/*.json."""
    bench_norm = str(benchmark).strip().upper()
    if bench_norm not in ("B1", "B4", "ALL"):
        raise ValueError(f"benchmark must be 'B1', 'B4', or 'all', got {benchmark!r}.")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e1.csv"

    existing_df = load_existing_csv(csv_path, E1_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )

    config_hash = make_config_hash(cfg, experiment="e1")
    git_commit = get_git_commit(repo_root)

    if bench_norm in ("B1", "ALL"):
        target_datasets = (
            [str(d).strip().lower() for d in datasets]
            if datasets is not None
            else [str(d).strip().lower() for d in exp_cfg.get("datasets", [])]
        )
        target_folds = (
            [int(f) for f in folds]
            if folds is not None
            else [int(f) for f in exp_cfg.get("folds", [1])]
        )
        if not target_datasets:
            raise ValueError("No datasets configured or provided for E1 B1.")
        if not target_folds:
            raise ValueError("No folds configured or provided for E1 B1.")

        for ds_name in target_datasets:
            for fold in target_folds:
                expected_ids = [f"e1_B1_{ds_name}_f{fold}_{m}" for m in _E1_METHODS]
                if all(
                    is_run_cached(
                        rid,
                        structures_dir,
                        cached_run_ids,
                        overwrite,
                        expected_config_hash=config_hash,
                    )
                    for rid in expected_ids
                ):
                    continue

                fold_data = load_real_fold(cfg, ds_name, fold, repo_root=repo_root)
                fold_rows = run_e1_dataset_fold(
                    fold_data,
                    config_hash=config_hash,
                    git_commit=git_commit,
                    structures_dir=structures_dir,
                    overwrite=overwrite,
                    cached_run_ids=cached_run_ids,
                )
                for r in fold_rows:
                    cached_run_ids.add(str(r["run_id"]))
                if fold_rows:
                    existing_df = merge_and_save_csv(
                        csv_path,
                        existing_df,
                        fold_rows,
                        columns=E1_CSV_COLUMNS,
                        sort_by=("benchmark", "dataset", "n_train", "fold", "method", "metric", "metric_key"),
                    )

    if bench_norm in ("B4", "ALL"):
        e2_cfg = cfg.get("e2") or {}
        if b4_scenarios is not None:
            specs = list(b4_scenarios)
        elif e2_cfg.get("scenarios"):
            specs = [parse_b4_spec(item) for item in e2_cfg["scenarios"]]
        else:
            specs = default_b4_scenarios("fast")

        if b4_n is not None:
            n_train_b4 = int(b4_n)
        elif e2_cfg.get("n_list"):
            n_train_b4 = int(max(e2_cfg["n_list"]))
        else:
            n_train_b4 = 10_000

        for spec in specs:
            b4_data = generate_b4_dataset(spec, n=n_train_b4, seed=int(b4_seed))
            expected_ids = [
                f"e1_B4_{b4_data.dataset}_n{n_train_b4}_{m}" for m in _E1_METHODS
            ]
            if all(
                is_run_cached(
                    rid,
                    structures_dir,
                    cached_run_ids,
                    overwrite,
                    expected_config_hash=config_hash,
                )
                for rid in expected_ids
            ):
                continue

            b4_rows = run_e1_b4_scenario(
                b4_data,
                config_hash=config_hash,
                git_commit=git_commit,
                structures_dir=structures_dir,
                overwrite=overwrite,
                cached_run_ids=cached_run_ids,
            )
            for r in b4_rows:
                cached_run_ids.add(str(r["run_id"]))
            if b4_rows:
                existing_df = merge_and_save_csv(
                    csv_path,
                    existing_df,
                    b4_rows,
                    columns=E1_CSV_COLUMNS,
                    sort_by=("benchmark", "dataset", "n_train", "fold", "method", "metric", "metric_key"),
                )

    if not csv_path.is_file():
        merge_and_save_csv(
            csv_path,
            existing_df,
            [],
            columns=E1_CSV_COLUMNS,
            sort_by=("benchmark", "dataset", "n_train", "fold", "method", "metric", "metric_key"),
        )

    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run E1 non-private price of structure & reference tree analysis."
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
        "--benchmark",
        type=str,
        default="B1",
        choices=["B1", "B4", "b1", "b4", "all"],
        help="Benchmark suite to run for E1 (default: B1).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Optional comma-separated dataset subset override.",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Optional comma-separated fold list override (e.g. '1,2').",
    )
    parser.add_argument(
        "--b4-n",
        type=int,
        default=None,
        help="Optional sample size N for B4 E1 runs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even when cached structure JSON and CSV rows exist.",
    )
    args = parser.parse_args(argv)

    datasets = parse_csv_list(args.datasets)
    folds_raw = parse_csv_list(args.folds)
    folds = [int(f) for f in folds_raw] if folds_raw is not None else None

    out_csv = run_e1(
        args.config,
        out_dir=args.out_dir,
        benchmark=args.benchmark,
        datasets=datasets,
        folds=folds,
        b4_n=args.b4_n,
        overwrite=args.overwrite,
    )
    print(f"E1 complete: {out_csv}")


if __name__ == "__main__":
    main()
