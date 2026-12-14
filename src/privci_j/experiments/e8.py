"""E8 experiment runner: selection quality ratios, proxy-side analysis, and PrivCI-AIM-planned."""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping, Sequence

from mbi import Domain
import numpy as np
import pandas as pd

from privci_j.benchmarks.real import RealFoldData, load_real_fold
from privci_j.benchmarks.synthetic import (
    B4Spec,
    SyntheticBenchmarkData,
    b4_scenario_name,
    default_b4_scenarios,
    generate_b4_dataset,
    parse_b4_spec,
)
from privci_j.constraints import load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    atomic_replace_with_retry,
    build_synthesizer,
    configure_single_thread_env,
    deterministic_seed_token,
    format_eps_token,
    get_git_commit,
    is_run_cached,
    load_existing_csv,
    make_config_hash,
    make_csv_row,
    make_process_pool,
    maybe_clear_jax_caches,
    measure_peak_mb_end,
    measure_peak_mb_start,
    merge_and_save_csv,
    parse_csv_list,
    resolve_aim_kwargs,
    resolve_config_path,
    resolve_out_dir,
    write_structure_json,
)
from privci_j.ledger import PrivacyLedger, eps_delta_to_rho
from privci_j.methods.aim import default_workload
from privci_j.metrics.constraint import evaluate_constraints
from privci_j.metrics.downstream import evaluate_downstream
from privci_j.metrics.fidelity import (
    build_opt_repair_reference,
    kl_exact,
    tvd_k,
    tvd_to_opt,
    workload_error,
)
from privci_j.metrics.structure import summarize_structure
from privci_j.models import ProbModel

E8_CSV_COLUMNS: tuple[str, ...] = CSV_COLUMNS

MI_RATIO_COLUMNS: tuple[str, ...] = (
    "benchmark",
    "dataset",
    "fold",
    "n_train",
    "eps",
    "seed",
    "method",
    "variant",
    "mi_sum",
    "chow_liu_ci_mi_sum",
    "chow_liu_mi_sum",
    "mi_ratio_vs_cl_ci",
    "mi_ratio_vs_cl",
    "run_id",
)

PROXY_SIDES_COLUMNS: tuple[str, ...] = (
    "experiment",
    "benchmark",
    "dataset",
    "fold",
    "eps",
    "seed",
    "method",
    "variant",
    "attr",
    "side",
    "run_id",
)


def _atomic_write_df(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            df.to_csv(f, index=False)
        atomic_replace_with_retry(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def collect_e8_mi_ratios(
    results_dir: str | Path,
    *,
    benchmarks: Sequence[str] = ("B1", "B4"),
    n_frac: float = 1.0,
) -> pd.DataFrame:
    """Join tree mi_sum from e2.csv / e3.csv against exact per-cell or E1 ChowLiu-CI / ChowLiu."""
    res_dir = Path(results_dir)
    join_keys = ["benchmark", "dataset", "fold", "n_train"]
    refs = pd.DataFrame(columns=join_keys + ["chow_liu_ci_mi_sum", "chow_liu_mi_sum"])

    e1_path = res_dir / "e1.csv"
    if e1_path.is_file():
        e1_df = pd.read_csv(e1_path, encoding="utf-8")
        if not e1_df.empty:
            e1_mi = e1_df[e1_df["metric"].astype(str) == "mi_sum"].copy()
            e1_mi["value"] = pd.to_numeric(e1_mi["value"], errors="coerce")
            e1_mi["fold"] = pd.to_numeric(e1_mi["fold"], errors="coerce").astype("Int64")
            if "n_train" in e1_mi.columns:
                e1_mi["n_train"] = pd.to_numeric(e1_mi["n_train"], errors="coerce").astype("Int64")
            else:
                e1_mi["n_train"] = pd.Series([0] * len(e1_mi), dtype="Int64")
            e1_mi = e1_mi[np.isfinite(e1_mi["value"]) & (e1_mi["value"] > 0.0)]
            if not e1_mi.empty:
                cl_ci = e1_mi[e1_mi["method"].astype(str) == "chow_liu_ci"][
                    join_keys + ["value"]
                ].rename(columns={"value": "chow_liu_ci_mi_sum"})
                cl_unc = e1_mi[e1_mi["method"].astype(str) == "chow_liu"][
                    join_keys + ["value"]
                ].rename(columns={"value": "chow_liu_mi_sum"})
                refs = cl_ci.merge(cl_unc, on=join_keys, how="inner")

    wanted_bms = {str(b).strip().upper() for b in benchmarks}
    src_frames: list[pd.DataFrame] = []
    ref_ci_frames: list[pd.DataFrame] = []
    ref_unc_frames: list[pd.DataFrame] = []
    for bm, csv_name in (("B1", "e3.csv"), ("B4", "e2.csv")):
        if bm not in wanted_bms:
            continue
        p = res_dir / csv_name
        if not p.is_file():
            continue
        df = pd.read_csv(p, encoding="utf-8")
        if df.empty:
            continue
        df["n_frac"] = pd.to_numeric(df["n_frac"], errors="coerce")
        df = df[np.isclose(df["n_frac"], float(n_frac), atol=1e-9)]
        if df.empty:
            continue
        mi_part = df[df["metric"].astype(str) == "mi_sum"].copy()
        if not mi_part.empty:
            src_frames.append(mi_part)
        r_ci = df[df["metric"].astype(str) == "ref_cl_ci_mi_sum"][["run_id", "value"]].rename(
            columns={"value": "cell_cl_ci_mi_sum"}
        )
        r_unc = df[df["metric"].astype(str) == "ref_cl_mi_sum"][["run_id", "value"]].rename(
            columns={"value": "cell_cl_mi_sum"}
        )
        if not r_ci.empty:
            ref_ci_frames.append(r_ci)
        if not r_unc.empty:
            ref_unc_frames.append(r_unc)

    if not src_frames:
        return pd.DataFrame(columns=list(MI_RATIO_COLUMNS))

    comb = pd.concat(src_frames, ignore_index=True)
    # Restrict MI ratio comparison to unrepaired tree/forest methods
    tree_methods = {"privci_mst", "prefair_g", "mst", "privcir"}
    comb = comb[comb["method"].astype(str).str.lower().isin(tree_methods)].copy()
    if comb.empty:
        return pd.DataFrame(columns=list(MI_RATIO_COLUMNS))
    comb["value"] = pd.to_numeric(comb["value"], errors="coerce")
    comb["eps"] = pd.to_numeric(comb["eps"], errors="coerce")
    comb["fold"] = pd.to_numeric(comb["fold"], errors="coerce").astype("Int64")
    comb["seed"] = pd.to_numeric(comb["seed"], errors="coerce").astype("Int64")
    if "n_train" in comb.columns:
        comb["n_train"] = pd.to_numeric(comb["n_train"], errors="coerce").astype("Int64")
    else:
        comb["n_train"] = pd.Series([0] * len(comb), dtype="Int64")
    comb = comb[np.isfinite(comb["value"]) & np.isfinite(comb["eps"])]

    if not refs.empty:
        merged = comb.merge(refs, on=join_keys, how="left")
    else:
        merged = comb.copy()
        merged["chow_liu_ci_mi_sum"] = np.nan
        merged["chow_liu_mi_sum"] = np.nan

    if ref_ci_frames:
        r_ci_df = pd.concat(ref_ci_frames, ignore_index=True).drop_duplicates(subset=["run_id"], keep="last")
        merged = merged.merge(r_ci_df, on="run_id", how="left")
        merged["cell_cl_ci_mi_sum"] = pd.to_numeric(merged["cell_cl_ci_mi_sum"], errors="coerce")
        valid_cell_ci = np.isfinite(merged["cell_cl_ci_mi_sum"]) & (merged["cell_cl_ci_mi_sum"] > 0.0)
        merged.loc[valid_cell_ci, "chow_liu_ci_mi_sum"] = merged.loc[valid_cell_ci, "cell_cl_ci_mi_sum"]

    if ref_unc_frames:
        r_unc_df = pd.concat(ref_unc_frames, ignore_index=True).drop_duplicates(subset=["run_id"], keep="last")
        merged = merged.merge(r_unc_df, on="run_id", how="left")
        merged["cell_cl_mi_sum"] = pd.to_numeric(merged["cell_cl_mi_sum"], errors="coerce")
        valid_cell_unc = np.isfinite(merged["cell_cl_mi_sum"]) & (merged["cell_cl_mi_sum"] > 0.0)
        merged.loc[valid_cell_unc, "chow_liu_mi_sum"] = merged.loc[valid_cell_unc, "cell_cl_mi_sum"]

    merged = merged[
        np.isfinite(pd.to_numeric(merged["chow_liu_ci_mi_sum"], errors="coerce"))
        & (pd.to_numeric(merged["chow_liu_ci_mi_sum"], errors="coerce") > 0.0)
        & np.isfinite(pd.to_numeric(merged["chow_liu_mi_sum"], errors="coerce"))
        & (pd.to_numeric(merged["chow_liu_mi_sum"], errors="coerce") > 0.0)
    ].copy()
    if merged.empty:
        return pd.DataFrame(columns=list(MI_RATIO_COLUMNS))

    merged = merged.rename(columns={"value": "mi_sum"})
    merged["mi_ratio_vs_cl_ci"] = merged["mi_sum"] / merged["chow_liu_ci_mi_sum"]
    merged["mi_ratio_vs_cl"] = merged["mi_sum"] / merged["chow_liu_mi_sum"]
    out = merged.loc[:, list(MI_RATIO_COLUMNS)].copy()
    out = out.sort_values(
        by=["benchmark", "dataset", "n_train", "fold", "eps", "method", "seed"],
        kind="mergesort",
    ).reset_index(drop=True)
    if out.isna().any().any():
        raise AssertionError("NaN detected in e8_mi_ratios output.")
    return out


def collect_e8_proxy_sides(
    structures_dir: str | Path,
    *,
    datasets: Sequence[str] | None = None,
    benchmarks: Sequence[str] | None = None,
    n_frac: float = 1.0,
) -> pd.DataFrame:
    """Extract per-proxy L/R/isolated side assignments from E1/E2/E3/E8 structure JSONs."""
    sdir = Path(structures_dir)
    if not sdir.is_dir():
        return pd.DataFrame(columns=list(PROXY_SIDES_COLUMNS))

    wanted_ds = {str(d).strip().lower() for d in datasets} if datasets is not None else None
    wanted_bms = {str(b).strip().upper() for b in benchmarks} if benchmarks is not None else None
    allowed_exps = {"e1", "e2", "e3", "e8"}
    allowed_methods = {
        "best_split",
        "chow_liu_ci",
        "privci_mst",
        "privci_aim",
        "privci_aim_planned",
        "prefair_g",
        "mst+decouple",
        "aim+decouple",
    }

    rows: list[dict[str, Any]] = []
    for p in sorted(sdir.glob("*.json")):
        with p.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        exp = str(payload.get("experiment", "")).strip().lower()
        bm = str(payload.get("benchmark", "")).strip().upper()
        ds = str(payload.get("dataset", "")).strip().lower()
        method = str(payload.get("method", "")).strip().lower()
        if exp not in allowed_exps or method not in allowed_methods:
            continue
        if wanted_ds is not None and ds not in wanted_ds:
            continue
        if wanted_bms is not None and bm not in wanted_bms:
            continue

        nf_raw = payload.get("n_frac", 1.0)
        nf_val = 1.0 if nf_raw is None else float(nf_raw)
        if not math.isclose(nf_val, float(n_frac), abs_tol=1e-9):
            continue

        cset = str(payload.get("constraint_set", "main"))
        side_map = payload.get("side")
        if not isinstance(side_map, Mapping) or not side_map:
            sa = payload.get("side_assignments")
            if isinstance(sa, Mapping):
                side_map = sa.get(cset) or (next(iter(sa.values())) if sa else {})
        if not isinstance(side_map, Mapping) or not side_map:
            continue

        eps_raw = payload.get("eps")
        eps_val = float("inf") if eps_raw is None else float(eps_raw)
        fold_val = int(payload.get("fold", 0) or 0)
        seed_val = int(payload.get("seed", 0) or 0)
        variant = str(payload.get("variant", "default"))
        run_id = str(payload.get("run_id") or p.stem)

        for attr, side in side_map.items():
            s_str = str(side).strip()
            if s_str.lower() == "isolated":
                s_norm = "isolated"
            elif s_str.upper() in ("L", "R"):
                s_norm = s_str.upper()
            else:
                continue
            rows.append(
                {
                    "experiment": exp,
                    "benchmark": bm,
                    "dataset": ds,
                    "fold": fold_val,
                    "eps": eps_val,
                    "seed": seed_val,
                    "method": method,
                    "variant": variant,
                    "attr": str(attr),
                    "side": s_norm,
                    "run_id": run_id,
                }
            )

    out = pd.DataFrame(rows, columns=list(PROXY_SIDES_COLUMNS))
    if not out.empty:
        out = out.sort_values(
            by=["benchmark", "dataset", "fold", "method", "eps", "seed", "attr"],
            kind="mergesort",
        ).reset_index(drop=True)
    if out.isna().any().any():
        raise AssertionError("NaN detected in e8_proxy_sides output.")
    return out


def _find_unconstrained_aim_structure(
    structures_dir: Path,
    *,
    benchmark: str,
    dataset: str,
    fold: int,
    eps_tok: str,
    seed: int,
    n_train: int | None = None,
) -> Mapping[str, Any] | None:
    candidates: list[Path] = []
    if benchmark == "B1":
        candidates.append(
            structures_dir
            / f"e3_B1_{dataset}_f{fold}_nf1_e{eps_tok}_s{seed}_aim_unconstrained.json"
        )
    else:
        if n_train is not None:
            candidates.append(
                structures_dir
                / f"e2_B4_{dataset}_n{int(n_train)}_e{eps_tok}_s{seed}_aim_unconstrained.json"
            )
        candidates.append(
            structures_dir / f"e2_B4_{dataset}_e{eps_tok}_s{seed}_aim_unconstrained.json"
        )
    for cand in candidates:
        if cand.is_file():
            with cand.open("r", encoding="utf-8") as f:
                return json.load(f)
    return None


def run_e8_planned_cell(
    *,
    benchmark: str,
    dataset_name: str,
    fold: int,
    train_ds: Any,
    test_df: pd.DataFrame | None,
    domain: Domain,
    spec: Any,
    eps: float,
    delta: float,
    seed: int,
    classifiers: Sequence[str],
    aim_kwargs: Mapping[str, Any] | None,
    config_hash: str,
    git_commit: str,
    structures_dir: Path,
    run_id: str,
    overwrite: bool = False,
    cached_run_ids: set[str] | None = None,
    max_exact_cells: int = 1_000_000,
    track_memory: bool = True,
    opt_ref: ProbModel | pd.DataFrame | None = None,
    true_model: ProbModel | None = None,
    true_opt_repair: ProbModel | None = None,
) -> tuple[list[dict[str, Any]], tuple[Path, dict[str, Any]] | None]:
    """Run PrivCI-AIM-planned on one B1 or B4 cell and emit tidy rows + structure JSON."""
    cached = cached_run_ids or set()
    if is_run_cached(
        run_id,
        structures_dir,
        cached,
        overwrite,
        expected_config_hash=config_hash,
    ):
        return [], None

    dom = domain
    constraints = spec.constraints
    primary = constraints[0]
    n_train = len(train_ds.df)
    rho = eps_delta_to_rho(float(eps), float(delta))
    eps_tok = format_eps_token(eps)
    ak = resolve_aim_kwargs(aim_kwargs, len(dom.attrs))
    aim_degree = int(ak.get("degree", 3))
    aim_max_cells = int(ak.get("max_cells", 10_000))
    workload = default_workload(dom, degree=aim_degree, max_cells=aim_max_cells)

    if opt_ref is None:
        if benchmark == "B4" and true_opt_repair is not None:
            opt_ref = true_opt_repair
        else:
            opt_seed = deterministic_seed_token("e8_opt", benchmark, dataset_name, fold, n_train)
            opt_ref = build_opt_repair_reference(
                train_ds.df,
                dom,
                primary,
                exact_model=true_model if benchmark == "B4" else None,
                seed=opt_seed,
                max_exact_cells=0 if benchmark == "B1" else max_exact_cells,
            )

    mem_state = measure_peak_mb_start(track_memory)
    synth = build_synthesizer("privci_aim_planned", aim_kwargs=ak)
    res = synth.fit(train_ds, dom, constraints, rho, int(seed))
    t_s0 = time.perf_counter()
    synth_df = res.sample(n_train)
    t_sample = time.perf_counter() - t_s0
    peak_mb = measure_peak_mb_end(mem_state)

    res.ledger.assert_within_budget()
    rho_spent = float(res.ledger.spent)
    if rho_spent > rho + 1e-12:
        raise RuntimeError(
            f"Budget exceeded for {run_id}: rho_spent={rho_spent:.12g} > rho={rho:.12g}."
        )

    ci_eval = evaluate_constraints(
        constraints,
        synth_df=synth_df,
        domain=dom,
        model=res.model,
        seed=seed,
    )
    for c in constraints:
        m_cmi = float(ci_eval["per_constraint"][c.name]["model_cmi"])
        if m_cmi > 1e-8:
            raise RuntimeError(
                f"PrivCI-AIM-planned violated CI '{c.name}' on {run_id}: model_cmi={m_cmi:.3e} > 1e-8."
            )

    max_k = min(3, len(dom.attrs))
    tvd_train_vals = {
        str(k): tvd_k(train_ds.df, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    tvd_opt_vals = {
        str(k): tvd_to_opt(opt_ref, synth_df, dom, k, seed=seed)
        for k in range(1, max_k + 1)
    }
    tvd_opt_vals["workload"] = workload_error(opt_ref, synth_df, dom, workload)
    w_err = workload_error(train_ds.df, synth_df, dom, workload)

    kl_true_val: float | None = None
    kl_train_val: float | None = None
    if dom.size() <= max_exact_cells:
        if benchmark == "B4" and true_model is not None:
            cand_true = kl_exact(true_model, res.model, dom, max_cells=max_exact_cells)
            if cand_true is not None and math.isfinite(cand_true):
                kl_true_val = float(cand_true)
        cand_train = kl_exact(train_ds.df, res.model, dom, max_cells=max_exact_cells)
        if cand_train is not None and math.isfinite(cand_train):
            kl_train_val = float(cand_train)

    downstream_res = (
        evaluate_downstream(
            synth_df,
            test_df,
            dom,
            spec,
            classifiers=classifiers,
            seed=seed,
        )
        if benchmark == "B1" and test_df is not None and classifiers and spec.ml
        else {}
    )

    unc_struct = _find_unconstrained_aim_structure(
        structures_dir,
        benchmark=benchmark,
        dataset=dataset_name,
        fold=fold,
        eps_tok=eps_tok,
        seed=seed,
        n_train=n_train,
    )
    struct_summary = summarize_structure(
        res.structure,
        unconstrained_structure=unc_struct,
    )

    timings = dict(res.timings)
    timings["sample"] = float(t_sample)
    timings["total"] = float(timings.get("total", 0.0)) + float(t_sample)

    rows: list[dict[str, Any]] = []

    def _add(metric: str, metric_key: str, val: float) -> None:
        rows.append(
            make_csv_row(
                experiment="e8",
                benchmark=benchmark,
                dataset=dataset_name,
                constraint_set=primary.name,
                method="privci_aim_planned",
                variant="planned",
                eps=float(eps),
                delta=float(delta),
                rho=float(rho),
                n_frac=1.0,
                n_train=n_train,
                seed=int(seed),
                fold=int(fold),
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

    for c in constraints:
        c_stats = ci_eval["per_constraint"][c.name]
        _add("model_cmi", c.name, float(c_stats["model_cmi"]))
        _add("table_cmi", c.name, float(c_stats["table_cmi"]))
        _add("cmi_floor", c.name, float(c_stats["cmi_floor"]))
        _add("ci_pvalue", c.name, float(c_stats["ci_pvalue"]))

    for clf_name, dres in downstream_res.items():
        _add("auc", clf_name, dres.auc)
        _add("acc", clf_name, dres.acc)
        _add("dp_gap", clf_name, dres.dp_gap)
        _add("eo_gap", clf_name, dres.eo_gap)

    _add("n_rejected_total", "all", float(struct_summary["n_rejected_total"]))
    if "jaccard_vs_unconstrained" in struct_summary:
        _add("jaccard_vs_unconstrained", "all", float(struct_summary["jaccard_vs_unconstrained"]))
    _add("rho_spent", "ledger", rho_spent)
    _add("rho_n2", "all", float(rho) * float(n_train) ** 2)
    for phase, t_val in timings.items():
        _add("runtime_s", str(phase), float(t_val))
    if track_memory:
        _add("peak_mem_mb", "total", float(peak_mb))

    primary_c = ci_eval["per_constraint"][primary.name]
    payload: dict[str, Any] = {
        "run_id": run_id,
        "experiment": "e8",
        "benchmark": benchmark,
        "dataset": dataset_name,
        "constraint_set": primary.name,
        "constraints": [c.to_dict() for c in constraints],
        "method": "privci_aim_planned",
        "variant": "planned",
        "fold": int(fold),
        "n_frac": 1.0,
        "n_train": int(n_train),
        "seed": int(seed),
        "eps": float(eps),
        "delta": float(delta),
        "rho": float(rho),
        "rho_n2": float(rho) * float(n_train) ** 2,
        "domain": {attr: int(dom[attr]) for attr in dom.attrs},
        "scopes": res.structure.get("scopes", []),
        "edges": res.structure.get("edges", []),
        "side": res.structure.get("side", {}),
        "side_assignments": res.structure.get("side_assignments", {}),
        "n_rejected_per_round": res.structure.get("n_rejected_per_round", []),
        "n_rejected_total": int(res.structure.get("n_rejected_total", 0)),
        "ledger": res.ledger.to_dict(),
        "timings": {str(k): float(v) for k, v in timings.items()},
        "peak_mem_mb": float(peak_mb),
        "metrics_summary": {
            "tvd_2": float(tvd_train_vals.get("2", tvd_train_vals["1"])),
            "tvd_to_opt_2": float(tvd_opt_vals.get("2", tvd_opt_vals["1"])),
            "tvd_to_opt_workload": float(tvd_opt_vals["workload"]),
            "kl_exact": kl_true_val if kl_true_val is not None else kl_train_val,
            "kl_exact_true": kl_true_val,
            "kl_exact_train": kl_train_val,
            "table_cmi": float(primary_c["table_cmi"]),
            "model_cmi": float(primary_c["model_cmi"]),
        },
        "config_hash": config_hash,
        "git_commit": git_commit,
    }
    return rows, (structures_dir / f"{run_id}.json", payload)


def _worker_init() -> None:
    configure_single_thread_env()


def _run_planned_worker(task: dict[str, Any]) -> tuple[list[dict[str, Any]], tuple[str, dict[str, Any]] | None]:
    cfg = task["cfg"]
    repo_root = Path(task["repo_root"])
    bm = str(task["benchmark"])
    seed = int(task["seed"])
    true_model: ProbModel | None = None
    true_opt_repair: ProbModel | None = None
    if bm == "B1":
        fd: RealFoldData = load_real_fold(
            cfg,
            str(task["dataset"]),
            int(task["fold"]),
            n_frac=1.0,
            seed=seed,
            repo_root=repo_root,
        )
        ds_name = fd.dataset
        fold_num = int(fd.fold)
        train_ds = fd.train
        test_df = fd.test.df
        domain = fd.domain
        spec = fd.spec
    else:
        b4_spec = parse_b4_spec(task["b4_spec"])
        b4_data: SyntheticBenchmarkData = generate_b4_dataset(
            b4_spec, n=int(task["b4_n"]), seed=seed
        )
        ds_name = b4_scenario_name(b4_spec)
        fold_num = 0
        train_ds = b4_data.train
        test_df = None
        domain = b4_data.domain
        spec = b4_data.spec
        true_model = b4_data.true_model
        true_opt_repair = b4_data.true_opt_repair

    rows, payload_pair = run_e8_planned_cell(
        benchmark=bm,
        dataset_name=ds_name,
        fold=fold_num,
        train_ds=train_ds,
        test_df=test_df,
        domain=domain,
        spec=spec,
        eps=float(task["eps"]),
        delta=float(task["delta"]),
        seed=seed,
        classifiers=task["classifiers"],
        aim_kwargs=task["aim_kwargs"],
        config_hash=str(task["config_hash"]),
        git_commit=str(task["git_commit"]),
        structures_dir=Path(task["structures_dir"]),
        run_id=str(task["run_id"]),
        overwrite=bool(task["overwrite"]),
        cached_run_ids=set(task["cached_run_ids"]),
        max_exact_cells=int(task["max_exact_cells"]),
        track_memory=bool(task["track_memory"]),
        true_model=true_model,
        true_opt_repair=true_opt_repair,
    )
    maybe_clear_jax_caches()
    if payload_pair is None:
        return rows, None
    return rows, (str(payload_pair[0]), payload_pair[1])


def run_e8(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    benchmark: str = "all",
    datasets: Sequence[str] | None = None,
    scenarios: Sequence[str] | None = None,
    folds: Sequence[int] | None = None,
    eps_list: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    workers: int = 1,
    overwrite: bool = False,
    track_memory: bool | None = None,
) -> Path:
    """Run E8 selection-quality joins and PrivCI-AIM-planned runs on B1/B4."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}.")

    bm_norm = str(benchmark).strip().upper()
    if bm_norm not in ("B1", "B4", "ALL"):
        raise ValueError(f"benchmark must be 'B1', 'B4', or 'all', got {benchmark!r}.")
    run_b1 = bm_norm in ("B1", "ALL")
    run_b4 = bm_norm in ("B4", "ALL")

    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    exp_cfg = cfg.get("experiment") or {}
    e8_cfg = cfg.get("e8") or {}

    target_datasets = (
        [str(d).strip().lower() for d in datasets]
        if datasets is not None
        else [str(d).strip().lower() for d in e8_cfg.get("datasets", exp_cfg.get("datasets", []))]
    )
    target_folds = (
        [int(f) for f in folds]
        if folds is not None
        else [int(f) for f in e8_cfg.get("folds", [1])]
    )
    target_eps = (
        [float(e) for e in eps_list]
        if eps_list is not None
        else [float(e) for e in e8_cfg.get("eps", exp_cfg.get("eps", [0.5, 5.0]))]
    )
    target_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in e8_cfg.get("seeds", exp_cfg.get("seeds", [0, 1, 2]))]
    )
    delta = float(e8_cfg.get("delta", exp_cfg.get("delta", 1e-9)))
    classifiers = [str(c) for c in e8_cfg.get("classifiers", ["lr", "xgb"])]
    aim_kwargs = dict(e8_cfg.get("aim") or {})
    max_exact_cells = int(e8_cfg.get("max_exact_cells", 1_000_000))
    use_track_memory = (
        bool(track_memory)
        if track_memory is not None
        else bool(e8_cfg.get("track_memory", True))
    )

    raw_b4 = e8_cfg.get("b4_scenarios")
    b4_specs: list[B4Spec] = (
        [parse_b4_spec(s) for s in raw_b4] if raw_b4 else default_b4_scenarios()
    )
    if scenarios is not None:
        wanted_sc = {str(s).strip().lower() for s in scenarios}
        b4_specs = [sp for sp in b4_specs if b4_scenario_name(sp).lower() in wanted_sc]
    b4_n = int(e8_cfg.get("b4_n", 1000))

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    structures_dir = resolved_out / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_out / "e8.csv"

    existing_df = load_existing_csv(csv_path, E8_CSV_COLUMNS)
    cached_run_ids = (
        set(existing_df["run_id"].astype(str)) if not existing_df.empty else set()
    )
    config_hash = make_config_hash(cfg, experiment="e8")
    git_commit = get_git_commit(repo_root)

    tasks: list[dict[str, Any]] = []
    if run_b1:
        for ds_name in target_datasets:
            for fold in target_folds:
                for eps_val in target_eps:
                    eps_tok = format_eps_token(eps_val)
                    for seed_val in target_seeds:
                        rid = f"e8_B1_{ds_name}_f{fold}_e{eps_tok}_s{seed_val}_privci_aim_planned_planned"
                        if not is_run_cached(
                            rid,
                            structures_dir,
                            cached_run_ids,
                            overwrite,
                            expected_config_hash=config_hash,
                        ):
                            tasks.append(
                                {
                                    "benchmark": "B1",
                                    "dataset": ds_name,
                                    "fold": int(fold),
                                    "eps": float(eps_val),
                                    "seed": int(seed_val),
                                    "run_id": rid,
                                }
                            )
    if run_b4:
        for sp in b4_specs:
            sc_name = b4_scenario_name(sp)
            for eps_val in target_eps:
                eps_tok = format_eps_token(eps_val)
                for seed_val in target_seeds:
                    rid = f"e8_B4_{sc_name}_n{b4_n}_e{eps_tok}_s{seed_val}_privci_aim_planned_planned"
                    if not is_run_cached(
                        rid,
                        structures_dir,
                        cached_run_ids,
                        overwrite,
                        expected_config_hash=config_hash,
                    ):
                        tasks.append(
                            {
                                "benchmark": "B4",
                                "b4_spec": {
                                    "a": sp.a,
                                    "b": sp.b,
                                    "c": sp.c,
                                    "m": sp.m,
                                    "k": sp.k,
                                    "d": sp.d,
                                },
                                "b4_n": b4_n,
                                "eps": float(eps_val),
                                "seed": int(seed_val),
                                "run_id": rid,
                            }
                        )

    if tasks:
        configure_single_thread_env()
        if workers == 1:
            opt_cache: dict[tuple[str, str, int, int], Any] = {}
            for t in tasks:
                bm = str(t["benchmark"])
                seed_val = int(t["seed"])
                true_model_arg: ProbModel | None = None
                true_opt_arg: ProbModel | None = None
                if bm == "B1":
                    fd = load_real_fold(
                        cfg,
                        str(t["dataset"]),
                        int(t["fold"]),
                        n_frac=1.0,
                        seed=seed_val,
                        repo_root=repo_root,
                    )
                    ds_name = fd.dataset
                    fold_num = int(fd.fold)
                    train_ds = fd.train
                    test_df = fd.test.df
                    domain = fd.domain
                    spec = fd.spec
                    ckey = ("B1", ds_name, fold_num, len(train_ds.df))
                else:
                    b4_sp = parse_b4_spec(t["b4_spec"])
                    b4_data = generate_b4_dataset(
                        b4_sp,
                        n=int(t["b4_n"]),
                        seed=seed_val,
                        max_exact_cells=max_exact_cells,
                    )
                    ds_name = b4_scenario_name(b4_sp)
                    fold_num = 0
                    train_ds = b4_data.train
                    test_df = None
                    domain = b4_data.domain
                    spec = b4_data.spec
                    true_model_arg = b4_data.true_model
                    true_opt_arg = b4_data.true_opt_repair
                    ckey = ("B4", ds_name, 0, len(train_ds.df))

                if ckey not in opt_cache:
                    if bm == "B4" and true_opt_arg is not None:
                        opt_cache[ckey] = true_opt_arg
                    else:
                        opt_seed = deterministic_seed_token("e8_opt", *ckey)
                        opt_cache[ckey] = build_opt_repair_reference(
                            train_ds.df,
                            domain,
                            spec.constraints[0],
                            exact_model=true_model_arg if bm == "B4" else None,
                            seed=opt_seed,
                            max_exact_cells=0 if bm == "B1" else max_exact_cells,
                        )
                rows, payload_pair = run_e8_planned_cell(
                    benchmark=bm,
                    dataset_name=ds_name,
                    fold=fold_num,
                    train_ds=train_ds,
                    test_df=test_df,
                    domain=domain,
                    spec=spec,
                    eps=float(t["eps"]),
                    delta=delta,
                    seed=seed_val,
                    classifiers=classifiers,
                    aim_kwargs=aim_kwargs,
                    config_hash=config_hash,
                    git_commit=git_commit,
                    structures_dir=structures_dir,
                    run_id=str(t["run_id"]),
                    overwrite=overwrite,
                    cached_run_ids=cached_run_ids,
                    max_exact_cells=max_exact_cells,
                    track_memory=use_track_memory,
                    opt_ref=opt_cache[ckey],
                    true_model=true_model_arg,
                    true_opt_repair=true_opt_arg,
                )
                if payload_pair is not None:
                    write_structure_json(payload_pair[0], payload_pair[1])
                    cached_run_ids.add(str(payload_pair[1]["run_id"]))
                if rows:
                    existing_df = merge_and_save_csv(
                        csv_path, existing_df, rows, columns=E8_CSV_COLUMNS
                    )
                maybe_clear_jax_caches()
        else:
            payload_tasks = [
                {
                    **t,
                    "cfg": cfg,
                    "repo_root": str(repo_root),
                    "delta": delta,
                    "classifiers": classifiers,
                    "aim_kwargs": aim_kwargs,
                    "config_hash": config_hash,
                    "git_commit": git_commit,
                    "structures_dir": str(structures_dir),
                    "overwrite": overwrite,
                    "cached_run_ids": sorted(cached_run_ids),
                    "max_exact_cells": max_exact_cells,
                    "track_memory": use_track_memory,
                }
                for t in tasks
            ]
            with make_process_pool(int(workers), initializer=_worker_init) as pool:
                futures = [pool.submit(_run_planned_worker, pt) for pt in payload_tasks]
                for fut in as_completed(futures):
                    rows, payload_pair = fut.result()
                    if payload_pair is not None:
                        write_structure_json(Path(payload_pair[0]), payload_pair[1])
                        cached_run_ids.add(str(payload_pair[1]["run_id"]))
                    if rows:
                        existing_df = merge_and_save_csv(
                            csv_path, existing_df, rows, columns=E8_CSV_COLUMNS
                        )

    if not csv_path.is_file():
        merge_and_save_csv(csv_path, existing_df, [], columns=E8_CSV_COLUMNS)

    # Zero-recompute E8 summary joins over E1/E2/E3/E8
    mi_df = collect_e8_mi_ratios(resolved_out)
    _atomic_write_df(resolved_out / "e8_mi_ratios.csv", mi_df)

    sides_df = collect_e8_proxy_sides(structures_dir)
    _atomic_write_df(resolved_out / "e8_proxy_sides.csv", sides_df)

    return csv_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run E8 selection-quality analysis and PrivCI-AIM-planned."
    )
    parser.add_argument("--config", type=str, default="config/journal/fast.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument(
        "--benchmark",
        type=str,
        default="all",
        choices=["B1", "B4", "b1", "b4", "all"],
    )
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--scenarios", type=str, default=None)
    parser.add_argument("--folds", type=str, default=None)
    parser.add_argument("--eps", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-track-memory", action="store_true")
    args = parser.parse_args(argv)

    datasets = parse_csv_list(args.datasets)
    scenarios = parse_csv_list(args.scenarios)
    folds_raw = parse_csv_list(args.folds)
    folds = [int(f) for f in folds_raw] if folds_raw is not None else None
    eps_raw = parse_csv_list(args.eps)
    eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
    seeds_raw = parse_csv_list(args.seeds)
    seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

    out_csv = run_e8(
        args.config,
        out_dir=args.out_dir,
        benchmark=args.benchmark,
        datasets=datasets,
        scenarios=scenarios,
        folds=folds,
        eps_list=eps_list,
        seeds=seeds,
        workers=int(args.workers),
        overwrite=args.overwrite,
        track_memory=(False if args.no_track_memory else None),
    )
    print(f"E8 complete: {out_csv}")


if __name__ == "__main__":
    main()
