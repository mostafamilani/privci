"""E6 experiment runner: post-hoc B1 comparison, paired Wilcoxon tests, Holm-Bonferroni, and LaTeX export."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from privci_j.constraints import load_journal_config
from privci_j.experiments.common import (
    CSV_COLUMNS,
    atomic_replace_with_retry,
    base_family,
    is_hard_structural,
    parse_csv_list,
    resolve_config_path,
    resolve_out_dir,
)

DEFAULT_E6_METRICS: tuple[dict[str, Any], ...] = (
    {"metric": "table_cmi", "metric_key": "main", "label": "Table CMI", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "model_cmi", "metric_key": "main", "label": "Model CMI", "direction": "lower", "tie_tol": 1e-9},
    {"metric": "tvd_k", "metric_key": "2", "label": "2-way TVD", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "tvd_to_opt", "metric_key": "2", "label": "TVD to OptRepair", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "workload_err", "metric_key": "all", "label": "Workload Err", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "kl_exact", "metric_key": "train", "label": "Exact KL", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "auc", "metric_key": "lr", "label": "AUC (LR)", "direction": "higher", "tie_tol": 1e-12},
    {"metric": "auc", "metric_key": "xgb", "label": "AUC (XGB)", "direction": "higher", "tie_tol": 1e-12},
    {"metric": "acc", "metric_key": "lr", "label": "Acc (LR)", "direction": "higher", "tie_tol": 1e-12},
    {"metric": "dp_gap", "metric_key": "lr", "label": "DP Gap (LR)", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "eo_gap", "metric_key": "lr", "label": "EO Gap (LR)", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "dp_gap", "metric_key": "xgb", "label": "DP Gap (XGB)", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "eo_gap", "metric_key": "xgb", "label": "EO Gap (XGB)", "direction": "lower", "tie_tol": 1e-12},
    {"metric": "runtime_s", "metric_key": "total", "label": "Runtime (s)", "direction": "lower", "tie_tol": 1e-12},
)

DEFAULT_E6_GRANULARITIES: tuple[str, ...] = (
    "unit",
    "per_dataset_unit",
    "fold_agg",
    "cell_agg",
)

_METHOD_DISPLAY: dict[str, str] = {
    "privci_mst": "PrivCI-MST",
    "mst+repair": "MST+Repair",
    "mst+decouple": "MST+Decouple",
    "mst": "MST",
    "privci_aim": "PrivCI-AIM",
    "aim+repair": "AIM+Repair",
    "aim+decouple": "AIM+Decouple",
    "aim": "AIM",
    "privci_privbayes": "PrivCI-PrivBayes",
    "privbayes+repair": "PrivBayes+Repair",
    "privbayes+decouple": "PrivBayes+Decouple",
    "privbayes": "PrivBayes",
    "privci_privmrf": "PrivCI-PrivMRF",
    "privmrf+repair": "PrivMRF+Repair",
    "privmrf+decouple": "PrivMRF+Decouple",
    "privmrf": "PrivMRF",
    "prefair_g": "PreFair-G",
    "privcir": "PrivCIR",
}


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        atomic_replace_with_retry(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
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


def _latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def default_e6_comparisons(available_methods: Sequence[str]) -> list[tuple[str, str]]:
    """Build canonical pairwise comparisons dynamically from methods present in e3.csv."""
    avail_set = {str(m).strip().lower() for m in available_methods}
    structural_order = ("privci_mst", "privci_aim", "privci_privbayes", "privci_privmrf")
    prior_order = ("prefair_g", "privcir")

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(a: str, b: str) -> None:
        if a in avail_set and b in avail_set and a != b and (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b))

    for struct_m in structural_order:
        if struct_m not in avail_set:
            continue
        fam = base_family(struct_m)
        if struct_m == "privci_privmrf":
            fam = "privmrf"
        for prior_m in prior_order:
            _add(struct_m, prior_m)
        _add(struct_m, f"{fam}+repair")
        _add(struct_m, f"{fam}+decouple")
        _add(struct_m, fam)

    # Cross-family comparisons among structural integrations present
    cross_pairs = (
        ("privci_aim", "privci_mst"),
        ("privci_privbayes", "privci_aim"),
        ("privci_privbayes", "privci_mst"),
        ("privci_privmrf", "privci_aim"),
        ("privci_privmrf", "privci_mst"),
        ("privci_privmrf", "privci_privbayes"),
    )
    for a, b in cross_pairs:
        _add(a, b)

    return pairs


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Apply step-down Holm-Bonferroni correction, preserving original order."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1D, got shape {p.shape}.")
    m = int(p.size)
    if m == 0:
        return np.empty(0, dtype=np.float64)

    out = np.full(m, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(p)
    finite_idx = np.where(finite_mask)[0]
    k_fin = int(finite_idx.size)
    if k_fin == 0:
        return out

    p_fin = np.clip(p[finite_idx], 0.0, 1.0)
    order = np.argsort(p_fin, kind="mergesort")
    adj_sorted = np.empty(k_fin, dtype=np.float64)
    prev = 0.0
    for rank_idx, pos in enumerate(order):
        scaled = float(k_fin - rank_idx) * float(p_fin[pos])
        val = min(1.0, max(prev, scaled))
        adj_sorted[rank_idx] = val
        prev = val

    out[finite_idx[order]] = adj_sorted
    return out


def paired_wilcoxon_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    direction: str,
    tie_tol: float = 1e-12,
) -> dict[str, float] | None:
    """Compute paired Wilcoxon signed-rank test (one-sided & two-sided), W/T/L, and rank-biserial r."""
    if direction not in ("lower", "higher"):
        raise ValueError(f"direction must be 'lower' or 'higher', got {direction!r}.")
    if tie_tol < 0.0 or not math.isfinite(tie_tol):
        raise ValueError(f"tie_tol must be finite and >= 0, got {tie_tol!r}.")

    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"vals_a and vals_b must have identical 1D shapes, got {a.shape} vs {b.shape}.")

    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n_pairs = int(a.size)
    if n_pairs < 2:
        return None

    deltas_raw = a - b
    delta_mean = float(np.mean(deltas_raw))
    delta_median = float(np.median(deltas_raw))

    # Zero out near-ties within tie_tol and apply Pratt zero handling on full vector
    deltas = np.where(np.abs(deltas_raw) <= tie_tol, 0.0, deltas_raw)
    if direction == "lower":
        wins = int(np.sum(deltas < 0.0))
        losses = int(np.sum(deltas > 0.0))
        alt_better = "less"
        alt_worse = "greater"
    else:
        wins = int(np.sum(deltas > 0.0))
        losses = int(np.sum(deltas < 0.0))
        alt_better = "greater"
        alt_worse = "less"
    ties = int(n_pairs - wins - losses)

    n_nonzero = int(np.sum(deltas != 0.0))
    if n_nonzero == 0:
        return {
            "n_pairs": float(n_pairs),
            "n_nonzero": 0.0,
            "delta_mean": delta_mean,
            "delta_median": delta_median,
            "stat": 0.0,
            "p_better": 1.0,
            "p_worse": 1.0,
            "p_twosided": 1.0,
            "r_rb": 0.0,
            "wins": float(wins),
            "ties": float(ties),
            "losses": float(losses),
        }

    res_better = stats.wilcoxon(deltas, alternative=alt_better, zero_method="pratt")
    res_worse = stats.wilcoxon(deltas, alternative=alt_worse, zero_method="pratt")
    res_two = stats.wilcoxon(deltas, alternative="two-sided", zero_method="pratt")

    ranks_all = stats.rankdata(np.abs(deltas), method="average")
    nz_mask = deltas != 0.0
    favors_a = (deltas < 0.0) if direction == "lower" else (deltas > 0.0)
    w_pos = float(np.sum(ranks_all[nz_mask & favors_a]))
    w_neg = float(np.sum(ranks_all[nz_mask & (~favors_a)]))
    w_tot = w_pos + w_neg
    r_rb = (w_pos - w_neg) / w_tot if w_tot > 0.0 else 0.0

    return {
        "n_pairs": float(n_pairs),
        "n_nonzero": float(n_nonzero),
        "delta_mean": delta_mean,
        "delta_median": delta_median,
        "stat": float(res_better.statistic),
        "p_better": float(res_better.pvalue),
        "p_worse": float(res_worse.pvalue),
        "p_twosided": float(res_two.pvalue),
        "r_rb": float(r_rb),
        "wins": float(wins),
        "ties": float(ties),
        "losses": float(losses),
    }


def _filter_e3_frame(
    df: pd.DataFrame,
    *,
    n_frac: float = 1.0,
    datasets: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
) -> pd.DataFrame:
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input E3 DataFrame is missing required columns {missing}.")

    work = df.copy()
    work["dataset"] = work["dataset"].astype(str).str.strip().str.lower()
    work["method"] = work["method"].astype(str).str.strip().str.lower()
    work["metric"] = work["metric"].astype(str).str.strip()
    work["metric_key"] = work["metric_key"].astype(str).str.strip()
    work["eps"] = pd.to_numeric(work["eps"], errors="coerce")
    work["n_frac"] = pd.to_numeric(work["n_frac"], errors="coerce")
    work["fold"] = pd.to_numeric(work["fold"], errors="coerce").astype("Int64")
    work["seed"] = pd.to_numeric(work["seed"], errors="coerce").astype("Int64")
    work["value"] = pd.to_numeric(work["value"], errors="coerce")

    work = work[np.isfinite(work["value"]) & np.isfinite(work["eps"]) & np.isfinite(work["n_frac"])]
    work = work[np.isclose(work["n_frac"], float(n_frac), atol=1e-9)]

    if datasets is not None:
        wanted_ds = {str(d).strip().lower() for d in datasets}
        work = work[work["dataset"].isin(wanted_ds)]
    if eps_list is not None:
        wanted_eps = [float(e) for e in eps_list]
        mask = np.zeros(len(work), dtype=bool)
        eps_arr = work["eps"].to_numpy(dtype=np.float64)
        for ev in wanted_eps:
            mask |= np.isclose(eps_arr, ev, atol=1e-9)
        work = work[mask]

    return work.reset_index(drop=True)


def _metric_slice(work: pd.DataFrame, m_spec: Mapping[str, Any]) -> pd.DataFrame:
    m_name = str(m_spec["metric"])
    m_key = str(m_spec["metric_key"])
    sub = work[work["metric"] == m_name]
    if sub.empty:
        return sub
    exact = sub[sub["metric_key"] == m_key]
    if not exact.empty:
        return exact
    if m_name in ("table_cmi", "model_cmi") and m_key == "main":
        return sub[sub["metric_key"] == sub["constraint_set"].astype(str)]
    return exact


def aggregate_e6_summary(
    df: pd.DataFrame,
    *,
    n_frac: float = 1.0,
    metrics: Sequence[Mapping[str, Any]] = DEFAULT_E6_METRICS,
    datasets: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Aggregate E3 runs per (dataset, eps, method, metric, metric_key) with mean ± 95% Student-t CI."""
    work = _filter_e3_frame(df, n_frac=n_frac, datasets=datasets, eps_list=eps_list)
    columns = [
        "dataset",
        "eps",
        "method",
        "variant",
        "metric",
        "metric_key",
        "metric_label",
        "direction",
        "n",
        "mean",
        "std",
        "ci95",
        "median",
        "iqr",
        "mean_ci95_str",
        "n_folds",
        "fold_mean",
        "fold_std",
        "fold_ci95",
        "fold_mean_ci95_str",
    ]
    if work.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for m_spec in metrics:
        sub = _metric_slice(work, m_spec)
        if sub.empty:
            continue
        grouped = sub.groupby(["dataset", "eps", "method", "variant"], sort=True)
        for (ds, eps_val, method, variant), grp in grouped:
            vals = grp["value"].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            n = int(vals.size)
            if n == 0:
                continue
            mean_val = float(np.mean(vals))
            if n >= 2:
                std_val = float(np.std(vals, ddof=1))
                t_crit = float(stats.t.ppf(0.975, df=n - 1))
                ci95 = t_crit * std_val / math.sqrt(float(n))
            else:
                std_val = 0.0
                ci95 = 0.0
            med_val = float(np.median(vals))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            iqr_val = float(q75 - q25)

            fold_vals = (
                grp.groupby("fold", dropna=True)["value"]
                .mean()
                .to_numpy(dtype=np.float64)
            )
            fold_vals = fold_vals[np.isfinite(fold_vals)]
            n_folds = int(fold_vals.size)
            if n_folds >= 2:
                fold_mean = float(np.mean(fold_vals))
                fold_std = float(np.std(fold_vals, ddof=1))
                fold_t = float(stats.t.ppf(0.975, df=n_folds - 1))
                fold_ci95 = fold_t * fold_std / math.sqrt(float(n_folds))
            elif n_folds == 1:
                fold_mean = float(fold_vals[0])
                fold_std = 0.0
                fold_ci95 = 0.0
            else:
                fold_mean = mean_val
                fold_std = 0.0
                fold_ci95 = 0.0

            rows.append(
                {
                    "dataset": str(ds),
                    "eps": float(eps_val),
                    "method": str(method),
                    "variant": str(variant),
                    "metric": str(m_spec["metric"]),
                    "metric_key": str(m_spec["metric_key"]),
                    "metric_label": str(m_spec.get("label", m_spec["metric"])),
                    "direction": str(m_spec["direction"]),
                    "n": n,
                    "mean": mean_val,
                    "std": std_val,
                    "ci95": ci95,
                    "median": med_val,
                    "iqr": iqr_val,
                    "mean_ci95_str": f"{mean_val:.4f} ± {ci95:.4f}",
                    "n_folds": n_folds,
                    "fold_mean": fold_mean,
                    "fold_std": fold_std,
                    "fold_ci95": fold_ci95,
                    "fold_mean_ci95_str": f"{fold_mean:.4f} ± {fold_ci95:.4f}",
                }
            )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out = out.sort_values(
            by=["dataset", "eps", "metric", "metric_key", "method"],
            kind="mergesort",
        ).reset_index(drop=True)
    if out.isna().any().any():
        raise AssertionError("NaN detected in e6_summary output.")
    return out


def compute_e6_wilcoxon(
    df: pd.DataFrame,
    *,
    comparisons: Sequence[tuple[str, str]] | None = None,
    metrics: Sequence[Mapping[str, Any]] = DEFAULT_E6_METRICS,
    n_frac: float = 1.0,
    alpha: float = 0.05,
    granularities: Sequence[str] = DEFAULT_E6_GRANULARITIES,
    datasets: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank tests with Holm-Bonferroni correction across granularities."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    valid_grans = set(DEFAULT_E6_GRANULARITIES)
    for g in granularities:
        if g not in valid_grans:
            raise ValueError(f"Unknown granularity {g!r}; expected one of {DEFAULT_E6_GRANULARITIES}.")

    work = _filter_e3_frame(df, n_frac=n_frac, datasets=datasets, eps_list=eps_list)
    columns = [
        "granularity",
        "dataset_scope",
        "method_a",
        "method_b",
        "comparison",
        "metric",
        "metric_key",
        "metric_label",
        "direction",
        "n_pairs",
        "n_nonzero",
        "delta_mean",
        "delta_median",
        "stat",
        "p_better",
        "p_worse",
        "p_twosided",
        "p_better_holm",
        "p_worse_holm",
        "p_twosided_holm",
        "r_rb",
        "wins",
        "ties",
        "losses",
        "significant_better_holm",
        "significant_worse_holm",
        "decision",
    ]
    if work.empty:
        return pd.DataFrame(columns=columns)

    avail_methods = sorted(work["method"].unique().tolist())
    comp_list = (
        [(str(a).strip().lower(), str(b).strip().lower()) for a, b in comparisons]
        if comparisons is not None
        else default_e6_comparisons(avail_methods)
    )
    if not comp_list:
        return pd.DataFrame(columns=columns)

    raw_rows: list[dict[str, Any]] = []
    for m_spec in metrics:
        sub = _metric_slice(work, m_spec)
        if sub.empty:
            continue
        direction = str(m_spec["direction"])
        tie_tol = float(m_spec.get("tie_tol", 1e-12))
        m_name = str(m_spec["metric"])
        m_key = str(m_spec["metric_key"])
        m_label = str(m_spec.get("label", m_name))

        # Precompute aggregated tables for fold_agg and cell_agg
        fold_agg_df = (
            sub.groupby(["dataset", "eps", "fold", "method"], as_index=False)["value"]
            .mean()
        )
        cell_agg_df = (
            sub.groupby(["dataset", "eps", "method"], as_index=False)["value"]
            .mean()
        )

        gran_specs: list[tuple[str, str, pd.DataFrame, list[str]]] = []
        if "unit" in granularities:
            gran_specs.append(("unit", "all", sub, ["dataset", "eps", "fold", "seed"]))
        if "per_dataset_unit" in granularities:
            for ds in sorted(sub["dataset"].unique().tolist()):
                gran_specs.append(
                    ("per_dataset_unit", str(ds), sub[sub["dataset"] == ds], ["eps", "fold", "seed"])
                )
        if "fold_agg" in granularities:
            gran_specs.append(("fold_agg", "all", fold_agg_df, ["dataset", "eps", "fold"]))
        if "cell_agg" in granularities:
            gran_specs.append(("cell_agg", "all", cell_agg_df, ["dataset", "eps"]))

        for gran, ds_scope, frame, join_cols in gran_specs:
            for method_a, method_b in comp_list:
                fa = frame[frame["method"] == method_a][join_cols + ["value"]]
                fb = frame[frame["method"] == method_b][join_cols + ["value"]]
                if fa.empty or fb.empty:
                    continue
                merged = fa.merge(fb, on=join_cols, suffixes=("_a", "_b"), how="inner")
                if len(merged) < 2:
                    continue
                res = paired_wilcoxon_test(
                    merged["value_a"].to_numpy(dtype=np.float64),
                    merged["value_b"].to_numpy(dtype=np.float64),
                    direction=direction,
                    tie_tol=tie_tol,
                )
                if res is None:
                    continue

                raw_rows.append(
                    {
                        "granularity": gran,
                        "dataset_scope": ds_scope,
                        "method_a": method_a,
                        "method_b": method_b,
                        "comparison": f"{method_a} vs {method_b}",
                        "metric": m_name,
                        "metric_key": m_key,
                        "metric_label": m_label,
                        "direction": direction,
                        "n_pairs": int(res["n_pairs"]),
                        "n_nonzero": int(res["n_nonzero"]),
                        "delta_mean": float(res["delta_mean"]),
                        "delta_median": float(res["delta_median"]),
                        "stat": float(res["stat"]),
                        "p_better": float(res["p_better"]),
                        "p_worse": float(res["p_worse"]),
                        "p_twosided": float(res["p_twosided"]),
                        "p_better_holm": 1.0,
                        "p_worse_holm": 1.0,
                        "p_twosided_holm": 1.0,
                        "r_rb": float(res["r_rb"]),
                        "wins": int(res["wins"]),
                        "ties": int(res["ties"]),
                        "losses": int(res["losses"]),
                        "significant_better_holm": False,
                        "significant_worse_holm": False,
                        "decision": "NS",
                    }
                )

    out = pd.DataFrame(raw_rows, columns=columns)
    if out.empty:
        return out

    # Apply Holm-Bonferroni correction per (granularity, dataset_scope, metric, metric_key) family
    for _, idx in out.groupby(["granularity", "dataset_scope", "metric", "metric_key"]).groups.items():
        pos = list(idx)
        pb_adj = holm_bonferroni(out.loc[pos, "p_better"].to_numpy(dtype=np.float64))
        pw_adj = holm_bonferroni(out.loc[pos, "p_worse"].to_numpy(dtype=np.float64))
        pt_adj = holm_bonferroni(out.loc[pos, "p_twosided"].to_numpy(dtype=np.float64))
        out.loc[pos, "p_better_holm"] = pb_adj
        out.loc[pos, "p_worse_holm"] = pw_adj
        out.loc[pos, "p_twosided_holm"] = pt_adj
        sig_better = pb_adj < float(alpha)
        sig_worse = (~sig_better) & (pw_adj < float(alpha))
        out.loc[pos, "significant_better_holm"] = sig_better
        out.loc[pos, "significant_worse_holm"] = sig_worse
        decisions = [
            "Better" if sb else ("Worse" if sw else "NS")
            for sb, sw in zip(sig_better, sig_worse)
        ]
        out.loc[pos, "decision"] = decisions

    out = out.sort_values(
        by=["granularity", "dataset_scope", "metric", "metric_key", "method_a", "method_b"],
        kind="mergesort",
    ).reset_index(drop=True)
    if out.isna().any().any():
        raise AssertionError("NaN detected in e6_wilcoxon output.")
    return out


def compute_e6_per_eps_wilcoxon(
    df: pd.DataFrame,
    *,
    comparisons: Sequence[tuple[str, str]] | None = None,
    metrics: Sequence[Mapping[str, Any]] = DEFAULT_E6_METRICS,
    n_frac: float = 1.0,
    alpha: float = 0.05,
    granularities: Sequence[str] = ("unit", "fold_agg"),
    datasets: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank tests separately per epsilon with Holm-Bonferroni."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    valid_grans = {"unit", "fold_agg"}
    for g in granularities:
        if g not in valid_grans:
            raise ValueError(f"Unknown per-eps granularity {g!r}; expected one of {sorted(valid_grans)}.")

    work = _filter_e3_frame(df, n_frac=n_frac, datasets=datasets, eps_list=eps_list)
    columns = [
        "granularity",
        "eps",
        "method_a",
        "method_b",
        "comparison",
        "metric",
        "metric_key",
        "metric_label",
        "direction",
        "n_pairs",
        "n_nonzero",
        "delta_mean",
        "delta_median",
        "stat",
        "p_better",
        "p_worse",
        "p_twosided",
        "p_better_holm",
        "p_worse_holm",
        "p_twosided_holm",
        "r_rb",
        "wins",
        "ties",
        "losses",
        "significant_better_holm",
        "significant_worse_holm",
        "decision",
    ]
    if work.empty:
        return pd.DataFrame(columns=columns)

    avail_methods = sorted(work["method"].unique().tolist())
    comp_list = (
        [(str(a).strip().lower(), str(b).strip().lower()) for a, b in comparisons]
        if comparisons is not None
        else default_e6_comparisons(avail_methods)
    )
    if not comp_list:
        return pd.DataFrame(columns=columns)

    raw_rows: list[dict[str, Any]] = []
    for m_spec in metrics:
        sub = _metric_slice(work, m_spec)
        if sub.empty:
            continue
        direction = str(m_spec["direction"])
        tie_tol = float(m_spec.get("tie_tol", 1e-12))
        m_name = str(m_spec["metric"])
        m_key = str(m_spec["metric_key"])
        m_label = str(m_spec.get("label", m_name))

        for eps_val in sorted(sub["eps"].unique().tolist()):
            esub = sub[sub["eps"] == eps_val]
            fold_agg_df = (
                esub.groupby(["dataset", "fold", "method"], as_index=False)["value"].mean()
            )
            gran_specs: list[tuple[str, pd.DataFrame, list[str]]] = []
            if "unit" in granularities:
                gran_specs.append(("unit", esub, ["dataset", "fold", "seed"]))
            if "fold_agg" in granularities:
                gran_specs.append(("fold_agg", fold_agg_df, ["dataset", "fold"]))

            for gran, frame, join_cols in gran_specs:
                for method_a, method_b in comp_list:
                    fa = frame[frame["method"] == method_a][join_cols + ["value"]]
                    fb = frame[frame["method"] == method_b][join_cols + ["value"]]
                    if fa.empty or fb.empty:
                        continue
                    merged = fa.merge(fb, on=join_cols, suffixes=("_a", "_b"), how="inner")
                    if len(merged) < 2:
                        continue
                    res = paired_wilcoxon_test(
                        merged["value_a"].to_numpy(dtype=np.float64),
                        merged["value_b"].to_numpy(dtype=np.float64),
                        direction=direction,
                        tie_tol=tie_tol,
                    )
                    if res is None:
                        continue
                    raw_rows.append(
                        {
                            "granularity": gran,
                            "eps": float(eps_val),
                            "method_a": method_a,
                            "method_b": method_b,
                            "comparison": f"{method_a} vs {method_b}",
                            "metric": m_name,
                            "metric_key": m_key,
                            "metric_label": m_label,
                            "direction": direction,
                            "n_pairs": int(res["n_pairs"]),
                            "n_nonzero": int(res["n_nonzero"]),
                            "delta_mean": float(res["delta_mean"]),
                            "delta_median": float(res["delta_median"]),
                            "stat": float(res["stat"]),
                            "p_better": float(res["p_better"]),
                            "p_worse": float(res["p_worse"]),
                            "p_twosided": float(res["p_twosided"]),
                            "p_better_holm": 1.0,
                            "p_worse_holm": 1.0,
                            "p_twosided_holm": 1.0,
                            "r_rb": float(res["r_rb"]),
                            "wins": int(res["wins"]),
                            "ties": int(res["ties"]),
                            "losses": int(res["losses"]),
                            "significant_better_holm": False,
                            "significant_worse_holm": False,
                            "decision": "NS",
                        }
                    )

    out = pd.DataFrame(raw_rows, columns=columns)
    if out.empty:
        return out

    for _, idx in out.groupby(["granularity", "eps", "metric", "metric_key"]).groups.items():
        pos = list(idx)
        pb_adj = holm_bonferroni(out.loc[pos, "p_better"].to_numpy(dtype=np.float64))
        pw_adj = holm_bonferroni(out.loc[pos, "p_worse"].to_numpy(dtype=np.float64))
        pt_adj = holm_bonferroni(out.loc[pos, "p_twosided"].to_numpy(dtype=np.float64))
        out.loc[pos, "p_better_holm"] = pb_adj
        out.loc[pos, "p_worse_holm"] = pw_adj
        out.loc[pos, "p_twosided_holm"] = pt_adj
        sig_better = pb_adj < float(alpha)
        sig_worse = (~sig_better) & (pw_adj < float(alpha))
        out.loc[pos, "significant_better_holm"] = sig_better
        out.loc[pos, "significant_worse_holm"] = sig_worse
        out.loc[pos, "decision"] = [
            "Better" if sb else ("Worse" if sw else "NS")
            for sb, sw in zip(sig_better, sig_worse)
        ]

    out = out.sort_values(
        by=["granularity", "eps", "metric", "metric_key", "method_a", "method_b"],
        kind="mergesort",
    ).reset_index(drop=True)
    if out.isna().any().any():
        raise AssertionError("NaN detected in e6_wilcoxon_per_eps output.")
    return out


def build_win_tie_loss_summary(wilcoxon_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate win/tie/loss counts, rates, and significant-decision tallies across comparisons."""
    columns = [
        "granularity",
        "method_a",
        "method_b",
        "comparison",
        "metric",
        "metric_key",
        "metric_label",
        "n_scopes",
        "total_pairs",
        "wins",
        "ties",
        "losses",
        "win_rate",
        "tie_rate",
        "loss_rate",
        "sig_better_count",
        "ns_count",
        "sig_worse_count",
    ]
    if wilcoxon_df.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    grp_cols = ["granularity", "method_a", "method_b", "comparison", "metric", "metric_key", "metric_label"]
    for keys, grp in wilcoxon_df.groupby(grp_cols, sort=True):
        gran, ma, mb, comp, m_name, m_key, m_label = keys
        tot_pairs = int(grp["n_pairs"].sum())
        w = int(grp["wins"].sum())
        t = int(grp["ties"].sum())
        l = int(grp["losses"].sum())
        denom = float(max(1, tot_pairs))
        sig_b = int((grp["decision"] == "Better").sum())
        sig_w = int((grp["decision"] == "Worse").sum())
        ns_c = int((grp["decision"] == "NS").sum())
        rows.append(
            {
                "granularity": str(gran),
                "method_a": str(ma),
                "method_b": str(mb),
                "comparison": str(comp),
                "metric": str(m_name),
                "metric_key": str(m_key),
                "metric_label": str(m_label),
                "n_scopes": int(len(grp)),
                "total_pairs": tot_pairs,
                "wins": w,
                "ties": t,
                "losses": l,
                "win_rate": float(w) / denom,
                "tie_rate": float(t) / denom,
                "loss_rate": float(l) / denom,
                "sig_better_count": sig_b,
                "ns_count": ns_c,
                "sig_worse_count": sig_w,
            }
        )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out = out.sort_values(
            by=["granularity", "metric", "metric_key", "method_a", "method_b"],
            kind="mergesort",
        ).reset_index(drop=True)
    if out.isna().any().any():
        raise AssertionError("NaN detected in e6_win_tie_loss output.")
    return out


def _method_label(method: str) -> str:
    return _METHOD_DISPLAY.get(method, _latex_escape(method))


def _format_p_tex(p: float) -> str:
    if p < 1e-4:
        return "$<10^{-4}$"
    return f"{p:.4f}"


def export_e6_latex_tables(
    summary_df: pd.DataFrame,
    wilcoxon_df: pd.DataFrame,
    tables_dir: Path,
    *,
    alpha: float = 0.05,
    per_eps_wilcoxon_df: pd.DataFrame | None = None,
) -> list[Path]:
    """Export E6 main results, pooled Wilcoxon, and per-dataset Wilcoxon LaTeX tables."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Main results table (mean ± 95% CI per dataset x eps x method)
    main_metrics = [
        ("table_cmi", "main", "Table CMI $\\downarrow$", "lower", "{:.4f}"),
        ("tvd_k", "2", "2-TVD $\\downarrow$", "lower", "{:.4f}"),
        ("tvd_to_opt", "2", "TVD-Opt $\\downarrow$", "lower", "{:.4f}"),
        ("auc", "lr", "AUC (LR) $\\uparrow$", "higher", "{:.3f}"),
        ("eo_gap", "lr", "EO Gap $\\downarrow$", "lower", "{:.3f}"),
    ]
    main_lines = [
        "% Auto-generated by privci_j.experiments.e6 — do not edit manually.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{E6 end-to-end B1 comparison (mean $\\pm$ 95\\% CI across folds and seeds, $n_{\\text{frac}}=1.0$). Best constrained method per $(dataset, \\varepsilon, metric)$ is shown in bold.}",
        "\\label{tab:e6-main-results}",
        "\\begin{tabular}{l r l " + " ".join(["c"] * len(main_metrics)) + "}",
        "\\toprule",
        "Dataset & $\\varepsilon$ & Method & " + " & ".join(m[2] for m in main_metrics) + " \\\\",
        "\\midrule",
    ]
    if not summary_df.empty:
        ds_list = sorted(summary_df["dataset"].unique().tolist())
        for ds in ds_list:
            ds_sub = summary_df[summary_df["dataset"] == ds]
            for eps_val in sorted(ds_sub["eps"].unique().tolist()):
                cell_sub = ds_sub[ds_sub["eps"] == eps_val]
                methods_here = sorted(cell_sub["method"].unique().tolist())
                constrained = [
                    m
                    for m in methods_here
                    if is_hard_structural(m)
                    or m.endswith("+repair")
                    or m.endswith("+decouple")
                    or m == "privcir"
                ]
                best_constrained: dict[tuple[str, str], str] = {}
                for m_name, m_key, _, direction, _ in main_metrics:
                    c_rows = cell_sub[
                        (cell_sub["metric"] == m_name)
                        & (cell_sub["metric_key"] == m_key)
                        & (cell_sub["method"].isin(constrained))
                    ]
                    if not c_rows.empty:
                        idx_best = (
                            c_rows["mean"].idxmin()
                            if direction == "lower"
                            else c_rows["mean"].idxmax()
                        )
                        best_constrained[(m_name, m_key)] = str(c_rows.loc[idx_best, "method"])

                for m_idx, method in enumerate(methods_here):
                    ds_col = _latex_escape(ds.upper()) if m_idx == 0 else ""
                    eps_col = f"{eps_val:g}" if m_idx == 0 else ""
                    cells: list[str] = []
                    for m_name, m_key, _, _, fmt in main_metrics:
                        hit = cell_sub[
                            (cell_sub["method"] == method)
                            & (cell_sub["metric"] == m_name)
                            & (cell_sub["metric_key"] == m_key)
                        ]
                        if hit.empty:
                            cells.append("--")
                        else:
                            row = hit.iloc[0]
                            val_txt = f"{fmt.format(float(row['mean']))} $\\pm$ {fmt.format(float(row['ci95']))}"
                            if best_constrained.get((m_name, m_key)) == method:
                                val_txt = f"\\textbf{{{val_txt}}}"
                            cells.append(val_txt)
                    main_lines.append(
                        f"{ds_col} & {eps_col} & {_method_label(method)} & "
                        + " & ".join(cells)
                        + " \\\\"
                    )
                main_lines.append("\\midrule")
    if main_lines[-1] == "\\midrule":
        main_lines.pop()
    main_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    main_path = tables_dir / "e6_main_results.tex"
    _atomic_write_text(main_path, "\n".join(main_lines) + "\n")
    written.append(main_path)

    # 2. Pooled Wilcoxon hypothesis table (prefer fold_agg, else unit, else cell_agg)
    pooled_gran = "unit"
    for cand in ("fold_agg", "unit", "cell_agg"):
        if not wilcoxon_df.empty and (wilcoxon_df["granularity"] == cand).any():
            pooled_gran = cand
            break
    pooled_df = (
        wilcoxon_df[wilcoxon_df["granularity"] == pooled_gran]
        if not wilcoxon_df.empty
        else wilcoxon_df
    )

    wil_lines = [
        "% Auto-generated by privci_j.experiments.e6 — do not edit manually.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        (
            f"\\caption{{E6 paired one-sided Wilcoxon signed-rank tests (granularity: \\texttt{{{_latex_escape(pooled_gran)}}}, "
            f"Holm-Bonferroni corrected at $\\alpha={alpha:g}$). $\\Delta = \\text{{A}} - \\text{{B}}$.}}"
        ),
        "\\label{tab:e6-wilcoxon-tests}",
        "\\begin{tabular}{l l r r r r c l}",
        "\\toprule",
        "Comparison & Metric & $n$ & $\\Delta_{\\text{mean}}$ & $p_{\\text{better}}$ & $p_{\\text{Holm}}$ & W/T/L & Decision \\\\",
        "\\midrule",
    ]
    for _, row in pooled_df.iterrows():
        comp_lbl = f"{_method_label(str(row['method_a']))} vs {_method_label(str(row['method_b']))}"
        wtl = f"{int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])}"
        wil_lines.append(
            f"{comp_lbl} & {_latex_escape(str(row['metric_label']))} & {int(row['n_pairs'])} & "
            f"{float(row['delta_mean']):+.4f} & {_format_p_tex(float(row['p_better']))} & "
            f"{_format_p_tex(float(row['p_better_holm']))} & {wtl} & {row['decision']} \\\\"
        )
    wil_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    wil_path = tables_dir / "e6_wilcoxon_tests.tex"
    _atomic_write_text(wil_path, "\n".join(wil_lines) + "\n")
    written.append(wil_path)

    # 3. Per-dataset Wilcoxon breakdown table
    per_ds_df = (
        wilcoxon_df[wilcoxon_df["granularity"] == "per_dataset_unit"]
        if not wilcoxon_df.empty
        else wilcoxon_df
    )
    pds_lines = [
        "% Auto-generated by privci_j.experiments.e6 — do not edit manually.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{E6 per-dataset paired Wilcoxon signed-rank tests (Holm-Bonferroni corrected within each dataset$\\times$metric family at $\\alpha={alpha:g}$).}}",
        "\\label{tab:e6-per-dataset-wilcoxon}",
        "\\begin{tabular}{l l l r r r r c l}",
        "\\toprule",
        "Dataset & Comparison & Metric & $n$ & $\\Delta_{\\text{mean}}$ & $p_{\\text{better}}$ & $p_{\\text{Holm}}$ & W/T/L & Decision \\\\",
        "\\midrule",
    ]
    for _, row in per_ds_df.iterrows():
        comp_lbl = f"{_method_label(str(row['method_a']))} vs {_method_label(str(row['method_b']))}"
        wtl = f"{int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])}"
        pds_lines.append(
            f"{_latex_escape(str(row['dataset_scope']).upper())} & {comp_lbl} & "
            f"{_latex_escape(str(row['metric_label']))} & {int(row['n_pairs'])} & "
            f"{float(row['delta_mean']):+.4f} & {_format_p_tex(float(row['p_better']))} & "
            f"{_format_p_tex(float(row['p_better_holm']))} & {wtl} & {row['decision']} \\\\"
        )
    pds_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    pds_path = tables_dir / "e6_per_dataset_wilcoxon.tex"
    _atomic_write_text(pds_path, "\n".join(pds_lines) + "\n")
    written.append(pds_path)

    # 4. Fold-aggregated 95% CI main results table (when fold_ci95 is available)
    if not summary_df.empty and {"fold_mean", "fold_ci95"}.issubset(summary_df.columns):
        fold_lines = [
            "% Auto-generated by privci_j.experiments.e6 — do not edit manually.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\scriptsize",
            "\\caption{E6 end-to-end B1 comparison (fold-aggregated mean $\\pm$ 95\\% CI across folds, $n_{\\text{frac}}=1.0$). Best constrained method per $(dataset, \\varepsilon, metric)$ is shown in bold.}",
            "\\label{tab:e6-main-results-fold-ci}",
            "\\begin{tabular}{l r l " + " ".join(["c"] * len(main_metrics)) + "}",
            "\\toprule",
            "Dataset & $\\varepsilon$ & Method & " + " & ".join(m[2] for m in main_metrics) + " \\\\",
            "\\midrule",
        ]
        for ds in sorted(summary_df["dataset"].unique().tolist()):
            ds_sub = summary_df[summary_df["dataset"] == ds]
            for eps_val in sorted(ds_sub["eps"].unique().tolist()):
                cell_sub = ds_sub[ds_sub["eps"] == eps_val]
                methods_here = sorted(cell_sub["method"].unique().tolist())
                constrained = [
                    m
                    for m in methods_here
                    if is_hard_structural(m)
                    or m.endswith("+repair")
                    or m.endswith("+decouple")
                    or m == "privcir"
                ]
                best_constrained_f: dict[tuple[str, str], str] = {}
                for m_name, m_key, _, direction, _ in main_metrics:
                    c_rows = cell_sub[
                        (cell_sub["metric"] == m_name)
                        & (cell_sub["metric_key"] == m_key)
                        & (cell_sub["method"].isin(constrained))
                    ]
                    if not c_rows.empty:
                        idx_best = (
                            c_rows["fold_mean"].idxmin()
                            if direction == "lower"
                            else c_rows["fold_mean"].idxmax()
                        )
                        best_constrained_f[(m_name, m_key)] = str(c_rows.loc[idx_best, "method"])

                for m_idx, method in enumerate(methods_here):
                    ds_col = _latex_escape(ds.upper()) if m_idx == 0 else ""
                    eps_col = f"{eps_val:g}" if m_idx == 0 else ""
                    cells = []
                    for m_name, m_key, _, _, fmt in main_metrics:
                        hit = cell_sub[
                            (cell_sub["method"] == method)
                            & (cell_sub["metric"] == m_name)
                            & (cell_sub["metric_key"] == m_key)
                        ]
                        if hit.empty:
                            cells.append("--")
                        else:
                            row = hit.iloc[0]
                            val_txt = f"{fmt.format(float(row['fold_mean']))} $\\pm$ {fmt.format(float(row['fold_ci95']))}"
                            if best_constrained_f.get((m_name, m_key)) == method:
                                val_txt = f"\\textbf{{{val_txt}}}"
                            cells.append(val_txt)
                    fold_lines.append(
                        f"{ds_col} & {eps_col} & {_method_label(method)} & "
                        + " & ".join(cells)
                        + " \\\\"
                    )
                fold_lines.append("\\midrule")
        if fold_lines[-1] == "\\midrule":
            fold_lines.pop()
        fold_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        fold_path = tables_dir / "e6_main_results_fold_ci.tex"
        _atomic_write_text(fold_path, "\n".join(fold_lines) + "\n")
        written.append(fold_path)

    # 5. Per-epsilon Wilcoxon breakdown table
    if per_eps_wilcoxon_df is not None:
        pe_gran = "fold_agg"
        if not per_eps_wilcoxon_df.empty and not (per_eps_wilcoxon_df["granularity"] == "fold_agg").any():
            pe_gran = "unit"
        pe_df = (
            per_eps_wilcoxon_df[per_eps_wilcoxon_df["granularity"] == pe_gran]
            if not per_eps_wilcoxon_df.empty
            else per_eps_wilcoxon_df
        )
        pe_lines = [
            "% Auto-generated by privci_j.experiments.e6 — do not edit manually.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\scriptsize",
            (
                f"\\caption{{E6 per-$\\varepsilon$ paired Wilcoxon signed-rank tests (granularity: "
                f"\\texttt{{{_latex_escape(pe_gran)}}}, Holm-Bonferroni corrected within each $\\varepsilon\\times$metric family at $\\alpha={alpha:g}$).}}"
            ),
            "\\label{tab:e6-per-eps-wilcoxon}",
            "\\begin{tabular}{r l l r r r r c l}",
            "\\toprule",
            "$\\varepsilon$ & Comparison & Metric & $n$ & $\\Delta_{\\text{mean}}$ & $p_{\\text{better}}$ & $p_{\\text{Holm}}$ & W/T/L & Decision \\\\",
            "\\midrule",
        ]
        for _, row in pe_df.iterrows():
            comp_lbl = f"{_method_label(str(row['method_a']))} vs {_method_label(str(row['method_b']))}"
            wtl = f"{int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])}"
            pe_lines.append(
                f"{float(row['eps']):g} & {comp_lbl} & "
                f"{_latex_escape(str(row['metric_label']))} & {int(row['n_pairs'])} & "
                f"{float(row['delta_mean']):+.4f} & {_format_p_tex(float(row['p_better']))} & "
                f"{_format_p_tex(float(row['p_better_holm']))} & {wtl} & {row['decision']} \\\\"
            )
        pe_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        pe_path = tables_dir / "e6_per_eps_wilcoxon.tex"
        _atomic_write_text(pe_path, "\n".join(pe_lines) + "\n")
        written.append(pe_path)

    return written


def run_e6(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    e3_csv: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    eps_list: Sequence[float] | None = None,
    n_frac: float | None = None,
    alpha: float | None = None,
) -> Path:
    """Aggregate existing E3 results and export E6 summary, Wilcoxon tests, W/T/L, and LaTeX tables."""
    cfg_path, repo_root = resolve_config_path(config_path)
    cfg = load_journal_config(cfg_path)
    e6_cfg = cfg.get("e6") or {}

    resolved_out = resolve_out_dir(out_dir, cfg, repo_root)
    resolved_out.mkdir(parents=True, exist_ok=True)
    tables_dir = resolved_out / "tables"

    e3_path = Path(e3_csv) if e3_csv is not None else (resolved_out / "e3.csv")
    if not e3_path.is_file():
        raise FileNotFoundError(
            f"E6 requires existing E3 results CSV at {e3_path}. "
            "Run `--experiment e3` first or pass `--e3-csv`."
        )

    eff_n_frac = float(n_frac) if n_frac is not None else float(e6_cfg.get("n_frac", 1.0))
    eff_alpha = float(alpha) if alpha is not None else float(e6_cfg.get("alpha", 0.05))
    granularities = tuple(str(g) for g in e6_cfg.get("granularities", DEFAULT_E6_GRANULARITIES))

    raw_e3 = pd.read_csv(e3_path, encoding="utf-8")
    summary_df = aggregate_e6_summary(
        raw_e3,
        n_frac=eff_n_frac,
        datasets=datasets,
        eps_list=eps_list,
    )
    wilcoxon_df = compute_e6_wilcoxon(
        raw_e3,
        n_frac=eff_n_frac,
        alpha=eff_alpha,
        granularities=granularities,
        datasets=datasets,
        eps_list=eps_list,
    )
    per_eps_wilcoxon_df = compute_e6_per_eps_wilcoxon(
        raw_e3,
        n_frac=eff_n_frac,
        alpha=eff_alpha,
        datasets=datasets,
        eps_list=eps_list,
    )
    wtl_df = build_win_tie_loss_summary(wilcoxon_df)

    summary_csv = resolved_out / "e6_summary.csv"
    wilcoxon_csv = resolved_out / "e6_wilcoxon.csv"
    wilcoxon_per_eps_csv = resolved_out / "e6_wilcoxon_per_eps.csv"
    wtl_csv = resolved_out / "e6_win_tie_loss.csv"
    _atomic_write_csv(summary_csv, summary_df)
    _atomic_write_csv(wilcoxon_csv, wilcoxon_df)
    _atomic_write_csv(wilcoxon_per_eps_csv, per_eps_wilcoxon_df)
    _atomic_write_csv(wtl_csv, wtl_df)
    export_e6_latex_tables(
        summary_df,
        wilcoxon_df,
        tables_dir,
        alpha=eff_alpha,
        per_eps_wilcoxon_df=per_eps_wilcoxon_df,
    )

    return wilcoxon_csv


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run E6 end-to-end B1 statistical analysis and LaTeX export over e3.csv."
    )
    parser.add_argument("--config", type=str, default="config/journal/fast.yaml")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--e3-csv", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--eps", type=str, default=None)
    parser.add_argument("--n-frac", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    args = parser.parse_args(argv)

    datasets = parse_csv_list(args.datasets)
    eps_raw = parse_csv_list(args.eps)
    eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None

    out_path = run_e6(
        args.config,
        out_dir=args.out_dir,
        e3_csv=args.e3_csv,
        datasets=datasets,
        eps_list=eps_list,
        n_frac=args.n_frac,
        alpha=args.alpha,
    )
    print(f"E6 complete: {out_path}")


if __name__ == "__main__":
    main()
