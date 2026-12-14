"""E7 figures: tvd_to_clean, clean-test AUC, and CMI vs epsilon across B3 corruptions."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from privci_j.benchmarks.data_quality import B3_CORRUPTIONS, classify_severity
from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style
from privci_j.plots.style import (
    apply_pub_rc,
    enforcement_style,
    maybe_suptitle,
    paired_mean_ci95,
    pretty_dataset_label,
    save_fig as _save_fig,
)

apply_pub_rc()

_DATASET_RE = re.compile(
    r"^(?P<source>[a-z0-9_-]+)_(?P<corr>label_leakage|default_imputation|selection_bias)_q(?P<qtok>[0-9p]+)$"
)

_CORR_LABELS: dict[str, str] = {
    "label_leakage": "Label Leakage",
    "default_imputation": "Default Imputation",
    "selection_bias": "Selection Bias",
}

_SEV_ORDER: tuple[str, ...] = ("low", "med", "high")


def _ordered_methods(methods: Sequence[str]) -> list[str]:
    pref = [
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
    ]
    rank = {m: i for i, m in enumerate(pref)}
    return sorted({str(m) for m in methods}, key=lambda m: (rank.get(m, 999), m))


def _load_e7_structures(structures_dir: Path) -> dict[str, dict[str, Any]]:
    meta_by_dataset: dict[str, dict[str, Any]] = {}
    if not structures_dir.is_dir():
        return meta_by_dataset
    for p in sorted(structures_dir.glob("e7_*.json")):
        with p.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ds = payload.get("dataset")
        if ds and ds not in meta_by_dataset and payload.get("source_dataset"):
            meta_by_dataset[str(ds)] = {
                "source_dataset": str(payload["source_dataset"]),
                "corruption": str(payload["corruption"]),
                "strength": float(payload["strength"]),
                "severity": str(payload.get("severity") or classify_severity(payload["corruption"], float(payload["strength"]))),
            }
    return meta_by_dataset


def _parse_b3_dataset_meta(
    dataset_name: str,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, str, float, str]:
    ds = str(dataset_name).strip().lower()
    if meta_by_dataset and ds in meta_by_dataset:
        m = meta_by_dataset[ds]
        return (
            str(m["source_dataset"]),
            str(m["corruption"]),
            float(m["strength"]),
            str(m["severity"]),
        )
    match = _DATASET_RE.match(ds)
    if match:
        src = match.group("source")
        corr = match.group("corr")
        q_val = float(match.group("qtok").replace("p", "."))
        sev = classify_severity(corr, q_val)
        return src, corr, q_val, sev
    return ds, "unknown", 0.0, "med"


def _attach_meta(
    df: pd.DataFrame,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    parsed = [
        _parse_b3_dataset_meta(ds, meta_by_dataset)
        for ds in out["dataset"].astype(str)
    ]
    out["source_dataset"] = [p[0] for p in parsed]
    out["corruption"] = [p[1] for p in parsed]
    out["strength"] = [p[2] for p in parsed]
    out["severity"] = [p[3] for p in parsed]

    if datasets is not None:
        wanted = {str(d).strip().lower() for d in datasets}
        out = out[out["source_dataset"].isin(wanted)]
    return out


def _plot_faceted_vs_eps(
    work: pd.DataFrame,
    *,
    source_dataset: str,
    metric: str,
    metric_key: str,
    ylabel: str,
    title: str,
    stem: str,
    out_dir: Path,
    use_log_y: bool = False,
    show_clean_ref: bool = False,
    show_corrupt_ref: bool = True,
    cmi_floor_ref: bool = False,
) -> list[Path]:
    sub = work[
        (work["source_dataset"] == source_dataset)
        & (work["metric"].astype(str) == metric)
        & (work["metric_key"].astype(str) == metric_key)
    ]
    if sub.empty:
        return []

    corrs = [c for c in B3_CORRUPTIONS if (sub["corruption"] == c).any()]
    sevs = [s for s in _SEV_ORDER if (sub["severity"] == s).any()]
    if not corrs or not sevs:
        return []

    horizontal_1row = len(sevs) == 1 and len(corrs) > 1
    n_rows = 1 if horizontal_1row else len(corrs)
    n_cols = len(corrs) if horizontal_1row else len(sevs)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols + 0.6, 3.6 * n_rows + 0.8),
        squeeze=False,
        sharex=True,
        sharey=horizontal_1row,
    )

    priv_methods = _ordered_methods(
        [
            m
            for m in sub["method"].astype(str).unique()
            if m not in ("clean_real", "corrupt_real")
        ]
    )
    legend_handles: dict[str, Any] = {}

    for r_idx, corr in enumerate(corrs):
        for c_idx, sev in enumerate(sevs):
            ax = axes[0, r_idx] if horizontal_1row else axes[r_idx, c_idx]
            cell = sub[(sub["corruption"] == corr) & (sub["severity"] == sev)]
            if cell.empty:
                ax.axis("off")
                continue

            q_val = float(cell["strength"].iloc[0])

            for method in priv_methods:
                m_df = cell[cell["method"].astype(str) == method]
                if m_df.empty:
                    continue
                eps_vals = sorted(m_df["eps"].astype(float).unique())
                means, lows, highs = [], [], []
                y_floor = 1e-12 if use_log_y else 0.0
                for ev in eps_vals:
                    vals = m_df[m_df["eps"].astype(float) == ev]["value"].to_numpy(dtype=np.float64)
                    if use_log_y:
                        vals = np.clip(vals, 1e-12, None)
                    mu, ci = _mean_ci95(vals)
                    means.append(max(y_floor, mu) if use_log_y else mu)
                    lows.append(max(y_floor, mu - ci))
                    highs.append(max(y_floor, mu + ci) if use_log_y else (mu + ci))
                color, ls, marker = _method_style(method)
                lbl = _METHOD_LABELS.get(method, method)
                x_arr = np.asarray(eps_vals, dtype=np.float64)
                means_arr = np.asarray(means, dtype=np.float64)
                low_arr = np.asarray(lows, dtype=np.float64)
                high_arr = np.asarray(highs, dtype=np.float64)
                line, = ax.plot(
                    x_arr,
                    means_arr,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=4.5,
                    linewidth=1.7,
                    alpha=0.92,
                    label=lbl,
                    zorder=3,
                )
                if np.any(high_arr > low_arr):
                    ax.fill_between(x_arr, low_arr, high_arr, color=color, alpha=0.08, zorder=2)
                legend_handles.setdefault(lbl, line)

            if show_clean_ref:
                clean_rows = cell[cell["method"].astype(str) == "clean_real"]
                if not clean_rows.empty:
                    ref_val = float(clean_rows["value"].mean())
                    if use_log_y:
                        ref_val = max(1e-12, ref_val)
                    h = ax.axhline(
                        ref_val,
                        color="#2ca02c",
                        linestyle="-.",
                        linewidth=1.2,
                        label="Clean Real",
                    )
                    legend_handles.setdefault("Clean Real", h)

            if show_corrupt_ref:
                corr_rows = cell[cell["method"].astype(str) == "corrupt_real"]
                if not corr_rows.empty:
                    ref_val = float(corr_rows["value"].mean())
                    if use_log_y:
                        ref_val = max(1e-12, ref_val)
                    h = ax.axhline(
                        ref_val,
                        color="#333333",
                        linestyle="--",
                        linewidth=1.2,
                        label="Corrupt Real",
                    )
                    legend_handles.setdefault("Corrupt Real", h)

            if cmi_floor_ref:
                fl = work[
                    (work["source_dataset"] == source_dataset)
                    & (work["corruption"] == corr)
                    & (work["severity"] == sev)
                    & (work["metric"].astype(str) == "cmi_floor")
                ]
                if not fl.empty:
                    fl_val = max(1e-12, float(fl["value"].mean()))
                    h = ax.axhline(
                        fl_val,
                        color="#79706e",
                        linestyle=":",
                        linewidth=1.2,
                        label="CMI Floor",
                    )
                    legend_handles.setdefault("CMI Floor", h)

            ax.set_xscale("log")
            priv_cell = cell[cell["method"].astype(str).isin(priv_methods)]
            all_eps = sorted(
                {
                    float(e)
                    for e in priv_cell["eps"].dropna().unique()
                    if math.isfinite(float(e)) and float(e) > 0.0
                }
            )
            if all_eps:
                ax.set_xticks(all_eps)
                ax.set_xticklabels([f"{e:g}" for e in all_eps])
            ax.xaxis.set_minor_formatter(NullFormatter())
            if use_log_y:
                ax.set_yscale("log")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.set_title(f"{_CORR_LABELS.get(corr, corr)} ({sev}, q={q_val:g})", fontsize=9.5)
            if horizontal_1row or r_idx == len(corrs) - 1:
                ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=9)
            if (horizontal_1row and r_idx == 0) or (not horizontal_1row and c_idx == 0):
                ax.set_ylabel(ylabel, fontsize=9)

    sup = maybe_suptitle(fig, f"{title}: {pretty_dataset_label(source_dataset)}", fontsize=11.5, y=0.99)
    extra: list[Any] = [sup] if sup is not None else []
    if legend_handles:
        leg = fig.legend(
            list(legend_handles.values()),
            list(legend_handles.keys()),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(4, len(legend_handles)),
            fontsize=8,
            frameon=True,
        )
        extra.append(leg)

    rect_bottom = 0.17 if horizontal_1row else 0.11
    fig.tight_layout(rect=(0.0, rect_bottom, 1.0, 0.93 if sup is not None else 0.98))
    return list(_save_fig(fig, out_dir, stem, extra_artists=extra))


def plot_e7_tvd_to_clean(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot target-pair (headline) and 2-way TVD to clean train vs epsilon across B3 corruptions."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    outputs: list[Path] = []
    for src in sorted(work["source_dataset"].unique().tolist()):
        if not work[(work["source_dataset"] == src) & (work["metric"] == "tvd_to_clean") & (work["metric_key"] == "target_pair")].empty:
            outputs.extend(
                _plot_faceted_vs_eps(
                    work,
                    source_dataset=src,
                    metric="tvd_to_clean",
                    metric_key="target_pair",
                    ylabel="Target-Pair (A, B) TVD to Clean (lower better)",
                    title="Data Quality Repair — Spurious Pair (A, B) TVD to Clean",
                    stem=f"e7_{src}_target_pair_tvd",
                    out_dir=out_dir,
                    use_log_y=False,
                    show_clean_ref=False,
                    show_corrupt_ref=True,
                )
            )
        outputs.extend(
            _plot_faceted_vs_eps(
                work,
                source_dataset=src,
                metric="tvd_to_clean",
                metric_key="2",
                ylabel="2-way TVD to Clean (lower better)",
                title="Data Quality Repair — Global 2-way TVD to Clean",
                stem=f"e7_{src}_tvd_to_clean",
                out_dir=out_dir,
                use_log_y=False,
                show_clean_ref=False,
                show_corrupt_ref=True,
            )
        )
    return outputs


def plot_e7_target_pair_delta(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot paired target-pair TVD delta vs same-family unconstrained (<0: CI enforcement helps)."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    tp = work[(work["metric"].astype(str) == "tvd_to_clean") & (work["metric_key"].astype(str) == "target_pair")].copy()
    if tp.empty:
        return []

    outputs: list[Path] = []
    for src in sorted(tp["source_dataset"].unique().tolist()):
        src_df = tp[tp["source_dataset"] == src]
        corrs = [c for c in B3_CORRUPTIONS if (src_df["corruption"] == c).any()]
        sevs = [s for s in _SEV_ORDER if (src_df["severity"] == s).any()]
        if not corrs or not sevs:
            continue

        horizontal_1row = len(sevs) == 1 and len(corrs) > 1
        n_rows = 1 if horizontal_1row else len(corrs)
        n_cols = len(corrs) if horizontal_1row else len(sevs)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4.4 * n_cols + 0.6, 3.5 * n_rows + 0.8),
            squeeze=False,
            sharex=True,
            sharey=horizontal_1row,
        )
        legend_handles: dict[str, Any] = {}
        pairs = [
            ("privci_mst", "mst", "PrivCI-MST − MST"),
            ("mst+repair", "mst", "MST+Repair − MST"),
            ("privci_aim", "aim", "PrivCI-AIM − AIM"),
            ("aim+repair", "aim", "AIM+Repair − AIM"),
            ("privci_privbayes", "privbayes", "PrivCI-PB − PB"),
            ("privbayes+repair", "privbayes", "PB+Repair − PB"),
        ]
        for r_idx, corr in enumerate(corrs):
            for c_idx, sev in enumerate(sevs):
                ax = axes[0, r_idx] if horizontal_1row else axes[r_idx, c_idx]
                cell = src_df[(src_df["corruption"] == corr) & (src_df["severity"] == sev)]
                if cell.empty:
                    ax.axis("off")
                    continue
                q_val = float(cell["strength"].iloc[0])
                any_plotted = False
                for m_c, m_u, lbl in pairs:
                    dc = cell[cell["method"].astype(str) == m_c]
                    du = cell[cell["method"].astype(str) == m_u]
                    if dc.empty or du.empty:
                        continue
                    merged = dc[["eps", "seed", "value"]].merge(
                        du[["eps", "seed", "value"]], on=["eps", "seed"], suffixes=("_c", "_u"), how="inner"
                    )
                    if merged.empty:
                        continue
                    eps_vals = sorted(merged["eps"].astype(float).unique())
                    means, cis = [], []
                    for ev in eps_vals:
                        sub_e = merged[merged["eps"].astype(float) == ev]
                        mu, hw = paired_mean_ci95(
                            sub_e["value_c"].to_numpy(dtype=np.float64),
                            sub_e["value_u"].to_numpy(dtype=np.float64),
                        )
                        means.append(mu)
                        cis.append(hw)
                    color, ls, marker = _method_style(m_c)
                    x_arr = np.asarray(eps_vals, dtype=np.float64)
                    y_arr = np.asarray(means, dtype=np.float64)
                    c_arr = np.asarray(cis, dtype=np.float64)
                    line, = ax.plot(x_arr, y_arr, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.7, label=lbl, zorder=3)
                    if np.any(c_arr > 0):
                        ax.fill_between(x_arr, y_arr - c_arr, y_arr + c_arr, color=color, alpha=0.08, zorder=2)
                    legend_handles.setdefault(lbl, line)
                    any_plotted = True

                if not any_plotted:
                    ax.axis("off")
                    continue
                ax.set_xscale("log")
                all_eps = sorted({float(e) for e in cell["eps"].dropna().unique() if float(e) > 0.0})
                if all_eps:
                    if len(all_eps) == 1:
                        ax.set_xlim(all_eps[0] * 0.5, all_eps[0] * 2.0)
                    ax.set_xticks(all_eps)
                    ax.set_xticklabels([f"{e:g}" for e in all_eps])
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.relim()
                ax.autoscale_view(scalex=(len(all_eps) != 1), scaley=True)
                y_lo, y_hi = ax.get_ylim()
                if abs(y_hi - y_lo) <= 1e-12:
                    ax.set_ylim(y_lo - 0.01, y_hi + 0.01)
                ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.set_title(f"{_CORR_LABELS.get(corr, corr)} ({sev}, q={q_val:g})", fontsize=9.5)
                if horizontal_1row or r_idx == len(corrs) - 1:
                    ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=9)
                if (horizontal_1row and r_idx == 0) or (not horizontal_1row and c_idx == 0):
                    ax.set_ylabel(r"$\Delta$ Target-Pair TVD (<0: better)", fontsize=9)

        sup = maybe_suptitle(fig, f"Paired Target-Pair (A, B) Improvement Over Unconstrained: {pretty_dataset_label(src)}", fontsize=11.0, y=0.99)
        extra: list[Any] = [sup] if sup is not None else []
        if legend_handles:
            leg = fig.legend(list(legend_handles.values()), list(legend_handles.keys()), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=min(3, len(legend_handles)), fontsize=8, frameon=True)
            extra.append(leg)
        fig.tight_layout(rect=(0.0, 0.17 if horizontal_1row else 0.11, 1.0, 0.93 if sup is not None else 0.98))
        outputs.extend(_save_fig(fig, out_dir, f"e7_{src}_target_pair_delta", extra_artists=extra))
    return outputs


def plot_e7_vs_strength(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot target-pair TVD (or delta) vs corruption strength q at fixed anchor epsilon."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    tp = work[(work["metric"].astype(str) == "tvd_to_clean") & (work["metric_key"].astype(str) == "target_pair")].copy()
    if tp.empty:
        return []

    outputs: list[Path] = []
    for src in sorted(tp["source_dataset"].unique().tolist()):
        src_df = tp[tp["source_dataset"] == src]
        corrs = [c for c in B3_CORRUPTIONS if (src_df["corruption"] == c).any() and src_df[src_df["corruption"] == c]["strength"].nunique() >= 2]
        if not corrs:
            continue
        eps_avail = sorted({float(e) for e in src_df["eps"].dropna().unique() if float(e) > 0.0})
        if not eps_avail:
            continue
        anchor_eps = 1.0 if any(abs(e - 1.0) <= 1e-9 for e in eps_avail) else eps_avail[len(eps_avail) // 2]
        e_df = src_df[np.isclose(src_df["eps"].astype(float), anchor_eps, atol=1e-9)]
        if e_df.empty:
            continue

        fig, axes = plt.subplots(1, len(corrs), figsize=(4.4 * len(corrs) + 0.6, 3.8), squeeze=False, sharey=True)
        legend_handles: dict[str, Any] = {}
        priv_methods = _ordered_methods([m for m in e_df["method"].astype(str).unique() if m not in ("clean_real", "corrupt_real")])
        for c_idx, corr in enumerate(corrs):
            ax = axes[0, c_idx]
            c_sub = e_df[e_df["corruption"] == corr]
            for method in priv_methods:
                m_df = c_sub[c_sub["method"].astype(str) == method]
                if m_df.empty:
                    continue
                qs = sorted(m_df["strength"].astype(float).unique())
                means, lows, highs = [], [], []
                for qv in qs:
                    mu, ci = _mean_ci95(m_df[np.isclose(m_df["strength"].astype(float), qv)]["value"].to_numpy(dtype=np.float64))
                    means.append(mu)
                    lows.append(max(0.0, mu - ci))
                    highs.append(mu + ci)
                color, ls, marker = _method_style(method)
                lbl = _METHOD_LABELS.get(method, method)
                line, = ax.plot(qs, means, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.7, label=lbl, zorder=3)
                if np.any(np.asarray(highs) > np.asarray(lows)):
                    ax.fill_between(qs, lows, highs, color=color, alpha=0.08, zorder=2)
                legend_handles.setdefault(lbl, line)
            corr_rows = c_sub[c_sub["method"].astype(str) == "corrupt_real"]
            if not corr_rows.empty:
                qs_c = sorted(corr_rows["strength"].astype(float).unique())
                ys_c = [float(corr_rows[np.isclose(corr_rows["strength"].astype(float), qv)]["value"].mean()) for qv in qs_c]
                lc, = ax.plot(qs_c, ys_c, color="#333333", linestyle="--", marker="None", linewidth=1.3, label="Corrupt Real", zorder=2)
                legend_handles.setdefault("Corrupt Real", lc)
            ax.set_xlabel("Corruption strength q", fontsize=9)
            if c_idx == 0:
                ax.set_ylabel("Target-Pair (A, B) TVD to Clean", fontsize=9)
            ax.set_title(f"{_CORR_LABELS.get(corr, corr)} (ε={anchor_eps:g})", fontsize=9.5)
            ax.grid(True, linestyle="--", alpha=0.35)

        sup = maybe_suptitle(fig, f"Repair Benefit vs. Corruption Strength q: {pretty_dataset_label(src)}", fontsize=11.0, y=0.99)
        extra: list[Any] = [sup] if sup is not None else []
        if legend_handles:
            leg = fig.legend(list(legend_handles.values()), list(legend_handles.keys()), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=min(4, len(legend_handles)), fontsize=8, frameon=True)
            extra.append(leg)
        fig.tight_layout(rect=(0.0, 0.17, 1.0, 0.92 if sup is not None else 0.98))
        outputs.extend(_save_fig(fig, out_dir, f"e7_{src}_benefit_vs_q", extra_artists=extra))
    return outputs


def plot_e7_downstream_auc(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
    classifier: str = "lr",
) -> list[Path]:
    """Plot clean-test downstream AUC vs epsilon across B3 corruptions and severities."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    clf_key = str(classifier).strip().lower()
    clf_disp = "LogReg" if clf_key == "lr" else "XGBoost" if clf_key == "xgb" else clf_key.upper()
    outputs: list[Path] = []
    for src in sorted(work["source_dataset"].unique().tolist()):
        outputs.extend(
            _plot_faceted_vs_eps(
                work,
                source_dataset=src,
                metric="auc",
                metric_key=clf_key,
                ylabel=f"Clean-Test AUC ({clf_disp}, higher better)",
                title=f"Data Quality Repair — Clean-Test AUC ({clf_disp})",
                stem=f"e7_{src}_auc_{clf_key}",
                out_dir=out_dir,
                use_log_y=False,
                show_clean_ref=True,
                show_corrupt_ref=True,
            )
        )
    return outputs


def plot_e7_cmi_vs_eps(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot empirical table_cmi vs epsilon across B3 corruptions and severities."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    outputs: list[Path] = []
    for src in sorted(work["source_dataset"].unique().tolist()):
        outputs.extend(
            _plot_faceted_vs_eps(
                work,
                source_dataset=src,
                metric="table_cmi",
                metric_key="dq_clean",
                ylabel="Table CMI (nats, lower better)",
                title="Data Quality Repair — Spurious Dependence Removal",
                stem=f"e7_{src}_table_cmi",
                out_dir=out_dir,
                use_log_y=True,
                show_clean_ref=True,
                show_corrupt_ref=True,
                cmi_floor_ref=True,
            )
        )
    return outputs


def generate_data_quality_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Read results/journal/e7.csv and structures/e7_*.json, and save PDF + PNG figures."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e7.csv"
    if not csv_path.is_file():
        return []
    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        return []

    meta_by_dataset = _load_e7_structures(res_dir / "structures")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "data_quality")

    outputs: list[Path] = []
    outputs.extend(
        plot_e7_tvd_to_clean(
            df, out_dir=fig_dir, meta_by_dataset=meta_by_dataset, datasets=datasets
        )
    )
    outputs.extend(
        plot_e7_target_pair_delta(
            df, out_dir=fig_dir, meta_by_dataset=meta_by_dataset, datasets=datasets
        )
    )
    outputs.extend(
        plot_e7_vs_strength(
            df, out_dir=fig_dir, meta_by_dataset=meta_by_dataset, datasets=datasets
        )
    )
    for clf in ("lr", "xgb"):
        if not df[(df["metric"] == "auc") & (df["metric_key"] == clf)].empty:
            outputs.extend(
                plot_e7_downstream_auc(
                    df,
                    out_dir=fig_dir,
                    meta_by_dataset=meta_by_dataset,
                    datasets=datasets,
                    classifier=clf,
                )
            )
    outputs.extend(
        plot_e7_cmi_vs_eps(
            df, out_dir=fig_dir, meta_by_dataset=meta_by_dataset, datasets=datasets
        )
    )
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E7 data-quality figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    args = parser.parse_args(argv)

    datasets = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets
        else None
    )
    paths = generate_data_quality_plots(
        args.results_dir, out_dir=args.out_dir, datasets=datasets
    )
    print(f"Generated {len(paths)} E7 data-quality plot files.")


if __name__ == "__main__":
    main()
