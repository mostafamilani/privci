"""E9 figures: runtime phase breakdowns, scaling vs d/|C|/k/N, and admission micro-benchmark."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style
from privci_j.plots.style import apply_pub_rc, log_mean_ci95, maybe_suptitle, save_fig as _save_fig

apply_pub_rc()

_PHASE_COLORS: dict[str, str] = {
    "admission": "#e45756",
    "init": "#72b7b2",
    "compress": "#bab0ac",
    "select": "#f58518",
    "measure": "#54a24b",
    "fit": "#4c78a8",
    "sample": "#b279a2",
}


def _set_log_int_xticks(
    ax: plt.Axes,
    vals: Sequence[int | float],
    *,
    base: int = 10,
) -> None:
    """Apply a log x-scale with explicit integer tick labels and clean minor ticks."""
    clean = sorted({int(v) for v in vals if int(v) > 0})
    ax.set_xscale("log", base=base)
    if clean:
        ax.set_xticks(clean)
        ax.set_xticklabels([f"{v}" for v in clean])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _ordered_methods(methods: Sequence[str]) -> list[str]:
    pref = [
        "privci_mst",
        "mst",
        "privci_aim",
        "aim",
        "privci_privbayes",
        "privbayes",
    ]
    rank = {m: i for i, m in enumerate(pref)}
    return sorted({str(m) for m in methods}, key=lambda m: (rank.get(m, 999), m))


def _enrich_scale_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Attach per-run_id dim_d, card_k, n_c, and privbayes_degree columns."""
    out = df.copy()
    for col, metric in (
        ("dim_d", "dim_d"),
        ("card_k", "card_k"),
        ("n_c", "n_constraints"),
        ("privbayes_degree", "privbayes_degree"),
    ):
        sub = out[out["metric"].astype(str) == metric]
        if not sub.empty:
            mapping = sub.groupby("run_id")["value"].first().to_dict()
            out[col] = out["run_id"].map(mapping)
        else:
            out[col] = np.nan
    return out


def plot_runtime_vs_dim(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot total runtime vs d (with PrivBayes k=2->1 transition annotation) and phase breakdown."""
    work = _enrich_scale_cols(df)
    if methods is not None:
        wanted = {str(m).strip().lower() for m in methods}
        work = work[work["method"].astype(str).str.lower().isin(wanted)]
    if work.empty:
        return []

    # Filter to dimension sweep slice (mode k, mode n_c, mode n_train)
    rt = work[work["metric"].astype(str) == "runtime_s"].copy()
    if rt.empty or rt["dim_d"].isna().all():
        return []
    rt["dim_d"] = rt["dim_d"].astype(int)
    rt["card_k"] = rt["card_k"].fillna(2).astype(int)
    rt["n_c"] = rt["n_c"].fillna(1).astype(int)

    anchor_k = int(rt["card_k"].mode().iloc[0])
    anchor_nc = int(rt["n_c"].mode().iloc[0])
    anchor_n = int(rt["n_train"].mode().iloc[0])
    dim_rt = rt[
        (rt["card_k"] == anchor_k)
        & (rt["n_c"] == anchor_nc)
        & (rt["n_train"] == anchor_n)
    ]
    if dim_rt.empty:
        dim_rt = rt

    tot = dim_rt[dim_rt["metric_key"].astype(str) == "total"]
    if tot.empty:
        return []

    outputs: list[Path] = []
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax0, ax1 = axes

    ordered = _ordered_methods(tot["method"].unique())
    ds_vals = sorted(tot["dim_d"].unique())

    for m in ordered:
        msub = tot[tot["method"].astype(str) == m]
        if msub.empty:
            continue
        color, ls, marker = _method_style(m)
        lbl_base = _METHOD_LABELS.get(m, m)

        # Split PrivBayes when privbayes_degree changes (e.g. k=2 -> k=1 at d>=50)
        is_pb = "privbayes" in m and "privbayes_degree" in msub.columns and msub["privbayes_degree"].notna().any()
        if is_pb:
            deg_groups = sorted(
                [(int(deg), msub[msub["privbayes_degree"].astype(int) == int(deg)]) for deg in msub["privbayes_degree"].dropna().unique()],
                key=lambda item: -item[0],
            )
        else:
            deg_groups = [(None, msub)]

        for g_idx, (deg_val, gsub) in enumerate(deg_groups):
            xs = sorted(gsub["dim_d"].unique())
            ys, lows, highs = [], [], []
            for x in xs:
                cen, lo, hi = log_mean_ci95(gsub[gsub["dim_d"] == x]["value"].to_numpy(dtype=float), floor=1e-4)
                ys.append(cen)
                lows.append(lo)
                highs.append(hi)
            x_arr = np.asarray(xs, dtype=float)
            y_arr = np.asarray(ys, dtype=float)
            use_ls = "--" if (deg_val is not None and deg_val == 1 and len(deg_groups) > 1) else ls
            use_mfc = "white" if (deg_val is not None and deg_val == 1 and len(deg_groups) > 1) else color
            lbl = (
                f"{lbl_base} (k=1)"
                if (deg_val is not None and deg_val == 1 and len(deg_groups) > 1)
                else lbl_base
            )
            ax0.plot(
                x_arr,
                y_arr,
                color=color,
                linestyle=use_ls,
                marker=marker,
                markerfacecolor=use_mfc,
                markeredgecolor=color,
                markersize=5,
                linewidth=1.8,
                label=lbl,
                zorder=3,
            )
            if np.any(np.asarray(highs) > np.asarray(lows)):
                ax0.fill_between(x_arr, lows, highs, color=color, alpha=0.14, zorder=2)

    # Annotate PrivBayes degree 2 -> 1 transition in bottom-right clear area
    pb_rows = tot[tot["method"].astype(str).str.contains("privbayes")].dropna(
        subset=["privbayes_degree"]
    )
    if not pb_rows.empty:
        deg_by_d = pb_rows.groupby("dim_d")["privbayes_degree"].first().to_dict()
        trans_ds = [d for d, deg in sorted(deg_by_d.items()) if int(deg) == 1]
        if trans_ds and any(int(deg) >= 2 for deg in deg_by_d.values()):
            d_trans = min(trans_ds)
            ax0.axvline(d_trans, color="#5b2c6f", linestyle="--", linewidth=1.2, alpha=0.8)
            ax0.text(
                d_trans * 0.93,
                0.06,
                f"PrivBayes k: 2 → 1 (d ≥ {d_trans})",
                transform=ax0.get_xaxis_transform(),
                color="#5b2c6f",
                fontsize=7.8,
                ha="right",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#d7bde2", "pad": 1.5},
                zorder=5,
            )

    ax0.set_yscale("log")
    _set_log_int_xticks(ax0, ds_vals, base=10)
    ax0.set_xlabel("Dimensionality d (log scale)")
    ax0.set_ylabel("Total Runtime (s, log scale)")
    ax0.set_title(f"End-to-End Runtime vs d (k={anchor_k}, N={anchor_n}, |C|={anchor_nc})")
    ax0.grid(True, which="both", linestyle=":", alpha=0.4)

    # Panel 2: Phase breakdown for structural methods at each d
    struct_methods = [m for m in ordered if m.startswith("privci_")] or ordered
    phases = ["admission", "init", "compress", "select", "measure", "fit", "sample"]
    short_names = {
        "privci_mst": "MST",
        "privci_aim": "AIM",
        "privci_privbayes": "PB",
    }
    bar_labels: list[str] = []
    bar_ds: list[int] = []
    bar_data: dict[str, list[float]] = {p: [] for p in phases}
    for d_val in ds_vals:
        for m in struct_methods:
            sub_dm = dim_rt[(dim_rt["dim_d"] == d_val) & (dim_rt["method"].astype(str) == m)]
            if sub_dm.empty:
                continue
            short_m = short_names.get(m, m.replace("privci_", "PCI-"))
            bar_labels.append(f"d={d_val}\n{short_m}")
            bar_ds.append(int(d_val))
            for p in phases:
                pval = sub_dm[sub_dm["metric_key"].astype(str) == p]["value"]
                bar_data[p].append(float(pval.mean()) if not pval.empty else 0.0)

    if bar_labels:
        x_pos = np.arange(len(bar_labels))
        totals = np.zeros(len(bar_labels), dtype=float)
        for p in phases:
            totals += np.asarray(bar_data[p], dtype=float)
        denom = np.where(totals > 0.0, totals, 1.0)
        bottom = np.zeros(len(bar_labels), dtype=float)
        for p in phases:
            raw_vals = np.asarray(bar_data[p], dtype=float)
            if np.all(raw_vals == 0.0):
                continue
            pct_vals = 100.0 * raw_vals / denom
            ax1.bar(
                x_pos,
                pct_vals,
                bottom=bottom,
                color=_PHASE_COLORS.get(p, "#999999"),
                edgecolor="#222222",
                linewidth=0.4,
                label=p,
                width=0.72,
            )
            bottom += pct_vals
        for idx_b, tot_s in enumerate(totals):
            lbl_s = f"{tot_s:.2f}s" if tot_s < 1.0 else (f"{tot_s:.1f}s" if tot_s < 10.0 else f"{tot_s:.0f}s")
            ax1.text(x_pos[idx_b], 101.5, lbl_s, ha="center", va="bottom", fontsize=7.0, color="#222222")
        for idx_b in range(1, len(bar_ds)):
            if bar_ds[idx_b] != bar_ds[idx_b - 1]:
                ax1.axvline(idx_b - 0.5, color="#888888", linestyle="--", linewidth=0.8, alpha=0.5)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(bar_labels, fontsize=7.2, rotation=35, ha="right")
        ax1.set_ylim(0.0, 114.0)
        ax1.set_ylabel("Share of Runtime (% — total annotated above)")
        ax1.set_title("Normalized Phase Breakdown Across d (PB = PrivBayes)")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.4)
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7.5, ncol=4, frameon=True)

    handles, labels = ax0.get_legend_handles_labels()
    extra: list[Any] = []
    if handles:
        leg = fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(4, len(labels)),
            frameon=True,
            fontsize=8,
        )
        extra.append(leg)
    title = maybe_suptitle(fig, "Scalability with Dimensionality d", y=0.98)
    if title is not None:
        extra.append(title)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.94 if title is not None else 0.99), w_pad=2.0)
    outputs.extend(_save_fig(fig, out_dir, "e9_runtime_vs_dim", extra_artists=extra))
    return outputs


def plot_runtime_vs_constraints_and_n(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot runtime scaling across |C|, cardinality k, and sample size N."""
    work = _enrich_scale_cols(df)
    if methods is not None:
        wanted = {str(m).strip().lower() for m in methods}
        work = work[work["method"].astype(str).str.lower().isin(wanted)]
    tot = work[(work["metric"].astype(str) == "runtime_s") & (work["metric_key"].astype(str) == "total")].copy()
    if tot.empty:
        return []

    tot["dim_d"] = tot["dim_d"].fillna(20).astype(int)
    tot["card_k"] = tot["card_k"].fillna(2).astype(int)
    tot["n_c"] = tot["n_c"].fillna(1).astype(int)
    anchor_d = int(tot["dim_d"].mode().iloc[0])
    anchor_k = int(tot["card_k"].mode().iloc[0])
    anchor_nc = int(tot["n_c"].mode().iloc[0])
    anchor_n = int(tot["n_train"].mode().iloc[0])

    # For card_k sweep, hold dim_d fixed: prefer anchor_d if >= 2 card_k values exist there,
    # otherwise pick the dim_d (at anchor_nc, anchor_n) with the most card_k levels (e.g. d=10).
    base_kn = tot[(tot["n_c"] == anchor_nc) & (tot["n_train"] == anchor_n)]
    if base_kn[base_kn["dim_d"] == anchor_d]["card_k"].nunique() >= 2:
        card_anchor_d = anchor_d
    elif not base_kn.empty:
        k_counts = base_kn.groupby("dim_d")["card_k"].nunique()
        card_anchor_d = int(k_counts.idxmax())
    else:
        card_anchor_d = anchor_d

    slices = [
        ("n_c", "Number of CI constraints |C|", tot[(tot["dim_d"] == anchor_d) & (tot["card_k"] == anchor_k) & (tot["n_train"] == anchor_n)]),
        ("card_k", f"Domain cardinality k (d={card_anchor_d}, log₂ scale)", tot[(tot["dim_d"] == card_anchor_d) & (tot["n_c"] == anchor_nc) & (tot["n_train"] == anchor_n)]),
        ("n_train", "Sample size N (log scale)", tot[(tot["dim_d"] == anchor_d) & (tot["card_k"] == anchor_k) & (tot["n_c"] == anchor_nc)]),
    ]
    active = [(col, xlabel, sub) for col, xlabel, sub in slices if sub[col].nunique() >= 2]
    if not active:
        return []

    fig, axes = plt.subplots(1, len(active), figsize=(5.1 * len(active), 4.3), squeeze=False)
    ordered = _ordered_methods(tot["method"].unique())

    for ax, (col, xlabel, sub) in zip(axes[0], active):
        for m in ordered:
            msub = sub[sub["method"].astype(str) == m]
            if msub.empty:
                continue
            xs = sorted(msub[col].unique())
            ys, cis = [], []
            for x in xs:
                mu, hw = _mean_ci95(msub[msub[col] == x]["value"].to_numpy(dtype=float))
                ys.append(max(1e-4, mu))
                cis.append(hw)
            color, ls, marker = _method_style(m)
            x_arr = np.asarray(xs, dtype=float)
            y_arr = np.asarray(ys, dtype=float)
            c_arr = np.asarray(cis, dtype=float)
            ax.plot(
                x_arr,
                y_arr,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=5,
                linewidth=1.8,
                label=_METHOD_LABELS.get(m, m),
                zorder=3,
            )
            if np.any(c_arr > 0):
                ax.fill_between(
                    x_arr,
                    np.maximum(1e-4, y_arr - c_arr),
                    y_arr + c_arr,
                    color=color,
                    alpha=0.14,
                    zorder=2,
                )
        ax.set_yscale("log")
        if col == "n_train":
            ax.set_xscale("log")
        elif col == "card_k":
            _set_log_int_xticks(ax, sorted(sub["card_k"].unique()), base=2)
        elif col == "n_c":
            nc_vals = sorted(sub["n_c"].unique())
            ax.set_xticks(nc_vals)
            ax.set_xticklabels([f"{int(v)}" for v in nc_vals])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Total Runtime (s, log scale)")
        ax.grid(True, which="both", linestyle=":", alpha=0.4)

    handles, labels = axes[0][0].get_legend_handles_labels()
    extra: list[Any] = []
    if handles:
        leg = fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(3, len(labels)),
            frameon=True,
            fontsize=8,
        )
        extra.append(leg)
    title = maybe_suptitle(fig, "Runtime Scaling vs. |C|, Cardinality k, and Sample Size N", y=0.98)
    if title is not None:
        extra.append(title)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.93 if title is not None else 0.99), w_pad=2.4)
    return list(_save_fig(fig, out_dir, "e9_runtime_scaling", extra_artists=extra))


def plot_admission_microbench(
    micro_df: pd.DataFrame,
    *,
    out_dir: Path,
) -> list[Path]:
    """Plot standalone MultiSepIndex.admits vs DSepIndex.admits latency on a shared log y-axis."""
    if micro_df.empty:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True)
    ax0, ax1 = axes

    nc_vals = sorted(micro_df["n_constraints"].unique())
    cmap = plt.get_cmap("tab10")
    legend_handles: list[Any] = []
    for idx_nc, nc in enumerate(nc_vals):
        sub = micro_df[micro_df["n_constraints"] == nc].sort_values("d")
        col = cmap(idx_nc % 10)
        l0, = ax0.plot(
            sub["d"],
            sub["multi_sep_us_per_call"],
            color=col,
            marker="o",
            linestyle="-",
            linewidth=1.9,
            label=f"|C| = {nc}",
        )
        ax1.plot(
            sub["d"],
            sub["dsep_us_per_call"],
            color=col,
            marker="s",
            linestyle="--",
            linewidth=1.9,
            label=f"|C| = {nc}",
        )
        legend_handles.append(l0)

    d_ticks = sorted(micro_df["d"].unique())
    has_legacy = (
        "legacy_path_us_per_call" in micro_df.columns
        and micro_df["legacy_path_us_per_call"].dropna().notna().any()
    )
    if has_legacy:
        leg_sub = micro_df[
            (micro_df["n_constraints"] == nc_vals[0])
            & micro_df["legacy_path_us_per_call"].notna()
        ].sort_values("d")
        if not leg_sub.empty:
            l_leg, = ax0.plot(
                leg_sub["d"],
                leg_sub["legacy_path_us_per_call"],
                color="#d62728",
                marker="X",
                linestyle="--",
                linewidth=2.0,
                markersize=6.0,
                label=f"Legacy path-enum (|C|={nc_vals[0]})",
                zorder=5,
            )
            legend_handles.append(l_leg)
            if "legacy_over_sep_ratio" in leg_sub.columns:
                max_row = leg_sub.sort_values("d").iloc[-1]
                ax0.text(
                    0.04,
                    0.93,
                    f"SepIndex is ~{float(max_row['legacy_over_sep_ratio']):.0f}× faster\nthan path enum at d={int(max_row['d'])}",
                    transform=ax0.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8.0,
                    color="#922b21",
                    bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "#f5b7b1", "pad": 2.0},
                )

    for ax, title_s in (
        (ax0, r"Undirected Admission (Union-Find: $O(|C|\cdot|\mathrm{scope}|\cdot\alpha)$)"),
        (ax1, "Directed Admission (DSepIndex / NetworkX DAG)"),
    ):
        ax.set_yscale("log")
        _set_log_int_xticks(ax, d_ticks, base=10)
        ax.set_xlabel("Dimensionality d (log scale)")
        ax.set_title(title_s)
        ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax0.set_ylabel("Latency per admits() call (µs, shared log scale)")

    extra_mb: list[Any] = []
    title = maybe_suptitle(fig, "Standalone Admission-Test Micro-Benchmark (Shared Scale)", y=0.98)
    if title is not None:
        extra_mb.append(title)
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(5, len(legend_handles)),
        fontsize=8.2,
        frameon=True,
    )
    extra_mb.append(leg)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.93 if title is not None else 0.98), w_pad=2.2)
    return list(_save_fig(fig, out_dir, "e9_admission_microbench", extra_artists=extra_mb))


def plot_aim_rejections_and_memory(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot structural rejected candidate counts and admission overhead fraction across d."""
    work = _enrich_scale_cols(df)
    if methods is not None:
        wanted = {str(m).strip().lower() for m in methods}
        work = work[work["method"].astype(str).str.lower().isin(wanted)]
    sub_frac = work[work["metric"].astype(str) == "admission_overhead_frac"].copy()
    sub_rej = work[work["metric"].astype(str) == "n_rejected_total"].copy()
    if sub_frac.empty and sub_rej.empty:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax0, ax1 = axes

    if not sub_frac.empty:
        sub_frac["dim_d"] = sub_frac["dim_d"].fillna(20).astype(int)
        sub_frac["card_k"] = sub_frac["card_k"].fillna(2).astype(int)
        sub_frac["n_c"] = sub_frac["n_c"].fillna(1).astype(int)
        ak = int(sub_frac["card_k"].mode().iloc[0])
        anc = int(sub_frac["n_c"].mode().iloc[0])
        an = int(sub_frac["n_train"].mode().iloc[0])
        anc_frac = sub_frac[
            (sub_frac["card_k"] == ak)
            & (sub_frac["n_c"] == anc)
            & (sub_frac["n_train"] == an)
        ]
        if not anc_frac.empty:
            sub_frac = anc_frac
        struct = [m for m in _ordered_methods(sub_frac["method"].unique()) if m.startswith("privci_")]
        pos_pcts = 100.0 * sub_frac["value"].to_numpy(dtype=float)
        pos_pcts = pos_pcts[np.isfinite(pos_pcts) & (pos_pcts > 0.0)]
        y_floor_pct = max(1e-4, min(1e-3, 0.5 * float(np.min(pos_pcts)))) if pos_pcts.size else 1e-4
        for m in struct:
            msub = sub_frac[sub_frac["method"].astype(str) == m]
            xs = sorted(msub["dim_d"].unique())
            ys, lows, highs = [], [], []
            for x in xs:
                vals = 100.0 * msub[msub["dim_d"] == x]["value"].to_numpy(dtype=float)
                cen, lo, hi = log_mean_ci95(vals, floor=y_floor_pct)
                ys.append(cen)
                lows.append(lo)
                highs.append(hi)
            color, ls, marker = _method_style(m)
            x_arr = np.asarray(xs, dtype=float)
            y_arr = np.asarray(ys, dtype=float)
            ax0.plot(x_arr, y_arr, color=color, linestyle=ls, marker=marker, linewidth=1.8, label=_METHOD_LABELS.get(m, m), zorder=3)
            if np.any(np.asarray(highs) > np.asarray(lows)):
                ax0.fill_between(x_arr, lows, highs, color=color, alpha=0.14, zorder=2)
        ax0.set_yscale("log")
        ax0.set_ylim(y_floor_pct, 120.0)
        _set_log_int_xticks(ax0, sorted(sub_frac["dim_d"].unique()), base=10)
        ax0.set_xlabel("Dimensionality d (log scale)")
        ax0.set_ylabel("Admission Time (% of Total Runtime, log)")
        ax0.set_title("Admission Overhead Fraction vs. d")
        ax0.grid(True, which="both", linestyle=":", alpha=0.45)
        ax0.legend(loc="best", fontsize=8, frameon=True)

    if not sub_rej.empty:
        sub_rej["dim_d"] = sub_rej["dim_d"].fillna(20).astype(int)
        sub_rej["card_k"] = sub_rej["card_k"].fillna(2).astype(int)
        sub_rej["n_c"] = sub_rej["n_c"].fillna(1).astype(int)
        rk = int(sub_rej["card_k"].mode().iloc[0])
        rnc = int(sub_rej["n_c"].mode().iloc[0])
        rn = int(sub_rej["n_train"].mode().iloc[0])
        anc_rej = sub_rej[
            (sub_rej["card_k"] == rk)
            & (sub_rej["n_c"] == rnc)
            & (sub_rej["n_train"] == rn)
        ]
        if not anc_rej.empty:
            sub_rej = anc_rej
        struct_rej = [m for m in _ordered_methods(sub_rej["method"].unique()) if m.startswith("privci_")]
        if not struct_rej:
            struct_rej = _ordered_methods(sub_rej["method"].unique())
        all_pos_ys: list[float] = []
        for m in struct_rej:
            msub = sub_rej[sub_rej["method"].astype(str) == m]
            xs = sorted(msub["dim_d"].unique())
            ys, cis = [], []
            for x in xs:
                mu, hw = _mean_ci95(msub[msub["dim_d"] == x]["value"].to_numpy(dtype=float))
                ys.append(mu)
                cis.append(hw)
                if mu > 0:
                    all_pos_ys.append(mu)
            color, ls, marker = _method_style(m)
            x_arr = np.asarray(xs, dtype=float)
            y_arr = np.asarray(ys, dtype=float)
            c_arr = np.asarray(cis, dtype=float)
            ax1.plot(x_arr, y_arr, color=color, linestyle=ls, marker=marker, linewidth=1.8, label=_METHOD_LABELS.get(m, m), zorder=3)
            if np.any(c_arr > 0):
                ax1.fill_between(x_arr, np.maximum(0.0, y_arr - c_arr), y_arr + c_arr, color=color, alpha=0.14, zorder=2)
        if all_pos_ys and (max(all_pos_ys) / max(min(all_pos_ys), 1e-9)) > 10.0:
            ax1.set_yscale("symlog", linthresh=1.0)
        _set_log_int_xticks(ax1, sorted(sub_rej["dim_d"].unique()), base=10)
        ax1.set_xlabel("Dimensionality d (log scale)")
        ax1.set_ylabel("Total Rejected Candidates")
        ax1.set_title("Structural Candidate Rejections vs d")
        ax1.grid(True, which="both", linestyle=":", alpha=0.45)
        ax1.legend(loc="best", fontsize=8, frameon=True)

    extra_oh: list[Any] = []
    title = maybe_suptitle(fig, "Admission Overhead & Candidate Rejections vs. Dimensionality", y=0.98)
    if title is not None:
        extra_oh.append(title)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93 if title is not None else 0.99), w_pad=2.2)
    return list(_save_fig(fig, out_dir, "e9_admission_overhead", extra_artists=extra_oh))


def generate_runtime_plots(
    results_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Generate all E9 Scalability PDF and PNG figures from e9.csv and e9_admission_microbench.csv."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e9.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E9 results CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "runtime")

    outputs: list[Path] = []
    outputs.extend(plot_runtime_vs_dim(df, out_dir=fig_dir, methods=methods))
    outputs.extend(plot_runtime_vs_constraints_and_n(df, out_dir=fig_dir, methods=methods))
    outputs.extend(plot_aim_rejections_and_memory(df, out_dir=fig_dir, methods=methods))

    micro_path = res_dir / "e9_admission_microbench.csv"
    if micro_path.is_file():
        micro_df = pd.read_csv(micro_path, encoding="utf-8")
        outputs.extend(plot_admission_microbench(micro_df, out_dir=fig_dir))

    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E9 Scalability figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    args = parser.parse_args(argv)

    ms = [s.strip() for s in args.methods.split(",") if s.strip()] if args.methods else None
    outputs = generate_runtime_plots(
        args.results_dir, out_dir=args.out_dir, methods=ms
    )
    print(f"Generated {len(outputs)} E9 plot files.")


if __name__ == "__main__":
    main()
