"""E3 figures: boxplots by epsilon, Pareto trajectories, and rho*N^2 crossover lines."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import colorsys
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style
from privci_j.plots.style import (
    apply_pub_rc,
    method_family as _style_method_family,
    pretty_dataset_label,
    pretty_metric_label,
    save_fig as _save_fig,
)

apply_pub_rc()


def _ordered_methods(methods: Sequence[str]) -> list[str]:
    order_pref = [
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
    ]
    rank = {m: i for i, m in enumerate(order_pref)}
    return sorted({str(m) for m in methods}, key=lambda m: (rank.get(m, 999), m))


_VARIANT_BOX_COLORS: dict[str, str] = {
    # MST family (greens: dark -> light)
    "privci_mst": "#145a32",
    "mst+repair": "#2e8b57",
    "mst+decouple": "#73c284",
    "mst": "#bce6c2",
    # AIM family (blues: dark -> light)
    "privci_aim": "#1b4f72",
    "aim+repair": "#2e86c1",
    "aim+decouple": "#74b5e2",
    "aim": "#c2dff4",
    # PrivBayes family (purples: dark -> light)
    "privci_privbayes": "#5b2c6f",
    "privbayes+repair": "#9b59b6",
    "privbayes+decouple": "#c69ad8",
    "privbayes": "#e4d0ee",
    # Baselines
    "privcir": "#d94848",
    "prefair_g": "#e67e22",
}


def _method_family(method: str) -> str:
    m = str(method).strip().lower()
    if "mst" in m:
        return "mst"
    if "aim" in m:
        return "aim"
    if "privbayes" in m:
        return "privbayes"
    return "other"


def _variant_box_style(method: str) -> tuple[Any, float, str]:
    """Return distinct solid shade per variant within each family."""
    m = str(method).strip().lower()
    if m in _VARIANT_BOX_COLORS:
        return _VARIANT_BOX_COLORS[m], 0.95, ""
    base_color, _, _ = _method_style(m)
    return base_color, 0.95, ""


def _shade_by_eps(base_color: str, rank: int, total: int) -> tuple[float, float, float]:
    rgb = mcolors.to_rgb(base_color)
    h, _, _ = colorsys.rgb_to_hls(*rgb)
    t = 1.0 if total <= 1 else float(rank) / float(total - 1)
    light = 0.80 - 0.38 * t
    sat = min(1.0, 0.45 + 0.50 * t)
    return colorsys.hls_to_rgb(h, max(0.0, min(1.0, light)), max(0.0, min(1.0, sat)))


def _filter_df(
    df: pd.DataFrame,
    datasets: Sequence[str] | None,
    methods: Sequence[str] | None,
) -> pd.DataFrame:
    out = df.copy()
    if datasets is not None:
        wanted_ds = {str(d).strip().lower() for d in datasets}
        out = out[out["dataset"].astype(str).str.lower().isin(wanted_ds)]
    if methods is not None:
        wanted_m = {str(m).strip().lower() for m in methods}
        out = out[out["method"].astype(str).str.lower().isin(wanted_m)]
    return out


def plot_e3_boxplots(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot per-dataset boxplots by epsilon, faceted by synthesizer family."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    fam_titles = {
        "mst": "MST Family (+ PreFair-G / PrivCIR)",
        "aim": "AIM Family",
        "privbayes": "PrivBayes Family",
        "other": "Other Baselines",
    }

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        max_nf = float(ds_df["n_frac"].astype(float).max())
        ds_df = ds_df[ds_df["n_frac"].astype(float) == max_nf]
        primary_c = str(ds_df["constraint_set"].iloc[0])
        ds_pretty = pretty_dataset_label(ds)

        cmi_floor_val: float | None = None
        floor_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        if not floor_df.empty:
            cmi_floor_val = max(1e-12, float(floor_df["value"].mean()))

        metric_specs = [
            ("table_cmi", primary_c, "Table CMI (nats)", "table_cmi", True),
            ("tvd_k", "2", "2-way TVD to Train", "tvd_2", False),
            ("tvd_to_opt", "2", "2-way TVD to OptRepair", "tvd_to_opt_2", False),
            ("auc", "lr", "AUC (LogReg)", "auc_lr", False),
            ("auc", "xgb", "AUC (XGBoost)", "auc_xgb", False),
            ("dp_gap", "lr", "DP Gap (LogReg)", "dp_gap_lr", False),
            ("eo_gap", "lr", "EO Gap (LogReg)", "eo_gap_lr", False),
        ]

        for metric, m_key, ylabel, stem_m, use_log in metric_specs:
            sub = ds_df[
                (ds_df["metric"].astype(str) == metric)
                & (ds_df["metric_key"].astype(str) == m_key)
            ]
            if sub.empty:
                continue

            eps_vals = sorted(sub["eps"].astype(float).unique())
            meth_list = _ordered_methods(sub["method"].astype(str).unique())
            if not eps_vals or not meth_list:
                continue

            # Assign methods to panels cleanly (attach PreFair-G & PrivCIR to MST panel if present)
            panels_methods: list[tuple[str, list[str]]] = []
            has_mst = any(_method_family(m) == "mst" for m in meth_list)
            for fam in ("mst", "aim", "privbayes"):
                f_ms = [m for m in meth_list if _method_family(m) == fam]
                if fam == "mst" and has_mst:
                    f_ms.extend(m for m in meth_list if m in ("prefair_g", "privcir"))
                if f_ms:
                    panels_methods.append((fam, f_ms))
            if not has_mst:
                other_ms = [m for m in meth_list if _method_family(m) == "other"]
                if other_ms:
                    panels_methods.append(("other", other_ms))
            if not panels_methods:
                continue

            n_panels = len(panels_methods)
            panel_w = max(4.2, 0.95 * len(eps_vals) + 2.2)
            fig, axes = plt.subplots(
                1,
                n_panels,
                figsize=(min(16.5, panel_w * n_panels), 4.6),
                sharey=True,
                squeeze=False,
            )
            flat_axes = axes.ravel()
            x_centers = np.arange(len(eps_vals), dtype=np.float64)
            handle_by_method: dict[str, Any] = {}

            for p_idx, (fam, p_methods) in enumerate(panels_methods):
                ax = flat_axes[p_idx]
                n_pm = len(p_methods)
                group_w = 0.78
                step = group_w / max(1, n_pm)
                offsets = (np.arange(n_pm, dtype=np.float64) - (n_pm - 1) / 2.0) * step
                box_w = step * 0.84

                for e_idx, xc in enumerate(x_centers):
                    if e_idx % 2 == 1:
                        ax.axvspan(xc - 0.5, xc + 0.5, facecolor="#f1f4f8", edgecolor="none", zorder=0)
                for e_idx in range(len(eps_vals) - 1):
                    ax.axvline(
                        e_idx + 0.5,
                        color="#95a5a6",
                        linestyle="--",
                        linewidth=0.9,
                        alpha=0.75,
                        zorder=1,
                    )

                for m_idx, method in enumerate(p_methods):
                    face_col, box_alpha, hatch_pat = _variant_box_style(method)
                    offset = float(offsets[m_idx])
                    positions, data_groups = [], []
                    for e_idx, eps_v in enumerate(eps_vals):
                        vals = sub[
                            (sub["eps"].astype(float) == eps_v)
                            & (sub["method"].astype(str) == method)
                        ]["value"].to_numpy(dtype=np.float64)
                        if use_log:
                            vals = np.clip(vals, 1e-12, None)
                        if vals.size > 0:
                            positions.append(x_centers[e_idx] + offset)
                            data_groups.append(vals)
                    if not data_groups:
                        continue
                    bp = ax.boxplot(
                        data_groups,
                        positions=positions,
                        widths=box_w,
                        patch_artist=True,
                        showfliers=False,
                        manage_ticks=False,
                    )
                    for patch in bp["boxes"]:
                        patch.set_facecolor(face_col)
                        patch.set_edgecolor("#222222")
                        patch.set_alpha(box_alpha)
                        patch.set_linewidth(0.75)
                        if hatch_pat:
                            patch.set_hatch(hatch_pat)
                    for elem in ("medians", "whiskers", "caps"):
                        for line in bp[elem]:
                            line.set_color("#1a1a1a")
                            line.set_linewidth(0.9)
                    if bp["boxes"]:
                        bp["boxes"][0].set_label(_METHOD_LABELS.get(method, method))
                        handle_by_method[method] = bp["boxes"][0]

                if use_log:
                    ax.set_yscale("log")
                ax.set_xticks(x_centers)
                ax.set_xticklabels([f"{e:g}" for e in eps_vals], fontsize=8.8)
                ax.set_xlim(-0.52, len(eps_vals) - 0.48)
                ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=9.5)
                ax.set_title(fam_titles.get(fam, fam), fontsize=10)
                if p_idx == 0:
                    ax.set_ylabel(ylabel, fontsize=9.5)
                ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)

            if metric == "table_cmi" and cmi_floor_val is not None and cmi_floor_val > 0.0:
                flat_axes[0].relim()
                flat_axes[0].autoscale_view()
                y_lo, y_hi = flat_axes[0].get_ylim()
                new_lo = min(y_lo, cmi_floor_val * 0.65)
                new_hi = max(y_hi, cmi_floor_val * 1.45)
                for ax in flat_axes:
                    ax.set_ylim(new_lo, new_hi)
                    ax.axhspan(new_lo, cmi_floor_val, facecolor="#e8f5e9", alpha=0.45, zorder=0)
                    ax.axhline(
                        cmi_floor_val,
                        color="#2c3e50",
                        linestyle="--",
                        linewidth=1.1,
                        alpha=0.85,
                        zorder=2,
                    )
                flat_axes[-1].text(
                    0.98,
                    cmi_floor_val,
                    f" Floor ({cmi_floor_val:.2e})",
                    transform=flat_axes[-1].get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=7.2,
                    color="#2c3e50",
                    bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
                    zorder=5,
                )

            sup = fig.suptitle(f"{ds_pretty}: {ylabel} by Privacy Budget", fontsize=11.5, y=0.99)
            extra: list[Any] = [sup]
            family_cols: list[list[Any]] = []
            for fam in ("mst", "aim", "privbayes", "other"):
                col_items = [handle_by_method[m] for m in meth_list if m in handle_by_method and _method_family(m) == fam]
                if col_items:
                    family_cols.append(col_items)
            if family_cols:
                max_rows = max(len(c) for c in family_cols)
                aligned_handles: list[Any] = []
                for col_items in family_cols:
                    aligned_handles.extend(col_items)
                    for _ in range(max_rows - len(col_items)):
                        aligned_handles.append(
                            Patch(facecolor="none", edgecolor="none", alpha=0.0, label=" ")
                        )
                leg = fig.legend(
                    handles=aligned_handles,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 0.0),
                    ncol=len(family_cols),
                    fontsize=7.5,
                    frameon=True,
                )
                extra.append(leg)
                fig.tight_layout(rect=(0.0, 0.16, 1.0, 0.94))
            else:
                fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
            pdf_p, png_p = _save_fig(
                fig, out_dir, f"e3_{ds}_boxplot_{stem_m}", extra_artists=extra
            )
            outputs.extend([pdf_p, png_p])

    return outputs


def plot_e3_pareto(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot per-dataset Pareto trajectories of table_cmi vs tvd_2 and auc."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        max_nf = float(ds_df["n_frac"].astype(float).max())
        ds_df = ds_df[ds_df["n_frac"].astype(float) == max_nf]
        primary_c = str(ds_df["constraint_set"].iloc[0])

        cmi_df = ds_df[
            (ds_df["metric"].astype(str) == "table_cmi")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ][["run_id", "method", "eps", "value"]].rename(columns={"value": "table_cmi"})

        ds_pretty = pretty_dataset_label(ds)
        floor_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        floor_sim_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor_sim")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        cmi_floor_val = float(floor_df["value"].mean()) if not floor_df.empty else None
        cmi_floor_sim_val = float(floor_sim_df["value"].mean()) if not floor_sim_df.empty else None

        y_specs = [
            ("tvd_k", "2", "2-way TVD to Train (lower better)", "tvd2"),
            ("auc", "lr", "AUC (LogReg, higher better)", "auc_lr"),
            ("auc", "xgb", "AUC (XGBoost, higher better)", "auc_xgb"),
        ]
        for y_metric, y_key, y_label, stem_y in y_specs:
            y_df = ds_df[
                (ds_df["metric"].astype(str) == y_metric)
                & (ds_df["metric_key"].astype(str) == y_key)
            ][["run_id", "value"]].rename(columns={"value": "y_val"})
            merged = cmi_df.merge(y_df, on="run_id", how="inner")
            if merged.empty:
                continue

            agg = (
                merged.groupby(["method", "eps"], as_index=False)[["table_cmi", "y_val"]]
                .mean()
                .sort_values(["method", "eps"])
            )
            eps_sorted = sorted(agg["eps"].astype(float).unique())
            eps_rank = {e: i for i, e in enumerate(eps_sorted)}
            meth_list = _ordered_methods(agg["method"].astype(str).unique())

            fig, ax = plt.subplots(figsize=(7.0, 5.0))
            annot_offsets = [(5, 3), (5, -8), (-12, 4), (-12, -8)]
            legend_handles: list[Any] = []
            for m_idx, method in enumerate(meth_list):
                mdf = agg[agg["method"].astype(str) == method].sort_values("eps")
                if mdf.empty:
                    continue
                color, ls, marker = _method_style(method)
                xs = np.clip(mdf["table_cmi"].to_numpy(dtype=np.float64), 1e-12, None)
                ys = mdf["y_val"].to_numpy(dtype=np.float64)
                lbl = _METHOD_LABELS.get(method, method)
                ax.plot(
                    xs,
                    ys,
                    color=color,
                    linestyle=ls,
                    linewidth=1.6,
                    alpha=0.88,
                    zorder=2,
                )
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=color,
                        linestyle=ls,
                        marker=marker,
                        markersize=5.5,
                        linewidth=1.6,
                        label=lbl,
                    )
                )
                dx, dy = annot_offsets[m_idx % len(annot_offsets)]
                eps_arr = mdf["eps"].astype(float).to_numpy()
                for pt_i, (x_v, y_v, eps_v) in enumerate(zip(xs, ys, eps_arr)):
                    pt_col = _shade_by_eps(color, eps_rank[eps_v], len(eps_sorted))
                    sz = 28 + 26 * (eps_rank[eps_v] / max(1, len(eps_sorted) - 1))
                    scatter_kwargs: dict[str, Any] = {
                        "s": sz,
                        "color": pt_col,
                        "marker": marker,
                        "linewidth": 0.85,
                        "zorder": 3,
                    }
                    if marker not in ("x", "+", "|", "_"):
                        scatter_kwargs["edgecolor"] = color
                    ax.scatter(x_v, y_v, **scatter_kwargs)
                    if pt_i == 0 or pt_i == len(eps_arr) - 1:
                        ax.annotate(
                            f"{eps_v:g}",
                            (x_v, y_v),
                            textcoords="offset points",
                            xytext=(dx, dy),
                            fontsize=6.6,
                            color="#222222",
                        )

            ax.set_xscale("log")
            active_floor = cmi_floor_sim_val if (cmi_floor_sim_val is not None and cmi_floor_sim_val > 0.0) else cmi_floor_val
            if cmi_floor_val is not None and cmi_floor_val > 0.0:
                ax.relim()
                ax.autoscale_view()
                x_lo, x_hi = ax.get_xlim()
                ax.set_xlim(min(x_lo, cmi_floor_val * 0.45), max(x_hi, cmi_floor_val * 1.5))
                if active_floor is not None:
                    ax.axvspan(
                        ax.get_xlim()[0],
                        active_floor,
                        facecolor="#edf7ed",
                        alpha=0.45,
                        zorder=0,
                    )
                l_asym = ax.axvline(
                    cmi_floor_val,
                    color="#555555",
                    linestyle="--",
                    linewidth=1.15,
                    alpha=0.75,
                    label=f"Asymptotic floor ({cmi_floor_val:.2e})",
                    zorder=1,
                )
                legend_handles.append(l_asym)
            if cmi_floor_sim_val is not None and cmi_floor_sim_val > 0.0:
                l_sim = ax.axvline(
                    cmi_floor_sim_val,
                    color="#2e7d32",
                    linestyle="-.",
                    linewidth=1.15,
                    alpha=0.75,
                    label=f"Simulated floor ({cmi_floor_sim_val:.2e})",
                    zorder=1,
                )
                legend_handles.append(l_sim)

            ax.margins(y=0.10)
            direction_arrow = "↙ Better (low CMI + low TVD)" if y_metric == "tvd_k" else "↖ Better (low CMI + high AUC)"
            ax.set_xlabel("Table CMI (nats, log scale)", fontsize=10)
            ax.set_ylabel(y_label, fontsize=10)
            ax.set_title(
                f"{ds_pretty}: Fairness–Utility Pareto ({pretty_metric_label(y_metric, y_key)})\n{direction_arrow}  |  Labels show endpoint $\\varepsilon$",
                fontsize=10.5,
            )
            ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)

            leg = ax.legend(
                handles=legend_handles,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                fontsize=7.5,
                frameon=True,
            )
            fig.tight_layout()
            pdf_p, png_p = _save_fig(
                fig, out_dir, f"e3_{ds}_pareto_{stem_y}", extra_artists=[leg]
            )
            outputs.extend([pdf_p, png_p])

    return outputs


def plot_e3_rho_n2(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot per-dataset lines vs rho * N^2 faceted by synthesizer family with 95% CIs."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    fam_titles = {
        "mst": "MST Family (+ PreFair-G / PrivCIR)",
        "aim": "AIM Family",
        "privbayes": "PrivBayes Family",
        "other": "Other Baselines",
    }

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds].copy()
        ds_df["rho_n2"] = ds_df["rho"].astype(float) * (ds_df["n_train"].astype(float) ** 2)
        ds_pretty = pretty_dataset_label(ds)

        metric_specs = [
            ("tvd_to_opt", "2", "2-way TVD to OptRepair", "tvd_to_opt_2"),
            ("tvd_k", "2", "2-way TVD to Train", "tvd_2"),
            ("auc", "lr", "AUC (LogReg)", "auc_lr"),
        ]
        for metric, m_key, ylabel, stem_m in metric_specs:
            sub = ds_df[
                (ds_df["metric"].astype(str) == metric)
                & (ds_df["metric_key"].astype(str) == m_key)
            ]
            if sub.empty:
                continue

            meth_list = _ordered_methods(sub["method"].astype(str).unique())
            panels_methods: list[tuple[str, list[str]]] = []
            has_mst = any(_method_family(m) == "mst" for m in meth_list)
            for fam in ("mst", "aim", "privbayes"):
                f_ms = [m for m in meth_list if _method_family(m) == fam]
                if fam == "mst" and has_mst:
                    f_ms.extend(m for m in meth_list if m in ("prefair_g", "privcir"))
                if f_ms:
                    panels_methods.append((fam, f_ms))
            if not has_mst:
                other_ms = [m for m in meth_list if _method_family(m) == "other"]
                if other_ms:
                    panels_methods.append(("other", other_ms))
            if not panels_methods:
                continue

            fig, axes = plt.subplots(
                1,
                len(panels_methods),
                figsize=(max(5.8, 4.4 * len(panels_methods)), 4.4),
                sharey=True,
                squeeze=False,
            )
            flat_axes = axes.ravel()
            handle_map: dict[str, Any] = {}

            for p_idx, (fam, p_methods) in enumerate(panels_methods):
                ax = flat_axes[p_idx]
                for method in p_methods:
                    msub = sub[sub["method"].astype(str) == method]
                    pts: list[tuple[float, float, float, float]] = []
                    for _, grp in msub.groupby(["eps", "n_frac"], sort=True):
                        x_v = float(grp["rho_n2"].mean())
                        vals = grp["value"].to_numpy(dtype=np.float64)
                        m_v, ci = _mean_ci95(vals)
                        pts.append((x_v, m_v, max(0.0, m_v - ci), m_v + ci))
                    if not pts:
                        continue
                    pts.sort(key=lambda t: t[0])
                    xs = [p[0] for p in pts]
                    means = [p[1] for p in pts]
                    lows = [p[2] for p in pts]
                    highs = [p[3] for p in pts]

                    color, ls, marker = _method_style(method)
                    x_arr = np.asarray(xs, dtype=np.float64)
                    y_arr = np.asarray(means, dtype=np.float64)
                    lbl = _METHOD_LABELS.get(method, method)
                    line, = ax.plot(
                        x_arr,
                        y_arr,
                        color=color,
                        linestyle=ls,
                        marker=marker,
                        markersize=4.2,
                        linewidth=1.7,
                        label=lbl,
                        zorder=3,
                    )
                    handle_map.setdefault(lbl, line)
                    if np.any(np.asarray(highs) > np.asarray(lows)):
                        ax.fill_between(x_arr, lows, highs, color=color, alpha=0.09, zorder=2)

                ax.set_xscale("log")
                ax.set_xlabel(r"$\rho \cdot N^2$ (log scale)", fontsize=9.5)
                ax.set_title(fam_titles.get(fam, fam), fontsize=10)
                if p_idx == 0:
                    ax.set_ylabel(ylabel, fontsize=9.5)
                ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)

            sup = fig.suptitle(f"{ds_pretty}: {ylabel} vs $\\rho \\cdot N^2$", fontsize=11.5, y=0.99)
            extra: list[Any] = [sup]
            if handle_map:
                lbls = list(handle_map.keys())
                leg = fig.legend(
                    [handle_map[l] for l in lbls],
                    lbls,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 0.0),
                    ncol=min(4, len(lbls)),
                    fontsize=7.5,
                    frameon=True,
                )
                extra.append(leg)
                fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.94))
            else:
                fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
            pdf_p, png_p = _save_fig(
                fig, out_dir, f"e3_{ds}_rho_n2_{stem_m}", extra_artists=extra
            )
            outputs.extend([pdf_p, png_p])

    return outputs


def generate_e3_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Read e3.csv and generate boxplots, Pareto tradeoffs, and rho*N^2 curves."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e3.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E3 results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        raise ValueError(f"E3 results CSV is empty: {csv_path}")

    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "e3")
    outputs: list[Path] = []
    outputs.extend(plot_e3_boxplots(df, out_dir=fig_dir, datasets=datasets, methods=methods))
    outputs.extend(plot_e3_pareto(df, out_dir=fig_dir, datasets=datasets, methods=methods))
    outputs.extend(plot_e3_rho_n2(df, out_dir=fig_dir, datasets=datasets, methods=methods))
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E3 figures from e3.csv.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    args = parser.parse_args(argv)

    ds_list = [p.strip() for p in args.datasets.split(",") if p.strip()] if args.datasets else None
    m_list = [p.strip() for p in args.methods.split(",") if p.strip()] if args.methods else None
    paths = generate_e3_plots(
        args.results_dir, out_dir=args.out_dir, datasets=ds_list, methods=m_list
    )
    if paths:
        print(f"Generated {len(paths)} E3 plot file(s) in {paths[0].parent}")
    else:
        print("No matching E3 metrics found to plot.")


if __name__ == "__main__":
    main()
