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
    add_sample_note,
    apply_pub_rc,
    enforcement_style,
    log_mean_ci95,
    maybe_suptitle,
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
        floor_sim_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor_sim")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        floor_p05_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor_sim_p05")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        floor_p95_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor_sim_p95")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        cmi_floor_sim_val = max(1e-12, float(floor_sim_df["value"].mean())) if not floor_sim_df.empty else None
        cmi_floor_p05_val = max(1e-12, float(floor_p05_df["value"].mean())) if not floor_p05_df.empty else None
        cmi_floor_p95_val = max(1e-12, float(floor_p95_df["value"].mean())) if not floor_p95_df.empty else None
        if cmi_floor_sim_val is not None:
            cmi_floor_val = cmi_floor_sim_val
            floor_lbl = f"Sim. floor ({cmi_floor_sim_val:.2e})"
        elif not floor_df.empty:
            cmi_floor_val = max(1e-12, float(floor_df["value"].mean()))
            floor_lbl = f"Asymptotic floor ({cmi_floor_val:.2e})"
        else:
            floor_lbl = "Floor"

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

                rng_jit = np.random.default_rng(100 + p_idx)
                for m_idx, method in enumerate(p_methods):
                    color, _, marker = enforcement_style(method)
                    offset = float(offsets[m_idx])
                    xs_m, ys_m, y_lo_m, y_hi_m = [], [], [], []
                    for e_idx, eps_v in enumerate(eps_vals):
                        vals = sub[
                            (sub["eps"].astype(float) == eps_v)
                            & (sub["method"].astype(str) == method)
                        ]["value"].to_numpy(dtype=np.float64)
                        if use_log:
                            vals = np.clip(vals, 1e-12, None)
                        if vals.size == 0:
                            continue
                        pos = float(x_centers[e_idx] + offset)
                        jx = pos + rng_jit.uniform(-box_w * 0.22, box_w * 0.22, size=vals.size)
                        ax.scatter(jx, vals, s=11, color=color, alpha=0.28, edgecolors="none", zorder=2)
                        if use_log:
                            cen, lo, hi = log_mean_ci95(vals, floor=1e-12)
                            xs_m.append(pos)
                            ys_m.append(cen)
                            y_lo_m.append(max(0.0, cen - lo))
                            y_hi_m.append(max(0.0, hi - cen))
                        else:
                            mu, hw = _mean_ci95(vals)
                            xs_m.append(pos)
                            ys_m.append(mu)
                            y_lo_m.append(min(max(0.0, mu), hw) if metric in ("tvd_k", "tvd_to_opt", "dp_gap", "eo_gap") else hw)
                            y_hi_m.append(hw)
                    if not xs_m:
                        continue
                    eb = ax.errorbar(
                        xs_m,
                        ys_m,
                        yerr=np.vstack([y_lo_m, y_hi_m]) if any(v > 0 for v in y_lo_m + y_hi_m) else None,
                        fmt=marker,
                        color=color,
                        ecolor=color,
                        markersize=5.2,
                        markeredgecolor="#222222",
                        markeredgewidth=0.6,
                        elinewidth=1.2,
                        capsize=2.5,
                        linestyle="none",
                        label=_METHOD_LABELS.get(method, method),
                        zorder=4,
                    )
                    handle_by_method[method] = eb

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
                band_lo = cmi_floor_p05_val if cmi_floor_p05_val is not None else cmi_floor_val * 0.75
                band_hi = cmi_floor_p95_val if cmi_floor_p95_val is not None else cmi_floor_val
                new_lo = min(y_lo, band_lo * 0.65)
                new_hi = max(y_hi, band_hi * 1.45)
                for ax in flat_axes:
                    ax.set_ylim(new_lo, new_hi)
                    ax.axhspan(band_lo, band_hi, facecolor="#c8e6c9", alpha=0.50, zorder=0)
                    ax.axhline(
                        cmi_floor_val,
                        color="#1e6b34" if cmi_floor_sim_val is not None else "#2c3e50",
                        linestyle="--",
                        linewidth=1.1,
                        alpha=0.88,
                        zorder=2,
                    )
                flat_axes[-1].text(
                    0.98,
                    cmi_floor_val,
                    f" {floor_lbl}",
                    transform=flat_axes[-1].get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=7.2,
                    color="#1e6b34" if cmi_floor_sim_val is not None else "#2c3e50",
                    bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
                    zorder=5,
                )

            n_seeds_ds = int(sub["seed"].nunique()) if "seed" in sub.columns else 0
            n_folds_ds = int(sub["fold"].nunique()) if "fold" in sub.columns else 0
            add_sample_note(flat_axes[-1], f"{n_seeds_ds} seeds × {n_folds_ds} fold(s)", loc="upper right")

            sup = maybe_suptitle(fig, f"{ds_pretty}: {ylabel} by Privacy Budget", fontsize=11.5, y=0.99)
            extra: list[Any] = [sup] if sup is not None else []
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
        floor_p05_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor_sim_p05")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        floor_p95_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor_sim_p95")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        cmi_floor_val = float(floor_df["value"].mean()) if not floor_df.empty else None
        cmi_floor_sim_val = float(floor_sim_df["value"].mean()) if not floor_sim_df.empty else None
        cmi_floor_p05_val = float(floor_p05_df["value"].mean()) if not floor_p05_df.empty else None
        cmi_floor_p95_val = float(floor_p95_df["value"].mean()) if not floor_p95_df.empty else None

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
                eps_arr = mdf["eps"].astype(float).to_numpy()
                n_eps = len(eps_sorted)
                for x_v, y_v, eps_v in zip(xs, ys, eps_arr):
                    rk = eps_rank[eps_v]
                    frac = rk / max(1, n_eps - 1)
                    sz = 34 + 30 * frac
                    if marker in ("x", "+", "|", "_"):
                        pt_col = _shade_by_eps(color, rk, n_eps)
                        scatter_kwargs: dict[str, Any] = {
                            "s": sz,
                            "color": pt_col,
                            "marker": marker,
                            "linewidth": 1.3 + 0.5 * frac,
                            "zorder": 3,
                        }
                    else:
                        face_col = "white" if rk == 0 else (_shade_by_eps(color, rk, n_eps) if rk < n_eps - 1 else color)
                        scatter_kwargs = {
                            "s": sz,
                            "facecolor": face_col,
                            "edgecolor": color,
                            "marker": marker,
                            "linewidth": 1.35,
                            "zorder": 3,
                        }
                    ax.scatter(x_v, y_v, **scatter_kwargs)

            if len(eps_sorted) >= 2:
                legend_handles.append(
                    Line2D([0], [0], color="#333333", linestyle="None", marker="o", markerfacecolor="white", markeredgecolor="#333333", markersize=5.5, label=f"Hollow: ε={eps_sorted[0]:g}")
                )
                legend_handles.append(
                    Line2D([0], [0], color="#333333", linestyle="None", marker="o", markerfacecolor="#333333", markeredgecolor="#333333", markersize=6.5, label=f"Filled: ε={eps_sorted[-1]:g}")
                )

            ax.set_xscale("log")
            use_sim_floor = cmi_floor_sim_val is not None and cmi_floor_sim_val > 0.0
            active_floor = cmi_floor_sim_val if use_sim_floor else cmi_floor_val
            if active_floor is not None and active_floor > 0.0:
                ax.relim()
                ax.autoscale_view()
                x_lo, x_hi = ax.get_xlim()
                band_lo = cmi_floor_p05_val if (use_sim_floor and cmi_floor_p05_val is not None) else active_floor * 0.45
                band_hi = cmi_floor_p95_val if (use_sim_floor and cmi_floor_p95_val is not None) else active_floor
                ax.set_xlim(min(x_lo, band_lo * 0.45), max(x_hi, band_hi * 1.5))
                ax.axvspan(
                    ax.get_xlim()[0],
                    band_hi,
                    facecolor="#edf7ed",
                    alpha=0.45,
                    zorder=0,
                )
                if use_sim_floor and cmi_floor_p05_val is not None and cmi_floor_p95_val is not None:
                    ax.axvspan(
                        cmi_floor_p05_val,
                        cmi_floor_p95_val,
                        facecolor="#a5d6a7",
                        alpha=0.45,
                        zorder=0,
                    )
                l_fl = ax.axvline(
                    active_floor,
                    color="#1e6b34" if use_sim_floor else "#555555",
                    linestyle="-." if use_sim_floor else "--",
                    linewidth=1.2,
                    alpha=0.85,
                    label=(f"Simulated floor ({active_floor:.2e})" if use_sim_floor else f"Asymptotic floor ({active_floor:.2e})"),
                    zorder=1,
                )
                legend_handles.append(l_fl)

            ax.margins(y=0.10)
            direction_arrow = "↙ Better (low CMI + low TVD)" if y_metric == "tvd_k" else "↖ Better (low CMI + high AUC)"
            ax.set_xlabel("Table CMI (nats, log scale)", fontsize=10)
            ax.set_ylabel(y_label, fontsize=10)
            ax.set_title(
                f"{ds_pretty}: Fairness–Utility Pareto ({pretty_metric_label(y_metric, y_key)})\n{direction_arrow}",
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

            n_frac_vals = sorted({float(v) for v in sub["n_frac"].dropna().unique()}) if "n_frac" in sub.columns else [1.0]
            nf_markers = ["o", "s", "^", "D"]
            nf_marker_map = {nf: nf_markers[i % len(nf_markers)] for i, nf in enumerate(n_frac_vals)}
            multi_nf = len(n_frac_vals) > 1

            for p_idx, (fam, p_methods) in enumerate(panels_methods):
                ax = flat_axes[p_idx]
                for method in p_methods:
                    msub = sub[sub["method"].astype(str) == method]
                    color, ls, default_marker = enforcement_style(method)
                    lw = 1.15 if method in ("aim", "mst", "privbayes") else 1.8
                    raw_lbl = _METHOD_LABELS.get(method, method)
                    lbl = raw_lbl
                    if method.startswith("privci_"):
                        lbl = "Structural (PrivCI)"
                    elif method.endswith("+repair"):
                        lbl = "+Repair"
                    elif method.endswith("+decouple"):
                        lbl = "+Decouple"
                    elif method in ("aim", "mst", "privbayes"):
                        lbl = "Unconstrained"

                    nf_groups = [(nf, msub[np.isclose(msub["n_frac"].astype(float), nf, atol=1e-9)]) for nf in n_frac_vals] if multi_nf else [(None, msub)]
                    labeled = False
                    for nf_v, nf_sub in nf_groups:
                        pts: list[tuple[float, float, float, float]] = []
                        for _, grp in nf_sub.groupby(["eps"], sort=True):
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

                        marker = nf_marker_map[nf_v] if (multi_nf and nf_v is not None) else default_marker
                        x_arr = np.asarray(xs, dtype=np.float64)
                        y_arr = np.asarray(means, dtype=np.float64)
                        line, = ax.plot(
                            x_arr,
                            y_arr,
                            color=color,
                            linestyle=ls,
                            marker=marker,
                            markersize=4.2,
                            linewidth=lw,
                            label=(lbl if not labeled else "_nolegend_"),
                            zorder=3,
                        )
                        labeled = True
                        handle_map.setdefault(lbl, line)
                        if np.any(np.asarray(highs) > np.asarray(lows)):
                            ax.fill_between(x_arr, lows, highs, color=color, alpha=0.09, zorder=2)

                ax.set_xscale("log")
                ax.set_xlabel(r"$\rho \cdot N^2$ (log scale)", fontsize=9.5)
                ax.set_title(fam_titles.get(fam, fam), fontsize=10)
                if p_idx == 0:
                    ax.set_ylabel(ylabel, fontsize=9.5)
                ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)

            if multi_nf:
                for nf_v in n_frac_vals:
                    handle_map.setdefault(
                        f"n_frac={nf_v:g}",
                        Line2D([0], [0], color="#333333", linestyle="None", marker=nf_marker_map[nf_v], markersize=5.0, label=f"n_frac={nf_v:g}"),
                    )

            sup = maybe_suptitle(fig, f"{ds_pretty}: {ylabel} vs $\\rho \\cdot N^2$", fontsize=11.5, y=0.99)
            extra: list[Any] = [sup] if sup is not None else []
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
