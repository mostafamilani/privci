"""Crossover line plots (vs rho * N^2) and winner-map heatmaps for E2."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privci_j.plots.style import (
    EXACT_METHOD_STYLES as _EXACT_METHOD_STYLES,
    FAMILY_COLORS as _FAMILY_COLORS,
    METHOD_LABELS as _METHOD_LABELS,
    apply_pub_rc,
    mean_ci95 as _mean_ci95,
    method_family,
    method_style as _method_style,
    pretty_metric_label,
    save_fig as _save_fig,
    short_method_label,
    text_color_for_bg as _text_color_for_bg,
)

apply_pub_rc()


def _load_structures(structures_dir: Path) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    if not structures_dir.is_dir():
        return loaded
    for p in sorted(structures_dir.glob("*.json")):
        with p.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        rid = str(payload.get("run_id") or p.stem)
        loaded[rid] = payload
    return loaded


def _scenario_label(dataset: str, structures: Mapping[str, dict[str, Any]], run_ids: Sequence[str]) -> str:
    for rid in run_ids:
        payload = structures.get(str(rid))
        if payload and isinstance(payload.get("b4_params"), dict):
            bp = payload["b4_params"]
            a_v = float(bp.get("a", 0.0))
            b_v = float(bp.get("b", 0.0))
            c_v = float(bp.get("c", 0.0))
            if abs(a_v - b_v) <= 1e-9 and abs(c_v) <= 1e-9:
                if a_v <= 1e-9:
                    return "No proxy (a=b=0)"
                if abs(a_v - 0.2) <= 1e-9:
                    return "Weak proxy (a=b=0.2)"
                if abs(a_v - 0.4) <= 1e-9:
                    return "Moderate proxy (a=b=0.4)"
                if abs(a_v - 0.6) <= 1e-9:
                    return "Strong proxy (a=b=0.6)"
                if abs(a_v - 0.8) <= 1e-9:
                    return "Very strong proxy (a=b=0.8)"
                return f"Proxy a=b={a_v:g}"
            return f"Proxy a={a_v:g}, b={b_v:g}, c={c_v:g}"
    return str(dataset)


def _scenario_sort_key(dataset: str, structures: Mapping[str, dict[str, Any]], run_ids: Sequence[str]) -> tuple[float, float, str]:
    for rid in run_ids:
        payload = structures.get(str(rid))
        if payload and isinstance(payload.get("b4_params"), dict):
            bp = payload["b4_params"]
            return (float(bp.get("a", 0.0)), float(bp.get("b", 0.0)), str(dataset))
    return (0.0, 0.0, str(dataset))


def _scenario_truth(
    structures: Mapping[str, dict[str, Any]],
    run_ids: Sequence[str],
) -> dict[str, Any] | None:
    for rid in run_ids:
        payload = structures.get(str(rid))
        if payload and isinstance(payload.get("b4_truth"), dict):
            return payload["b4_truth"]
    return None


def _plot_crossover_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    title: str,
    ylabel: str,
    *,
    ref_lines: Sequence[tuple[float, str, str, str]] = (),
    use_log_y: bool = False,
) -> None:
    work = sub.copy()
    work["rho_n2"] = work["rho"].astype(float) * (work["n_train"].astype(float) ** 2)

    methods = sorted(
        work["method"].astype(str).unique(),
        key=lambda m: (0 if m.startswith("privci_") else 1 if "+repair" in m else 2 if "+decouple" in m else 3, m),
    )

    y_floor = 1e-4 if use_log_y else 0.0
    for method in methods:
        msub = work[work["method"].astype(str) == method]
        xs = sorted(msub["rho_n2"].unique())
        means, lows, highs = [], [], []
        for x_val in xs:
            vals = msub[msub["rho_n2"] == x_val]["value"].to_numpy(dtype=np.float64)
            m_val, ci = _mean_ci95(vals)
            means.append(max(y_floor, m_val) if use_log_y else m_val)
            lows.append(max(y_floor, m_val - ci))
            highs.append(max(y_floor, m_val + ci) if use_log_y else (m_val + ci))

        color, ls, marker = _method_style(method)
        label = _METHOD_LABELS.get(method, method)
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(means, dtype=np.float64)
        ax.plot(
            x_arr,
            y_arr,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=4.5,
            linewidth=1.8,
            label=label,
            zorder=3,
        )
        if np.any(np.asarray(highs) > np.asarray(lows)):
            ax.fill_between(x_arr, lows, highs, color=color, alpha=0.10, zorder=2)

    for y_val, r_color, r_ls, r_label in ref_lines:
        if use_log_y and y_val <= 0.0:
            continue
        ax.axhline(
            y_val,
            color=r_color,
            linestyle=r_ls,
            linewidth=1.3,
            alpha=0.70,
            label=r_label,
            zorder=1,
        )

    ax.set_xscale("log")
    if use_log_y:
        ax.set_yscale("log")
    ax.set_xlabel(r"$\rho \cdot N^2$ (log scale)", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)


def _kl_exact_ref_lines(
    metric: str,
    metric_key: str,
    structures: Mapping[str, dict[str, Any]],
    run_ids: Sequence[str],
) -> list[tuple[float, str, str, str]]:
    if metric != "kl_exact" or str(metric_key) != "true":
        return []
    truth = _scenario_truth(structures, run_ids)
    if not truth:
        return []
    lines: list[tuple[float, str, str, str]] = []
    rc = truth.get("true_repair_cost")
    if rc is not None and math.isfinite(float(rc)):
        lines.append((float(rc), "#6c757d", ":", "Pop. repair cost CMI(X;Y|Z)"))
    bc = truth.get("true_bestsplit_cost")
    if bc is not None and math.isfinite(float(bc)):
        lines.append((float(bc), "#e45756", "-.", "Pop. BestSplit CMI(L;R|Z)"))
    return lines


def plot_crossover_curves(
    df: pd.DataFrame,
    structures: Mapping[str, dict[str, Any]],
    *,
    metric: str = "tvd_to_opt",
    metric_key: str = "2",
    out_dir: Path,
) -> list[Path]:
    """Plot metric vs rho * N^2 per B4 scenario and as a combined multi-panel figure."""
    sub = df[
        (df["metric"].astype(str) == metric)
        & (df["metric_key"].astype(str) == str(metric_key))
    ]
    if sub.empty:
        return []

    datasets = sorted(
        sub["dataset"].astype(str).unique(),
        key=lambda ds: _scenario_sort_key(
            ds,
            structures,
            sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique(),
        ),
    )

    ylabel = pretty_metric_label(metric, metric_key)
    use_log_y = metric == "kl_exact"

    outputs: list[Path] = []
    for ds in datasets:
        ds_sub = sub[sub["dataset"].astype(str) == ds]
        ds_rids = ds_sub["run_id"].astype(str).unique()
        title = _scenario_label(ds, structures, ds_rids)
        ref_lines = _kl_exact_ref_lines(metric, metric_key, structures, ds_rids)
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        _plot_crossover_panel(ax, ds_sub, title, ylabel, ref_lines=ref_lines, use_log_y=use_log_y)
        ax.legend(fontsize=8, frameon=True, loc="best")
        fig.tight_layout()
        pdf_p, png_p = _save_fig(fig, out_dir, f"crossover_{metric}_{metric_key}_{ds}")
        outputs.extend([pdf_p, png_p])

    if len(datasets) >= 1:
        n_panels = len(datasets)
        fig, axes = plt.subplots(
            1, n_panels, figsize=(max(6.0, 4.8 * n_panels), 4.6), sharey=True
        )
        axes_arr = np.atleast_1d(axes).ravel()
        handle_map: dict[str, Any] = {}
        for idx, ds in enumerate(datasets):
            ds_sub = sub[sub["dataset"].astype(str) == ds]
            ds_rids = ds_sub["run_id"].astype(str).unique()
            title = _scenario_label(ds, structures, ds_rids)
            ref_lines = _kl_exact_ref_lines(metric, metric_key, structures, ds_rids)
            _plot_crossover_panel(
                axes_arr[idx],
                ds_sub,
                title,
                ylabel if idx == 0 else "",
                ref_lines=ref_lines,
                use_log_y=use_log_y,
            )
            for h, lbl in zip(*axes_arr[idx].get_legend_handles_labels()):
                handle_map.setdefault(lbl, h)

        extra_artists: list[Any] = []
        suptitle = fig.suptitle(f"Controlled Crossover: {ylabel}", fontsize=11.5, y=0.98)
        extra_artists.append(suptitle)
        if handle_map:
            labels = list(handle_map.keys())
            handles = [handle_map[lbl] for lbl in labels]
            legend = fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=min(4, len(handles)),
                fontsize=8,
                frameon=True,
            )
            extra_artists.append(legend)
            fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.94))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        pdf_p, png_p = _save_fig(
            fig,
            out_dir,
            f"crossover_{metric}_{metric_key}_all",
            extra_artists=extra_artists,
        )
        outputs.extend([pdf_p, png_p])

    # Family-faceted crossover view (reduces spaghetti when >6 methods)
    avail_fams = [
        fam
        for fam in ("aim", "mst", "privbayes")
        if any(method_family(m) == fam for m in sub["method"].astype(str).unique())
    ]
    if len(avail_fams) >= 2 and sub["method"].nunique() > 6 and len(datasets) >= 1:
        n_rows = len(avail_fams)
        n_cols = len(datasets)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(max(6.0, 4.6 * n_cols), max(4.2, 3.2 * n_rows)),
            squeeze=False,
            sharex=True,
            sharey=True,
        )
        handle_map_f: dict[str, Any] = {}
        fam_titles = {"aim": "AIM Family", "mst": "MST Family", "privbayes": "PrivBayes Family"}
        for r_idx, fam in enumerate(avail_fams):
            fam_sub = sub[sub["method"].astype(str).map(method_family) == fam]
            for c_idx, ds in enumerate(datasets):
                ax = axes[r_idx, c_idx]
                ds_sub = fam_sub[fam_sub["dataset"].astype(str) == ds]
                ds_rids = ds_sub["run_id"].astype(str).unique()
                scen_lbl = _scenario_label(ds, structures, ds_rids)
                ref_lines = _kl_exact_ref_lines(metric, metric_key, structures, ds_rids)
                _plot_crossover_panel(
                    ax,
                    ds_sub,
                    scen_lbl if r_idx == 0 else "",
                    f"{fam_titles[fam]}\n{ylabel}" if c_idx == 0 else "",
                    ref_lines=ref_lines,
                    use_log_y=use_log_y,
                )
                if r_idx < n_rows - 1:
                    ax.set_xlabel("")
                for h, lbl in zip(*ax.get_legend_handles_labels()):
                    handle_map_f.setdefault(lbl, h)
        extra_f: list[Any] = [
            fig.suptitle(f"Controlled Crossover by Synthesizer Family: {ylabel}", fontsize=11.5, y=0.99)
        ]
        if handle_map_f:
            lbls = list(handle_map_f.keys())
            leg_f = fig.legend(
                [handle_map_f[l] for l in lbls],
                lbls,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=min(4, len(lbls)),
                fontsize=7.8,
                frameon=True,
            )
            extra_f.append(leg_f)
            fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.95))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        outputs.extend(
            _save_fig(
                fig,
                out_dir,
                f"crossover_{metric}_{metric_key}_by_family",
                extra_artists=extra_f,
            )
        )

    return outputs


def plot_winner_heatmap(
    df: pd.DataFrame,
    structures: Mapping[str, dict[str, Any]],
    *,
    metric: str = "tvd_to_opt",
    metric_key: str = "2",
    x_axis: str = "rho_n2",
    n_train: int | None = None,
    stem_suffix: str = "",
    out_dir: Path,
) -> tuple[Path, Path] | None:
    """Plot winner-map heatmap across proxy strengths and privacy/data scale."""
    sub = df[
        (df["metric"].astype(str) == metric)
        & (df["metric_key"].astype(str) == str(metric_key))
        & (~df["method"].astype(str).isin(["aim", "mst", "privbayes"]))
    ].copy()
    if n_train is not None and "n_train" in sub.columns:
        sub = sub[sub["n_train"].astype(int) == int(n_train)]
    if sub.empty:
        return None

    if x_axis == "rho_n2":
        sub["x_col"] = sub["rho"].astype(float) * (sub["n_train"].astype(float) ** 2)
        x_label = r"$\rho \cdot N^2$"
        fmt_x = lambda v: f"{v:.2g}"
    elif x_axis == "eps":
        sub["x_col"] = sub["eps"].astype(float)
        x_label = r"Privacy budget $\varepsilon$"
        fmt_x = lambda v: f"{v:g}"
    else:
        raise ValueError(f"x_axis must be 'rho_n2' or 'eps', got {x_axis!r}.")

    datasets = sorted(
        sub["dataset"].astype(str).unique(),
        key=lambda ds: _scenario_sort_key(
            ds,
            structures,
            sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique(),
        ),
    )
    x_vals = sorted(sub["x_col"].unique())
    methods = sorted(sub["method"].astype(str).unique())
    if not datasets or not x_vals or not methods:
        return None

    method_colors = [_method_style(m)[0] for m in methods]
    method_to_idx = {m: i for i, m in enumerate(methods)}

    grid_idx = np.full((len(datasets), len(x_vals)), -1, dtype=int)
    annots: list[list[str]] = [["" for _ in x_vals] for _ in datasets]

    for r_i, ds in enumerate(datasets):
        for c_j, xv in enumerate(x_vals):
            cell = sub[(sub["dataset"].astype(str) == ds) & (sub["x_col"] == xv)]
            if cell.empty:
                continue
            by_m = cell.groupby("method")["value"].mean()
            best_m = str(by_m.idxmin())
            best_v = float(by_m.min())
            grid_idx[r_i, c_j] = method_to_idx[best_m]
            short = short_method_label(best_m)
            annots[r_i][c_j] = f"{short}\n{best_v:.4f}"

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap(method_colors)
    fig, ax = plt.subplots(
        figsize=(max(6.2, 1.35 * len(x_vals) + 2.2), max(3.6, 0.9 * len(datasets) + 1.8))
    )
    masked = np.ma.masked_where(grid_idx < 0, grid_idx)
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(1, len(methods) - 1), aspect="auto")

    for r_i in range(len(datasets)):
        for c_j in range(len(x_vals)):
            m_idx = grid_idx[r_i, c_j]
            if m_idx >= 0:
                txt_col = _text_color_for_bg(method_colors[m_idx])
                ax.text(
                    c_j,
                    r_i,
                    annots[r_i][c_j],
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=txt_col,
                    fontweight="medium",
                )

    ax.set_xticks(np.arange(-0.5, len(x_vals), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(datasets), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    y_labels = [
        _scenario_label(ds, structures, sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique())
        for ds in datasets
    ]
    ax.set_xticks(np.arange(len(x_vals)))
    ax.set_xticklabels([fmt_x(v) for v in x_vals], fontsize=8.5)
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel("Proxy Strength Scenario", fontsize=10)
    n_suffix = f" (N={int(n_train)})" if n_train is not None else ""
    ax.set_title(f"Best Constrained Method: {pretty_metric_label(metric, metric_key)}{n_suffix}", fontsize=11)

    present_indices = sorted({int(v) for v in grid_idx.ravel() if v >= 0})
    legend_patches = [
        Patch(
            facecolor=method_colors[i],
            edgecolor="#222222",
            label=_METHOD_LABELS.get(methods[i], methods[i]),
        )
        for i in present_indices
    ]
    extra_artists: list[Any] = []
    if legend_patches:
        legend = ax.legend(
            handles=legend_patches,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=min(3, len(legend_patches)),
            fontsize=8,
            frameon=True,
        )
        extra_artists.append(legend)

    fig.tight_layout()
    return _save_fig(
        fig,
        out_dir,
        f"winner_map_{metric}_{metric_key}_{x_axis}{stem_suffix}",
        extra_artists=extra_artists,
    )


def plot_family_crossover_delta(
    df: pd.DataFrame,
    structures: Mapping[str, dict[str, Any]],
    *,
    family: str,
    metric: str = "tvd_to_opt",
    metric_key: str = "2",
    x_axis: str = "rho_n2",
    n_train: int | None = None,
    stem_suffix: str = "",
    out_dir: Path,
) -> tuple[Path, Path] | None:
    """Plot diverging heatmap of Repair - Structural error within one family (blue = Struct wins)."""
    struct_m = f"privci_{family}"
    repair_m = f"{family}+repair"
    sub = df[
        (df["metric"].astype(str) == metric)
        & (df["metric_key"].astype(str) == str(metric_key))
        & (df["method"].astype(str).isin([struct_m, repair_m]))
    ].copy()
    if n_train is not None and "n_train" in sub.columns:
        sub = sub[sub["n_train"].astype(int) == int(n_train)]
    if sub.empty or not {struct_m, repair_m}.issubset(set(sub["method"].astype(str).unique())):
        return None

    if x_axis == "rho_n2":
        sub["x_col"] = sub["rho"].astype(float) * (sub["n_train"].astype(float) ** 2)
        x_label = r"$\rho \cdot N^2$"
        fmt_x = lambda v: f"{v:.2g}"
    elif x_axis == "eps":
        sub["x_col"] = sub["eps"].astype(float)
        x_label = r"Privacy budget $\varepsilon$"
        fmt_x = lambda v: f"{v:g}"
    else:
        raise ValueError(f"x_axis must be 'rho_n2' or 'eps', got {x_axis!r}.")

    datasets = sorted(
        sub["dataset"].astype(str).unique(),
        key=lambda ds: _scenario_sort_key(
            ds,
            structures,
            sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique(),
        ),
    )
    x_vals = sorted(sub["x_col"].unique())
    if not datasets or not x_vals:
        return None

    grid = np.full((len(datasets), len(x_vals)), np.nan, dtype=np.float64)
    annots: list[list[str]] = [["" for _ in x_vals] for _ in datasets]
    for r_i, ds in enumerate(datasets):
        for c_j, xv in enumerate(x_vals):
            cell = sub[(sub["dataset"].astype(str) == ds) & (sub["x_col"] == xv)]
            s_vals = cell[cell["method"].astype(str) == struct_m]["value"].to_numpy(dtype=np.float64)
            r_vals = cell[cell["method"].astype(str) == repair_m]["value"].to_numpy(dtype=np.float64)
            if s_vals.size == 0 or r_vals.size == 0:
                continue
            s_m = float(np.mean(s_vals))
            r_m = float(np.mean(r_vals))
            diff = r_m - s_m  # > 0 => Struct better (blue); < 0 => Repair better (red)
            grid[r_i, c_j] = diff
            winner_tag = "Struct" if diff > 0 else "Repair"
            annots[r_i][c_j] = f"{winner_tag}\n({diff:+.4f})"

    finite_vals = grid[np.isfinite(grid)]
    if finite_vals.size == 0:
        return None
    vmax = float(max(1e-6, np.max(np.abs(finite_vals))))

    fig, ax = plt.subplots(
        figsize=(max(6.0, 1.35 * len(x_vals) + 2.2), max(3.5, 0.9 * len(datasets) + 1.6))
    )
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#eeeeee")
    masked = np.ma.masked_invalid(grid)
    im = ax.imshow(masked, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")

    for r_i in range(len(datasets)):
        for c_j in range(len(x_vals)):
            val = grid[r_i, c_j]
            if np.isfinite(val):
                bg_col = cmap(im.norm(val))
                ax.text(
                    c_j,
                    r_i,
                    annots[r_i][c_j],
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=_text_color_for_bg(bg_col),
                    fontweight="medium",
                )

    ax.set_xticks(np.arange(-0.5, len(x_vals), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(datasets), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    y_labels = [
        _scenario_label(ds, structures, sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique())
        for ds in datasets
    ]
    ax.set_xticks(np.arange(len(x_vals)))
    ax.set_xticklabels([fmt_x(v) for v in x_vals], fontsize=8.5)
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel("Proxy Strength Scenario", fontsize=10)
    n_suffix = f" (N={int(n_train)})" if n_train is not None else ""
    fam_name = {"aim": "AIM", "mst": "MST", "privbayes": "PrivBayes"}.get(family, family.upper())
    ax.set_title(
        f"Crossover Boundary ({fam_name}): {pretty_metric_label(metric, metric_key)}{n_suffix}",
        fontsize=10.5,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Repair − Structural (>0: Struct wins)", fontsize=8.5)
    fig.tight_layout()
    return _save_fig(
        fig,
        out_dir,
        f"crossover_delta_{metric}_{metric_key}_{family}_{x_axis}{stem_suffix}",
    )


def generate_crossover_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """Read e2.csv + structures/*.json and generate crossover and winner-map PDF/PNGs."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e2.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E2 results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        raise ValueError(f"E2 results CSV is empty: {csv_path}")

    structures = _load_structures(res_dir / "structures")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "crossover")
    n_vals = (
        sorted({int(x) for x in df["n_train"].dropna().unique()})
        if "n_train" in df.columns
        else []
    )

    outputs: list[Path] = []
    for metric, key in (
        ("tvd_to_opt", "2"),
        ("tvd_to_opt", "1"),
        ("tvd_to_opt", "workload"),
        ("kl_exact", "true"),
    ):
        outputs.extend(
            plot_crossover_curves(
                df, structures, metric=metric, metric_key=key, out_dir=fig_dir
            )
        )
        res_rho = plot_winner_heatmap(
            df,
            structures,
            metric=metric,
            metric_key=key,
            x_axis="rho_n2",
            out_dir=fig_dir,
        )
        if res_rho is not None:
            outputs.extend(res_rho)

        if len(n_vals) > 1:
            for nv in n_vals:
                res_n = plot_winner_heatmap(
                    df,
                    structures,
                    metric=metric,
                    metric_key=key,
                    x_axis="eps",
                    n_train=nv,
                    stem_suffix=f"_n{nv}",
                    out_dir=fig_dir,
                )
                if res_n is not None:
                    outputs.extend(res_n)
            res_eps = plot_winner_heatmap(
                df,
                structures,
                metric=metric,
                metric_key=key,
                x_axis="eps",
                n_train=n_vals[-1],
                out_dir=fig_dir,
            )
            if res_eps is not None:
                outputs.extend(res_eps)
        else:
            res_eps = plot_winner_heatmap(
                df,
                structures,
                metric=metric,
                metric_key=key,
                x_axis="eps",
                out_dir=fig_dir,
            )
            if res_eps is not None:
                outputs.extend(res_eps)

        for fam in ("aim", "mst", "privbayes"):
            d_rho = plot_family_crossover_delta(
                df,
                structures,
                family=fam,
                metric=metric,
                metric_key=key,
                x_axis="rho_n2",
                out_dir=fig_dir,
            )
            if d_rho is not None:
                outputs.extend(d_rho)
            if len(n_vals) >= 1:
                d_eps = plot_family_crossover_delta(
                    df,
                    structures,
                    family=fam,
                    metric=metric,
                    metric_key=key,
                    x_axis="eps",
                    n_train=n_vals[-1],
                    out_dir=fig_dir,
                )
                if d_eps is not None:
                    outputs.extend(d_eps)

    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate E2 crossover curves and winner-map heatmaps."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/journal",
        help="Directory containing e2.csv and structures/*.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Figure output directory (defaults to <results-dir>/figures/crossover).",
    )
    args = parser.parse_args(argv)
    paths = generate_crossover_plots(args.results_dir, out_dir=args.out_dir)
    if paths:
        print(f"Generated {len(paths)} crossover plot file(s) in {paths[0].parent}")
    else:
        print("No matching E2 metrics found to plot.")


if __name__ == "__main__":
    main()
