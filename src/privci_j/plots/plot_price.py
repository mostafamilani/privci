"""Waterfall and cross-dataset summary plots for E1 price of structure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def _mean_ci95(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    if arr.size <= 1:
        return mean, 0.0
    se = float(np.std(arr, ddof=1)) / math.sqrt(float(arr.size))
    return mean, 1.96 * se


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


def _resolve_side_map(
    bs_rows: pd.DataFrame,
    structures: Mapping[str, dict[str, Any]],
) -> dict[str, str]:
    side_counts: dict[str, dict[str, int]] = {}
    for rid in bs_rows["run_id"].astype(str).unique():
        payload = structures.get(rid) or {}
        side = payload.get("side") or {}
        for attr, s_val in side.items():
            counts = side_counts.setdefault(str(attr), {})
            counts[str(s_val)] = counts.get(str(s_val), 0) + 1
    resolved: dict[str, str] = {}
    for attr, counts in side_counts.items():
        # Break ties deterministically by ('L' < 'R')
        best = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        resolved[attr] = best
    return resolved


def plot_dataset_waterfall(
    df: pd.DataFrame,
    structures: Mapping[str, dict[str, Any]],
    dataset: str,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate per-dataset waterfall chart: repair_cost + per-proxy deltas = bestsplit_cost."""
    sub = df[(df["dataset"] == dataset) & (df["method"] == "best_split")]
    if sub.empty:
        raise ValueError(f"No best_split rows found for dataset '{dataset}' in E1 CSV.")

    repair_mean, repair_ci = _mean_ci95(
        sub[sub["metric"] == "repair_cost"]["value"].to_numpy(dtype=np.float64)
    )
    best_mean, best_ci = _mean_ci95(
        sub[sub["metric"] == "bestsplit_cost"]["value"].to_numpy(dtype=np.float64)
    )
    side_map = _resolve_side_map(sub, structures)

    wf_df = sub[sub["metric"] == "waterfall_delta"]
    attr_stats: list[tuple[str, float, float, str]] = []
    for attr in sorted(wf_df["metric_key"].astype(str).unique()):
        vals = wf_df[wf_df["metric_key"].astype(str) == attr]["value"].to_numpy(
            dtype=np.float64
        )
        m, ci = _mean_ci95(vals)
        attr_stats.append((attr, m, ci, side_map.get(attr, "?")))

    # Order free attributes by descending mean waterfall increment, tie-broken lexicographically.
    attr_stats.sort(key=lambda item: (-item[1], item[0]))

    labels: list[str] = ["Repair\nCMI(X;Y|Z)"]
    bottoms: list[float] = [0.0]
    heights: list[float] = [repair_mean]
    cis: list[float] = [repair_ci]
    colors: list[str] = ["#4c78a8"]

    running = repair_mean
    for attr, delta_m, _delta_ci, side in attr_stats:
        labels.append(f"+ {attr}\n({side})")
        bottoms.append(running)
        heights.append(delta_m)
        cis.append(0.0)
        if delta_m <= 1e-12:
            colors.append("#bab0ac")
        elif side == "L":
            colors.append("#f58518")
        else:
            colors.append("#54a24b")
        running += delta_m

    labels.append("BestSplit\nCMI(L;R|Z)")
    bottoms.append(0.0)
    heights.append(best_mean)
    cis.append(best_ci)
    colors.append("#e45756")

    x = np.arange(len(labels), dtype=np.float64)
    fig_w = max(7.0, 1.05 * float(len(labels)) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, 4.6))

    bars = ax.bar(
        x,
        heights,
        bottom=bottoms,
        color=colors,
        edgecolor="#222222",
        linewidth=0.7,
        width=0.62,
        zorder=3,
    )

    # Error bars on Repair and BestSplit totals when multiple folds are present
    for idx in (0, len(labels) - 1):
        if cis[idx] > 0.0:
            low_e = min(max(heights[idx], 0.0), cis[idx])
            ax.errorbar(
                x[idx],
                heights[idx],
                yerr=[[low_e], [cis[idx]]],
                fmt="none",
                ecolor="#111111",
                elinewidth=1.1,
                capsize=4,
                zorder=4,
            )

    # Connector lines between consecutive waterfall steps
    step_tops = [b + h for b, h in zip(bottoms, heights)]
    for i in range(len(labels) - 2):
        y_lvl = step_tops[i]
        ax.plot(
            [x[i] + 0.31, x[i + 1] - 0.31],
            [y_lvl, y_lvl],
            color="#555555",
            linestyle=":",
            linewidth=0.9,
            zorder=2,
        )
    if len(labels) >= 2:
        ax.axhline(
            repair_mean,
            color="#4c78a8",
            linestyle="--",
            linewidth=0.9,
            alpha=0.6,
            zorder=1,
        )

    y_max = max(best_mean + best_ci, running, 1e-4)
    ax.set_ylim(0.0, y_max * 1.18)

    for i, bar in enumerate(bars):
        top = bottoms[i] + heights[i]
        val_disp = heights[i]
        txt = f"{val_disp:.4f}" if i in (0, len(labels) - 1) else f"+{val_disp:.4f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top + (y_max * 0.025) + (cis[i] if i in (0, len(labels) - 1) else 0.0),
            txt,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=20 if len(labels) > 7 else 0, ha="right" if len(labels) > 7 else "center")
    ax.set_ylabel("CMI (nats)", fontsize=10)
    ax.set_title(
        f"E1 Structural Price Waterfall: {dataset} (price = {best_mean - repair_mean:.4f} nats)",
        fontsize=11,
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    legend_handles = [
        Patch(facecolor="#4c78a8", edgecolor="#222222", label="Repair cost"),
        Patch(facecolor="#f58518", edgecolor="#222222", label="Proxy on L (X side)"),
        Patch(facecolor="#54a24b", edgecolor="#222222", label="Proxy on R (Y side)"),
        Patch(facecolor="#e45756", edgecolor="#222222", label="BestSplit total"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, fontsize=8)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"price_waterfall_{dataset}.pdf"
    png_path = out_dir / f"price_waterfall_{dataset}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def _nonneg_yerr(means: Sequence[float], cis: Sequence[float]) -> np.ndarray | None:
    m_arr = np.asarray(means, dtype=np.float64)
    c_arr = np.asarray(cis, dtype=np.float64)
    if not np.any(c_arr > 0.0):
        return None
    low_arr = np.minimum(np.maximum(m_arr, 0.0), c_arr)
    return np.vstack([low_arr, c_arr])


def plot_price_summary(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    benchmark: str | None = None,
    stem: str = "price_summary",
) -> tuple[Path, Path]:
    """Generate cross-dataset E1 summary figure (price + ChowLiu vs ChowLiuCI)."""
    sub_df = df
    if benchmark is not None and "benchmark" in df.columns:
        sub_df = df[df["benchmark"].astype(str).str.upper() == str(benchmark).strip().upper()]
    datasets = sorted(sub_df["dataset"].astype(str).unique())
    if not datasets:
        raise ValueError("No datasets found in E1 CSV.")

    repair_means, repair_cis = [], []
    price_means, best_cis = [], []
    cl_sc_means, cl_sc_cis = [], []
    ci_sc_means, ci_sc_cis = [], []
    cl_mi_means, cl_mi_cis = [], []
    ci_mi_means, ci_mi_cis = [], []

    for ds in datasets:
        sub_bs = sub_df[(sub_df["dataset"] == ds) & (sub_df["method"] == "best_split")]
        r_m, r_c = _mean_ci95(sub_bs[sub_bs["metric"] == "repair_cost"]["value"].to_numpy(dtype=np.float64))
        b_m, b_c = _mean_ci95(sub_bs[sub_bs["metric"] == "bestsplit_cost"]["value"].to_numpy(dtype=np.float64))
        p_m, _ = _mean_ci95(sub_bs[sub_bs["metric"] == "price"]["value"].to_numpy(dtype=np.float64))
        repair_means.append(r_m)
        repair_cis.append(r_c)
        price_means.append(p_m)
        best_cis.append(b_c)

        sub_cl = sub_df[(sub_df["dataset"] == ds) & (sub_df["method"] == "chow_liu")]
        sub_ci = sub_df[(sub_df["dataset"] == ds) & (sub_df["method"] == "chow_liu_ci")]
        m1, c1 = _mean_ci95(sub_cl[sub_cl["metric"] == "structural_cost"]["value"].to_numpy(dtype=np.float64))
        m2, c2 = _mean_ci95(sub_ci[sub_ci["metric"] == "structural_cost"]["value"].to_numpy(dtype=np.float64))
        cl_sc_means.append(m1)
        cl_sc_cis.append(c1)
        ci_sc_means.append(m2)
        ci_sc_cis.append(c2)

        mi1, mic1 = _mean_ci95(sub_cl[sub_cl["metric"] == "mi_sum"]["value"].to_numpy(dtype=np.float64))
        mi2, mic2 = _mean_ci95(sub_ci[sub_ci["metric"] == "mi_sum"]["value"].to_numpy(dtype=np.float64))
        cl_mi_means.append(mi1)
        cl_mi_cis.append(mic1)
        ci_mi_means.append(mi2)
        ci_mi_cis.append(mic2)

    x = np.arange(len(datasets), dtype=np.float64)
    fig, axes = plt.subplots(1, 3, figsize=(max(12.0, 2.2 * len(datasets) + 6.0), 4.4))

    # Panel (a): Repair cost + Price = BestSplit cost
    ax0 = axes[0]
    ax0.bar(x, repair_means, width=0.55, color="#4c78a8", edgecolor="#222222", label="Repair cost", zorder=3)
    ax0.bar(
        x,
        price_means,
        bottom=repair_means,
        width=0.55,
        color="#f58518",
        edgecolor="#222222",
        label="Structural price",
        zorder=3,
    )
    if any(c > 0.0 for c in best_cis):
        totals = [r + p for r, p in zip(repair_means, price_means)]
        ax0.errorbar(x, totals, yerr=_nonneg_yerr(totals, best_cis), fmt="none", ecolor="#111111", capsize=3, zorder=4)
    ax0.set_title("(a) Repair Cost vs. Price of Structure", fontsize=10.5)
    ax0.set_ylabel("CMI (nats)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(datasets, rotation=20, ha="right")
    ax0.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax0.legend(fontsize=8, frameon=True)

    # Panel (b): ChowLiu vs ChowLiuCI structural_cost
    ax1 = axes[1]
    w = 0.35
    ax1.bar(
        x - w / 2.0,
        cl_sc_means,
        width=w,
        yerr=_nonneg_yerr(cl_sc_means, cl_sc_cis),
        capsize=3,
        color="#72b7b2",
        edgecolor="#222222",
        label="ChowLiu",
        zorder=3,
    )
    ax1.bar(
        x + w / 2.0,
        ci_sc_means,
        width=w,
        yerr=_nonneg_yerr(ci_sc_means, ci_sc_cis),
        capsize=3,
        color="#e45756",
        edgecolor="#222222",
        label="ChowLiu-CI",
        zorder=3,
    )
    ax1.set_title("(b) Tree Structural Cost KL(P || P_T)", fontsize=10.5)
    ax1.set_ylabel("KL Divergence (nats)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=20, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(fontsize=8, frameon=True)

    # Panel (c): ChowLiu vs ChowLiuCI MI sum
    ax2 = axes[2]
    ax2.bar(
        x - w / 2.0,
        cl_mi_means,
        width=w,
        yerr=_nonneg_yerr(cl_mi_means, cl_mi_cis),
        capsize=3,
        color="#72b7b2",
        edgecolor="#222222",
        label="ChowLiu",
        zorder=3,
    )
    ax2.bar(
        x + w / 2.0,
        ci_mi_means,
        width=w,
        yerr=_nonneg_yerr(ci_mi_means, ci_mi_cis),
        capsize=3,
        color="#e45756",
        edgecolor="#222222",
        label="ChowLiu-CI",
        zorder=3,
    )
    ax2.set_title("(c) Tree Total Mutual Information", fontsize=10.5)
    ax2.set_ylabel("Sum of Edge MI (nats)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=20, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(fontsize=8, frameon=True)

    if benchmark is not None:
        fig.suptitle(f"E1 Price of Structure Summary ({benchmark})", fontsize=11.5, y=1.01)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def generate_price_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Read E1 CSV + structures JSON and emit waterfall and summary PDF/PNG figures."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e1.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E1 results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        raise ValueError(f"E1 results CSV is empty: {csv_path}")

    structures = _load_structures(res_dir / "structures")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "price")

    available = sorted(df["dataset"].astype(str).unique())
    target_datasets = (
        [str(d).strip().lower() for d in datasets]
        if datasets is not None
        else available
    )
    missing = [d for d in target_datasets if d not in available]
    if missing:
        raise ValueError(f"Requested dataset(s) {missing} not in {csv_path} (found {available}).")

    outputs: list[Path] = []
    for ds in target_datasets:
        pdf_p, png_p = plot_dataset_waterfall(df, structures, ds, fig_dir)
        outputs.extend([pdf_p, png_p])

    sub_df = df[df["dataset"].astype(str).isin(target_datasets)]
    bms = (
        sorted(sub_df["benchmark"].astype(str).str.upper().unique())
        if "benchmark" in sub_df.columns
        else []
    )
    if len(bms) <= 1:
        sum_pdf, sum_png = plot_price_summary(sub_df, fig_dir)
        outputs.extend([sum_pdf, sum_png])
    else:
        default_bm = "B1" if "B1" in bms else bms[0]
        sum_pdf, sum_png = plot_price_summary(
            sub_df,
            fig_dir,
            benchmark=default_bm,
            stem="price_summary",
        )
        outputs.extend([sum_pdf, sum_png])
        for bm in bms:
            b_pdf, b_png = plot_price_summary(
                sub_df,
                fig_dir,
                benchmark=bm,
                stem=f"price_summary_{bm.lower()}",
            )
            outputs.extend([b_pdf, b_png])
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate E1 price-of-structure waterfall and summary plots."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/journal",
        help="Directory containing e1.csv and structures/*.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Figure output directory (defaults to <results-dir>/figures/price).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Optional comma-separated dataset subset.",
    )
    args = parser.parse_args(argv)
    ds_list = (
        [p.strip() for p in args.datasets.split(",") if p.strip()]
        if args.datasets
        else None
    )
    paths = generate_price_plots(
        args.results_dir,
        out_dir=args.out_dir,
        datasets=ds_list,
    )
    print(f"Generated {len(paths)} plot file(s) in {paths[0].parent}")


if __name__ == "__main__":
    main()
