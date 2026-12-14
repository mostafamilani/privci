"""Waterfall and cross-dataset summary plots for E1 price of structure."""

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
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from privci_j.plots.style import apply_pub_rc, mean_ci95, pretty_dataset_label, save_fig

apply_pub_rc()

_B4_RE = re.compile(r"^b4_a(?P<a>[0-9p]+)_b(?P<b>[0-9p]+)_c(?P<c>[0-9p]+)")


def _pretty_dataset_label(dataset: str) -> str:
    return pretty_dataset_label(dataset)


def _dataset_sort_key(dataset: str) -> tuple[int, float, float, str]:
    low = str(dataset).strip().lower()
    m = _B4_RE.match(low)
    if m:
        a_v = float(m.group("a").replace("p", "."))
        b_v = float(m.group("b").replace("p", "."))
        return (1, a_v, b_v, low)
    return (0, 0.0, 0.0, low)


def _mean_ci95(values: Sequence[float]) -> tuple[float, float]:
    return mean_ci95(values)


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

    # Collapse small tail beyond top-5 contributors so wide real datasets stay crisp
    collapsed_tail = False
    if len(attr_stats) > 6:
        head = attr_stats[:5]
        tail = attr_stats[5:]
        tail_sum = sum(item[1] for item in tail)
        tail_sides = {item[3] for item in tail}
        tail_side = next(iter(tail_sides)) if len(tail_sides) == 1 else "mixed"
        attr_stats = head + [(f"{len(tail)} other attrs", tail_sum, 0.0, tail_side)]
        collapsed_tail = True

    labels: list[str] = ["Repair\nCMI(X;Y|Z)"]
    bottoms: list[float] = [0.0]
    heights: list[float] = [repair_mean]
    cis: list[float] = [repair_ci]
    colors: list[str] = ["#4c78a8"]

    running = repair_mean
    for attr, delta_m, _delta_ci, side in attr_stats:
        if side == "mixed":
            labels.append(f"+ {attr}")
        else:
            labels.append(f"+ {attr}\n({side})")
        bottoms.append(running)
        heights.append(delta_m)
        cis.append(0.0)
        if delta_m <= 1e-12:
            colors.append("#bab0ac")
        elif side == "L":
            colors.append("#f58518")
        elif side == "R":
            colors.append("#54a24b")
        else:
            colors.append("#8c8c8c")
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
    ax.set_xticklabels(labels, fontsize=8.5, rotation=16 if (len(labels) > 6 and not collapsed_tail) else 0, ha="right" if (len(labels) > 6 and not collapsed_tail) else "center")
    ax.set_ylabel("CMI (nats)", fontsize=10)
    ax.set_title(
        f"Structural Price Waterfall: {_pretty_dataset_label(dataset)} (Price = {best_mean - repair_mean:.4f} nats)",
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
    if collapsed_tail:
        legend_handles.append(
            Patch(facecolor="#8c8c8c", edgecolor="#222222", label="Remaining attributes")
        )
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, fontsize=8)
    fig.tight_layout()

    return save_fig(fig, out_dir, f"price_waterfall_{dataset}")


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
    datasets = sorted(sub_df["dataset"].astype(str).unique(), key=_dataset_sort_key)
    if not datasets:
        raise ValueError("No datasets found in E1 CSV.")
    pretty_labels = [_pretty_dataset_label(ds) for ds in datasets]
    has_real = any(not ds.lower().startswith("b4_") for ds in datasets)
    has_syn = any(ds.lower().startswith("b4_") for ds in datasets)
    split_idx = (
        next((i for i, ds in enumerate(datasets) if ds.lower().startswith("b4_")), None)
        if (has_real and has_syn)
        else None
    )

    repair_means, repair_cis = [], []
    price_means, best_cis = [], []
    kl_diff_means, kl_diff_cis = [], []
    mi_ret_means, mi_ret_cis = [], []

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
        kl_cl = sub_cl[sub_cl["metric"] == "structural_cost"][["fold", "value"]].rename(columns={"value": "cl"})
        kl_ci = sub_ci[sub_ci["metric"] == "structural_cost"][["fold", "value"]].rename(columns={"value": "ci"})
        kl_m = kl_cl.merge(kl_ci, on="fold", how="inner")
        if not kl_m.empty:
            diffs = np.maximum(0.0, kl_m["ci"].to_numpy(dtype=np.float64) - kl_m["cl"].to_numpy(dtype=np.float64))
            dm, dc = _mean_ci95(diffs)
        else:
            dm, dc = 0.0, 0.0
        kl_diff_means.append(dm)
        kl_diff_cis.append(dc)

        mi_cl = sub_cl[sub_cl["metric"] == "mi_sum"][["fold", "value"]].rename(columns={"value": "cl"})
        mi_ci = sub_ci[sub_ci["metric"] == "mi_sum"][["fold", "value"]].rename(columns={"value": "ci"})
        mi_m = mi_cl.merge(mi_ci, on="fold", how="inner")
        if not mi_m.empty:
            denom = np.maximum(1e-12, mi_m["cl"].to_numpy(dtype=np.float64))
            pcts = np.clip(100.0 * mi_m["ci"].to_numpy(dtype=np.float64) / denom, 0.0, 100.0)
            rm, rc = _mean_ci95(pcts)
        else:
            rm, rc = 100.0, 0.0
        mi_ret_means.append(rm)
        mi_ret_cis.append(rc)

    x = np.arange(len(datasets), dtype=np.float64)
    fig, axes = plt.subplots(1, 3, figsize=(max(12.2, 2.2 * len(datasets) + 6.2), 4.4))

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
    totals = [r + p for r, p in zip(repair_means, price_means)]
    if any(c > 0.0 for c in best_cis):
        ax0.errorbar(x, totals, yerr=_nonneg_yerr(totals, best_cis), fmt="none", ecolor="#111111", capsize=3, zorder=4)
    y0_top = max(totals + [1e-4])
    for xi, r_v, tot_v, ci_v in zip(x, repair_means, totals, best_cis):
        if r_v > 1e-4 and tot_v > r_v * 1.15:
            ax0.text(
                xi,
                tot_v + ci_v + 0.02 * y0_top,
                f"×{tot_v / r_v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#333333",
            )
    ax0.set_ylim(0.0, y0_top * 1.18)
    ax0.set_title("(a) Repair Cost vs. Price of Structure", fontsize=10.5)
    ax0.set_ylabel("CMI (nats)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(pretty_labels, rotation=22, ha="right")
    ax0.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    if split_idx is not None:
        ax0.axvline(split_idx - 0.5, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax0.legend(fontsize=8, frameon=True)

    # Panel (b): Structural Tree KL Overhead (ChowLiu-CI minus ChowLiu)
    ax1 = axes[1]
    ax1.bar(
        x,
        kl_diff_means,
        width=0.55,
        yerr=_nonneg_yerr(kl_diff_means, kl_diff_cis),
        capsize=3,
        color="#e45756",
        edgecolor="#222222",
        label=r"$\Delta \mathrm{KL}$ (CL-CI $-$ CL)",
        zorder=3,
    )
    y1_top = max(kl_diff_means + [1e-4])
    for xi, dm, dc in zip(x, kl_diff_means, kl_diff_cis):
        ax1.text(xi, dm + dc + 0.02 * y1_top, f"+{dm:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_ylim(0.0, y1_top * 1.20)
    ax1.set_title("(b) Tree Structural KL Overhead", fontsize=10.5)
    ax1.set_ylabel(r"$\mathrm{KL}(P \| P_{\mathrm{CL\text{-}CI}}) - \mathrm{KL}(P \| P_{\mathrm{CL}})$ (nats)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pretty_labels, rotation=22, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    if split_idx is not None:
        ax1.axvline(split_idx - 0.5, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    # Panel (c): % Mutual Information Retained by ChowLiu-CI
    ax2 = axes[2]
    ax2.bar(
        x,
        mi_ret_means,
        width=0.55,
        yerr=_nonneg_yerr(mi_ret_means, mi_ret_cis),
        capsize=3,
        color="#72b7b2",
        edgecolor="#222222",
        zorder=3,
    )
    ax2.axhline(100.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7, label="Unconstrained (100%)", zorder=2)
    for xi, rm, rc in zip(x, mi_ret_means, mi_ret_cis):
        ax2.text(xi, min(109.0, rm + rc + 1.8), f"{rm:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_ylim(0.0, 114.0)
    ax2.set_title("(c) Tree Mutual Information Retained", fontsize=10.5)
    ax2.set_ylabel(r"$\mathrm{MI}_{\mathrm{sum}}(\mathrm{ChowLiu\text{-}CI})\ /\ \mathrm{MI}_{\mathrm{sum}}(\mathrm{ChowLiu})$ (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pretty_labels, rotation=22, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    if split_idx is not None:
        ax2.axvline(split_idx - 0.5, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax2.legend(fontsize=8, loc="lower left", frameon=True)

    if benchmark is not None:
        fig.suptitle(f"Price of Undirected Structure Summary ({benchmark})", fontsize=11.5, y=1.01)
    fig.tight_layout()
    return save_fig(fig, out_dir, stem)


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
