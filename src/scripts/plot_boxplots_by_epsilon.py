#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate seaborn boxplots by epsilon for selected metrics "
            "from evaluation CSV."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/evaluation_all_no_w.csv"),
        help="Input evaluation CSV (default: results/evaluation_all_no_w.csv)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/plots_boxplots"),
        help="Directory to save output plots",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["MST", "PreFair", "PrivCI"],
        help="Methods to include (default: MST PreFair PrivCI)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="pdf",
        choices=["png", "pdf", "svg"],
        help="Plot file format",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="DPI for raster output",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional single dataset to plot (default: all datasets separately)",
    )
    return parser.parse_args()


def ensure_required_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")


def resolve_methods(df: pd.DataFrame, requested: list[str]) -> tuple[list[str], dict[str, str]]:
    aliases = {
        "PrivCI": ["PrivCIG"],
        "PreFair": ["PreFairG"],
    }
    label_overrides = {
        "PrivCIG": "PrivCI",
        "PreFairG": "PreFair",
    }
    available = set(df["method"].dropna().unique().tolist())
    resolved = []
    display_map: dict[str, str] = {}
    for m in requested:
        if m in available:
            resolved.append(m)
            display_map[m] = label_overrides.get(m, m)
            continue
        for alt in aliases.get(m, []):
            if alt in available:
                resolved.append(alt)
                display_map[alt] = label_overrides.get(alt, m)
                break
    return resolved, display_map


def darken_color(color, factor: float = 0.6):
    r, g, b, *_ = mcolors.to_rgba(color)
    return (r * factor, g * factor, b * factor)


def sci_tick_formatter(val, pos):
    if val <= 0:
        return ""
    if np.isclose(val, 1.0):
        return "1"
    return f"{val:.0e}"


def readable_log_ticks_from_limits(ymin: float, ymax: float, max_ticks: int = 5) -> list[float]:
    if not np.isfinite(ymin) or ymin <= 0 or not np.isfinite(ymax) or ymax <= ymin:
        return [1e-6, 1e-4, 1e-2, 1]

    lo_exp = float(np.log10(ymin))
    hi_exp = float(np.log10(ymax))
    span = hi_exp - lo_exp

    if span <= 3.0:
        ticks = np.geomspace(ymin, ymax, num=max_ticks).tolist()
    else:
        exp_lo_i = int(np.ceil(lo_exp))
        exp_hi_i = int(np.floor(hi_exp))
        decade_ticks = [10.0 ** e for e in range(exp_lo_i, exp_hi_i + 1)]
        if len(decade_ticks) > max_ticks:
            idx = np.linspace(0, len(decade_ticks) - 1, num=max_ticks, dtype=int)
            decade_ticks = [decade_ticks[i] for i in idx]
        ticks = [ymin, *decade_ticks, ymax]

    ticks = [ymin, *ticks, ymax]
    ticks = sorted({float(t) for t in ticks if ymin <= t <= ymax and t > 0})
    if len(ticks) < 3:
        ticks = np.geomspace(ymin, ymax, num=3).tolist()
    return ticks


def tight_log_limits(values: pd.Series) -> tuple[float, float]:
    positive = pd.to_numeric(values, errors="coerce")
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if positive.empty:
        return 1e-12, 1.0

    log_vals = np.log10(positive.to_numpy())
    q1, q3 = np.quantile(log_vals, [0.25, 0.75])
    iqr = q3 - q1

    if iqr > 0:
        whisk_low_log = max(float(log_vals.min()), float(q1 - 1.5 * iqr))
        whisk_high_log = min(float(log_vals.max()), float(q3 + 1.5 * iqr))
    else:
        q10, q90 = np.quantile(log_vals, [0.10, 0.90])
        whisk_low_log = float(q10)
        whisk_high_log = float(q90)

    if whisk_high_log - whisk_low_log < 0.20:
        q10, q90 = np.quantile(log_vals, [0.10, 0.90])
        whisk_low_log = min(whisk_low_log, float(q10))
        whisk_high_log = max(whisk_high_log, float(q90))

    if whisk_high_log <= whisk_low_log:
        center = float(np.median(log_vals))
        whisk_low_log = center - 0.15
        whisk_high_log = center + 0.15

    pad_decades = 0.04
    ymin = max(1e-12, 10.0 ** (whisk_low_log - pad_decades))
    ymax = 10.0 ** (whisk_high_log + pad_decades)

    if ymin >= ymax:
        ymin = max(1e-12, float(positive.min()) / 2.0)
        ymax = float(positive.max()) * 2.0

    return ymin, ymax


def log_limits_from_artists(ax: plt.Axes) -> tuple[float, float] | None:
    ys: list[float] = []
    for line in ax.lines:
        ydata = np.asarray(line.get_ydata(), dtype=float)
        good = ydata[np.isfinite(ydata) & (ydata > 0)]
        if good.size:
            ys.extend(good.tolist())

    if not ys:
        return None

    low = float(min(ys))
    high = float(max(ys))
    if not np.isfinite(low) or not np.isfinite(high) or low <= 0:
        return None

    if np.isclose(low, high):
        return max(1e-12, low / 1.05), high * 1.05

    pad_decades = 0.008
    ymin = max(1e-12, 10.0 ** (np.log10(low) - pad_decades))
    ymax = 10.0 ** (np.log10(high) + pad_decades)
    if ymin >= ymax:
        return None
    return ymin, ymax


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)

    metrics = {
        "auc_lr": ("AUC", "auc_boxplot_by_epsilon"),
        "kl": ("KL", "kl_boxplot_by_epsilon"),
        "tvd": ("TV", "tv_boxplot_by_epsilon"),
        "cmi": ("CMI", "cmi_boxplot_by_epsilon"),
        "mst_proxy_mi_sum": ("q (MI proxy)", "proxy_mi_sum_boxplot_by_epsilon"),
        "eo_lr": ("EO", "eo_boxplot_by_epsilon"),
    }

    required_cols = ["dataset", "epsilon", "method", *metrics.keys()]
    ensure_required_columns(df, required_cols)

    # Keep only requested methods (with aliases) and finite epsilon
    resolved_methods, display_map = resolve_methods(df, args.methods)
    plot_df = df[df["method"].isin(resolved_methods)].copy()
    if args.dataset is not None:
        plot_df = plot_df[plot_df["dataset"] == args.dataset].copy()
    plot_df = plot_df[plot_df["epsilon"].notna()].copy()
    plot_df["epsilon"] = pd.to_numeric(plot_df["epsilon"], errors="coerce")
    plot_df = plot_df[plot_df["epsilon"].notna()].copy()

    if plot_df.empty:
        raise ValueError("No rows left after filtering methods/epsilon.")

    plot_df["method_display"] = plot_df["method"].map(display_map).fillna(plot_df["method"])

    args.output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.8,
            "grid.color": "#B0B0B0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
        }
    )

    cm_to_in = 1.0 / 2.54
    fig_w, fig_h = 12.0 * cm_to_in, 10.0 * cm_to_in

    datasets = sorted(plot_df["dataset"].dropna().unique().tolist())

    for ds in datasets:
        ds_df = plot_df[plot_df["dataset"] == ds].copy()
        eps_sorted = sorted(ds_df["epsilon"].unique().tolist())
        ds_df["epsilon_str"] = pd.Categorical(
            ds_df["epsilon"].map(lambda x: f"{x:g}"),
            categories=[f"{e:g}" for e in eps_sorted],
            ordered=True,
        )
        for metric_idx, (metric_col, (ylabel, stem)) in enumerate(metrics.items()):
            metric_df = ds_df[["epsilon_str", "method_display", metric_col]].dropna().copy()
            if metric_df.empty:
                print(f"[WARN] No data for dataset='{ds}' metric='{metric_col}', skipping.")
                continue

            y_col = metric_col
            if metric_col in {"kl", "tvd", "cmi", "mst_proxy_mi_sum"}:
                y_col = f"{metric_col}_plot"
                metric_df[y_col] = metric_df[metric_col].clip(lower=1e-12)

            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            palette = sns.color_palette(n_colors=len(args.methods))
            sns.boxplot(
                data=metric_df,
                x="epsilon_str",
                y=y_col,
                hue="method_display",
                hue_order=args.methods,
                palette=palette,
                ax=ax,
                width=0.84,
                gap=0.16,
                linewidth=1.0,
                showfliers=False,
            )

            # Darker border in same hue as fill color for each box
            box_patches = [p for p in ax.patches if hasattr(p, "get_facecolor")]
            for patch in box_patches:
                fc = patch.get_facecolor()
                patch.set_edgecolor(darken_color(fc, factor=0.55))
                patch.set_linewidth(1.2)

            ax.set_xlabel(r"$\epsilon$")
            ax.set_ylabel(ylabel)

            if metric_col in {"kl", "tvd", "cmi", "mst_proxy_mi_sum"}:
                ax.set_yscale("log")
                artist_limits = log_limits_from_artists(ax)
                if artist_limits is not None:
                    ymin, ymax = artist_limits
                else:
                    ymin, ymax = tight_log_limits(metric_df[y_col])

                if ds == "dutch" and metric_col in {"kl", "tvd"}:
                    dutch_vals = pd.to_numeric(metric_df[y_col], errors="coerce")
                    dutch_vals = dutch_vals[np.isfinite(dutch_vals) & (dutch_vals > 0)]
                    if len(dutch_vals) >= 4:
                        dutch_log = np.log10(dutch_vals.to_numpy())
                        lo = float(np.quantile(dutch_log, 0.35))
                        hi = float(np.quantile(dutch_log, 0.65))
                        if hi - lo < 0.10:
                            lo = float(np.quantile(dutch_log, 0.30))
                            hi = float(np.quantile(dutch_log, 0.70))
                        if hi > lo:
                            ymin = max(1e-12, 10.0 ** (lo - 0.0025))
                            ymax = 10.0 ** (hi + 0.0025)

                ax.set_ylim(ymin, ymax)
                ax.margins(y=0)
                ticks = readable_log_ticks_from_limits(ymin, ymax, max_ticks=4)
                ax.set_yticks(ticks)
                ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
                ax.yaxis.set_minor_locator(mticker.NullLocator())
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(sci_tick_formatter))
            else:
                ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:g}"))

            if metric_col == "eo_lr":
                ax.legend(
                    title="Method",
                    loc="best",
                    frameon=True,
                )
            else:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()

            ax.grid(True, axis="both", color="#B0B0B0", linewidth=0.6)
            for side in ["top", "right", "bottom", "left"]:
                spine = ax.spines[side]
                spine.set_visible(True)
                spine.set_color("#222222")
                spine.set_linewidth(0.8)

            out_path = args.output_dir / f"{ds}_{stem}.{args.format}"
            fig.tight_layout()
            fig.savefig(out_path, dpi=args.dpi if args.format == "png" else None)
            plt.close(fig)
            print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
