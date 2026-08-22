#!/usr/bin/env python3
from __future__ import annotations

import argparse
import colorsys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot per-dataset fairness-utility Pareto trajectories: "
            "x=CMI, y=AUC, with epsilon-dependent shading per method."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/evaluation_all_no_w.csv"),
        help="Input evaluation CSV",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/plots_pareto"),
        help="Output directory for Pareto plots",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["MST", "PreFairG", "PrivCI"],
        help="Methods to include",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional single dataset to plot",
    )
    parser.add_argument(
        "--format",
        choices=["pdf", "png", "svg"],
        default="pdf",
        help="Output format",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="DPI for raster output",
    )
    return parser.parse_args()


def ensure_required_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")


def resolve_methods(df: pd.DataFrame, requested: list[str]) -> tuple[list[str], dict[str, str]]:
    aliases = {
        "PrivCI": ["PrivCIG"],
    }
    available = set(df["method"].dropna().unique().tolist())
    resolved = []
    display_map: dict[str, str] = {}
    for m in requested:
        if m in available:
            resolved.append(m)
            display_map[m] = m
            continue
        for alt in aliases.get(m, []):
            if alt in available:
                resolved.append(alt)
                display_map[alt] = m
                break
    return resolved, display_map


def shade_by_epsilon(base_color, rank: int, total: int):
    """Low epsilon -> lighter, high epsilon -> darker/saturated."""
    rgb = mcolors.to_rgb(base_color)
    h, l, s = colorsys.rgb_to_hls(*rgb)
    if total <= 1:
        t = 1.0
    else:
        t = rank / (total - 1)

    # Lighter for small epsilon, darker for large epsilon
    new_l = 0.86 - 0.42 * t
    new_s = min(1.0, 0.35 + 0.55 * t)
    return colorsys.hls_to_rgb(h, max(0.0, min(1.0, new_l)), max(0.0, min(1.0, new_s)))


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)
    ensure_required_columns(df, ["dataset", "method", "epsilon", "cmi", "auc_lr"])

    resolved_methods, display_map = resolve_methods(df, args.methods)
    plot_df = df[df["method"].isin(resolved_methods)].copy()
    if args.dataset is not None:
        plot_df = plot_df[plot_df["dataset"] == args.dataset].copy()

    plot_df["epsilon"] = pd.to_numeric(plot_df["epsilon"], errors="coerce")
    plot_df = plot_df.dropna(subset=["epsilon", "cmi", "auc_lr"]).copy()

    if plot_df.empty:
        raise ValueError("No rows left after filtering methods/dataset/required metrics.")

    # Aggregate over folds first
    plot_df["method_display"] = plot_df["method"].map(display_map).fillna(plot_df["method"])
    agg = (
        plot_df.groupby(["dataset", "method", "method_display", "epsilon"], as_index=False)[["cmi", "auc_lr"]]
        .mean()
        .sort_values(["dataset", "method_display", "epsilon"])
    )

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

    method_palette = dict(zip(args.methods, sns.color_palette(n_colors=len(args.methods))))

    datasets = sorted(agg["dataset"].unique().tolist())
    for ds in datasets:
        ds_df = agg[agg["dataset"] == ds].copy()
        eps_sorted = sorted(ds_df["epsilon"].unique().tolist())
        eps_rank = {e: i for i, e in enumerate(eps_sorted)}

        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        for method in args.methods:
            mdf = ds_df[ds_df["method_display"] == method].sort_values("epsilon")
            if mdf.empty:
                continue

            base = method_palette[method]

            # Method trajectory line
            ax.plot(
                mdf["cmi"],
                mdf["auc_lr"],
                color=base,
                linewidth=1.6,
                alpha=0.9,
                label=method,
                zorder=2,
            )

            # Epsilon-colored points + small epsilon labels
            for _, row in mdf.iterrows():
                rank = eps_rank[row["epsilon"]]
                col = shade_by_epsilon(base, rank, len(eps_sorted))
                ax.scatter(
                    row["cmi"],
                    row["auc_lr"],
                    s=34,
                    color=col,
                    edgecolor=mcolors.to_rgb(base),
                    linewidth=0.8,
                    zorder=3,
                )
                ax.annotate(
                    f"{row['epsilon']:g}",
                    (row["cmi"], row["auc_lr"]),
                    textcoords="offset points",
                    xytext=(3, 3),
                    fontsize=7,
                    color="#222222",
                )

        ax.set_xlabel("CMI")
        ax.set_ylabel("AUC")

        ax.grid(True, axis="both", color="#B0B0B0", linewidth=0.6)
        for side in ["top", "right", "bottom", "left"]:
            spine = ax.spines[side]
            spine.set_visible(True)
            spine.set_color("#222222")
            spine.set_linewidth(0.8)

        # Keep legend once per figure (methods only)
        ax.legend(title="Method", loc="best")

        out_path = args.output_dir / f"{ds}_pareto_cmi_auc.{args.format}"
        fig.tight_layout()
        fig.savefig(out_path, dpi=args.dpi if args.format == "png" else None)
        plt.close(fig)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
