"""E6 figures: win/tie/loss summary bars and normalized method-rank heatmaps on B1."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privci_j.plots.plot_crossover import _METHOD_LABELS


def _save_fig(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    *,
    extra_artists: Sequence[Any] | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.10}
    if extra_artists:
        save_kwargs["bbox_extra_artists"] = list(extra_artists)
    fig.savefig(pdf_path, **save_kwargs)
    fig.savefig(png_path, dpi=200, **save_kwargs)
    plt.close(fig)
    return pdf_path, png_path


def _short_label(method: str) -> str:
    return _METHOD_LABELS.get(method, method).replace(" (struct)", "").replace(" (d-sep)", "")


def plot_e6_win_tie_loss(
    wilcoxon_df: pd.DataFrame,
    *,
    out_dir: Path,
    granularity: str = "unit",
) -> list[Path]:
    """Plot horizontal 100%-stacked Win/Tie/Loss bar charts across key E6 metrics."""
    if wilcoxon_df.empty:
        return []

    chosen_gran = granularity
    avail_grans = set(wilcoxon_df["granularity"].astype(str).unique())
    if chosen_gran not in avail_grans:
        for cand in ("unit", "fold_agg", "cell_agg", "per_dataset_unit"):
            if cand in avail_grans:
                chosen_gran = cand
                break

    sub = wilcoxon_df[wilcoxon_df["granularity"].astype(str) == chosen_gran]
    if chosen_gran == "per_dataset_unit" and not sub.empty:
        # Aggregate per-dataset counts if only per_dataset_unit is present
        sub = (
            sub.groupby(
                ["method_a", "method_b", "metric", "metric_key", "metric_label"],
                as_index=False,
            )
            .agg(
                wins=("wins", "sum"),
                ties=("ties", "sum"),
                losses=("losses", "sum"),
                n_pairs=("n_pairs", "sum"),
                p_better_holm=("p_better_holm", "min"),
                decision=("decision", "first"),
            )
        )

    key_metrics = [
        ("table_cmi", "main", "Table CMI"),
        ("tvd_k", "2", "2-way TVD"),
        ("tvd_to_opt", "2", "TVD to OptRepair"),
        ("auc", "lr", "AUC (LR)"),
        ("eo_gap", "lr", "EO Gap (LR)"),
    ]
    present_metrics = [
        km
        for km in key_metrics
        if not sub[(sub["metric"] == km[0]) & (sub["metric_key"] == km[1])].empty
    ]
    if not present_metrics:
        return []

    outputs: list[Path] = []
    n_panels = len(present_metrics)
    n_cols = min(3, n_panels)
    n_rows = int(np.ceil(n_panels / float(n_cols)))
    n_comps = max(1, int(sub[["method_a", "method_b"]].drop_duplicates().shape[0]))
    fig_h = max(3.6, 0.34 * n_comps * n_rows + 1.4)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.4 * n_cols, fig_h), squeeze=False)
    flat_axes = axes.ravel()

    for ax, (m_name, m_key, m_title) in zip(flat_axes, present_metrics):
        m_df = sub[(sub["metric"] == m_name) & (sub["metric_key"] == m_key)].copy()
        m_df = m_df.sort_values(by=["method_a", "method_b"], ascending=[True, True], kind="mergesort")
        y_pos = np.arange(len(m_df), dtype=np.float64)

        tot = np.maximum(1.0, m_df["n_pairs"].to_numpy(dtype=np.float64))
        w_pct = 100.0 * m_df["wins"].to_numpy(dtype=np.float64) / tot
        t_pct = 100.0 * m_df["ties"].to_numpy(dtype=np.float64) / tot
        l_pct = 100.0 * m_df["losses"].to_numpy(dtype=np.float64) / tot

        ax.barh(y_pos, w_pct, color="#54a24b", edgecolor="#222222", linewidth=0.5, label="Win")
        ax.barh(y_pos, t_pct, left=w_pct, color="#bab0ac", edgecolor="#222222", linewidth=0.5, label="Tie")
        ax.barh(
            y_pos,
            l_pct,
            left=w_pct + t_pct,
            color="#e45756",
            edgecolor="#222222",
            linewidth=0.5,
            label="Loss",
        )

        labels = [
            f"{_short_label(str(r['method_a']))} vs {_short_label(str(r['method_b']))}"
            for _, r in m_df.iterrows()
        ]
        for idx_r, (_, r) in enumerate(m_df.iterrows()):
            p_h = float(r["p_better_holm"])
            star = "**" if p_h < 0.01 else ("*" if p_h < 0.05 else "")
            wtl_txt = f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}{star}"
            ax.text(101.5, float(idx_r), wtl_txt, va="center", ha="left", fontsize=7.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 126.0)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Paired units (%)", fontsize=8.5)
        ax.set_title(m_title, fontsize=10)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    for ax in flat_axes[n_panels:]:
        ax.axis("off")

    handles, lbls = flat_axes[0].get_legend_handles_labels()
    sup = fig.suptitle(
        f"E6 Pairwise Win / Tie / Loss Summary ({chosen_gran}; * p_Holm<0.05, ** p_Holm<0.01)",
        fontsize=11,
        y=0.99,
    )
    leg = fig.legend(
        handles,
        lbls,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))
    outputs.extend(_save_fig(fig, out_dir, f"e6_win_tie_loss_{chosen_gran}", extra_artists=[sup, leg]))
    return outputs


def plot_e6_metric_heatmap(
    summary_df: pd.DataFrame,
    *,
    out_dir: Path,
) -> list[Path]:
    """Plot average method rank across (dataset, eps) for key B1 metrics."""
    if summary_df.empty:
        return []

    metric_specs = [
        ("table_cmi", "main", "Table CMI", "lower"),
        ("tvd_k", "2", "2-TVD", "lower"),
        ("tvd_to_opt", "2", "TVD-Opt", "lower"),
        ("workload_err", "all", "Workload", "lower"),
        ("auc", "lr", "AUC (LR)", "higher"),
        ("dp_gap", "lr", "DP Gap", "lower"),
        ("eo_gap", "lr", "EO Gap", "lower"),
    ]
    present = [
        ms
        for ms in metric_specs
        if not summary_df[
            (summary_df["metric"] == ms[0]) & (summary_df["metric_key"] == ms[1])
        ].empty
    ]
    if not present:
        return []

    methods = sorted(summary_df["method"].astype(str).unique().tolist())
    mat = np.full((len(methods), len(present)), np.nan, dtype=np.float64)

    for col_idx, (m_name, m_key, _, direction) in enumerate(present):
        sub = summary_df[
            (summary_df["metric"] == m_name) & (summary_df["metric_key"] == m_key)
        ].copy()
        asc = direction == "lower"
        sub["rank"] = sub.groupby(["dataset", "eps"])["mean"].rank(
            ascending=asc, method="average"
        )
        mean_ranks = sub.groupby("method")["rank"].mean()
        for row_idx, method in enumerate(methods):
            if method in mean_ranks.index:
                mat[row_idx, col_idx] = float(mean_ranks.loc[method])

    fig_h = max(4.2, 0.36 * len(methods) + 1.5)
    fig, ax = plt.subplots(figsize=(max(6.8, 1.05 * len(present) + 2.2), fig_h))
    masked = np.ma.masked_invalid(mat)
    cmap = plt.get_cmap("YlGnBu_r").with_extremes(bad="#eeeeee")
    im = ax.imshow(masked, cmap=cmap, aspect="auto")

    ax.set_xticks(np.arange(len(present)))
    ax.set_xticklabels([ms[2] for ms in present], rotation=25, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([_METHOD_LABELS.get(m, m) for m in methods], fontsize=8.5)

    for i in range(len(methods)):
        for j in range(len(present)):
            val = mat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, color="#111111")

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean Rank Across (Dataset, eps) — Lower is Better", fontsize=8.5)
    ax.set_title("E6 End-to-End B1 Method Rank Summary", fontsize=11)
    fig.tight_layout()
    return list(_save_fig(fig, out_dir, "e6_method_rank_heatmap"))


def generate_e6_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """Read e6_wilcoxon.csv and e6_summary.csv and export PDF + PNG figures."""
    res_dir = Path(results_dir)
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "e6")
    outputs: list[Path] = []

    wil_path = res_dir / "e6_wilcoxon.csv"
    if wil_path.is_file():
        wil_df = pd.read_csv(wil_path, encoding="utf-8")
        for gran in ("fold_agg", "unit"):
            if (wil_df["granularity"].astype(str) == gran).any():
                outputs.extend(plot_e6_win_tie_loss(wil_df, out_dir=fig_dir, granularity=gran))
                break
        else:
            outputs.extend(plot_e6_win_tie_loss(wil_df, out_dir=fig_dir))

    sum_path = res_dir / "e6_summary.csv"
    if sum_path.is_file():
        sum_df = pd.read_csv(sum_path, encoding="utf-8")
        outputs.extend(plot_e6_metric_heatmap(sum_df, out_dir=fig_dir))

    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E6 summary figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)

    paths = generate_e6_plots(args.results_dir, out_dir=args.out_dir)
    print(f"Generated {len(paths)} E6 plot files.")


if __name__ == "__main__":
    main()
