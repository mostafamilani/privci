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

from privci_j.plots.plot_crossover import _METHOD_LABELS, _text_color_for_bg
from privci_j.plots.style import apply_pub_rc, maybe_suptitle, save_fig as _save_fig, short_method_label

apply_pub_rc()


def _short_label(method: str) -> str:
    return short_method_label(method)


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
        ("table_cmi", "main", "Table CMI (lower better)"),
        ("tvd_to_opt", "2", "TVD to OptRepair (lower better)"),
        ("auc", "lr", "AUC LogReg (higher better)"),
        ("eo_gap", "lr", "EO Gap LogReg (lower better)"),
    ]
    present_metrics = [
        km
        for km in key_metrics
        if not sub[(sub["metric"] == km[0]) & (sub["metric_key"] == km[1])].empty
    ]
    if not present_metrics:
        return []

    # Curate core hypothesis-driven pairs (within-family struct vs repair/decouple + vs prior work)
    curated_pairs = {
        ("privci_aim", "aim+repair"),
        ("privci_aim", "aim+decouple"),
        ("privci_aim", "prefair_g"),
        ("privci_aim", "privcir"),
        ("privci_mst", "mst+repair"),
        ("privci_mst", "mst+decouple"),
        ("privci_mst", "prefair_g"),
        ("privci_mst", "privcir"),
        ("privci_privbayes", "privbayes+repair"),
        ("privci_privbayes", "privbayes+decouple"),
    }
    sub_pairs = {
        (str(a), str(b))
        for a, b in sub[["method_a", "method_b"]].drop_duplicates().itertuples(index=False, name=None)
    }
    if sub_pairs & curated_pairs:
        sub = sub[
            [
                (str(a), str(b)) in curated_pairs
                for a, b in zip(sub["method_a"], sub["method_b"])
            ]
        ].copy()

    outputs: list[Path] = []
    n_panels = len(present_metrics)
    n_cols = 2 if n_panels >= 4 else n_panels
    n_rows = int(np.ceil(n_panels / float(n_cols)))
    n_comps = max(1, int(sub[["method_a", "method_b"]].drop_duplicates().shape[0]))
    fig_h = max(3.8, 0.34 * n_comps * n_rows + 1.5)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.8 * n_cols, fig_h), squeeze=False)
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
    has_sig = bool((sub["p_better_holm"].astype(float) < 0.05).any()) if not sub.empty else False
    sig_note = "; * p_Holm<0.05, ** p_Holm<0.01" if has_sig else ""
    sup = maybe_suptitle(
        fig,
        f"Pairwise Win / Tie / Loss Summary ({chosen_gran}{sig_note})",
        fontsize=11,
        y=0.99,
    )
    extra_wtl: list[Any] = [sup] if sup is not None else []
    leg = fig.legend(
        handles,
        lbls,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )
    extra_wtl.append(leg)
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.94 if sup is not None else 0.99))
    outputs.extend(_save_fig(fig, out_dir, f"e6_win_tie_loss_{chosen_gran}", extra_artists=extra_wtl))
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
        ("table_cmi", "main", "CI Cert.", "lower"),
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
        if (ms[0] == "table_cmi")
        or not summary_df[
            (summary_df["metric"] == ms[0]) & (summary_df["metric_key"] == ms[1])
        ].empty
    ]
    if not present:
        return []

    order_pref = [
        "privci_aim",
        "aim+repair",
        "aim+decouple",
        "privci_mst",
        "mst+repair",
        "mst+decouple",
        "privci_privbayes",
        "privbayes+repair",
        "privbayes+decouple",
        "prefair_g",
        "privcir",
        # Unconstrained reference methods placed cleanly at bottom
        "aim",
        "mst",
        "privbayes",
    ]
    unconstrained_set = {"aim", "mst", "privbayes"}
    rank = {m: i for i, m in enumerate(order_pref)}
    methods = sorted(
        summary_df["method"].astype(str).unique().tolist(),
        key=lambda m: (rank.get(m, 999), m),
    )
    constrained_methods = [m for m in methods if m not in unconstrained_set]
    has_constrained = len(constrained_methods) > 0

    mat = np.full((len(methods), len(present)), np.nan, dtype=np.float64)
    cert_labels: list[str] = []
    cert_colors: list[str] = []
    has_cert_col = present[0][0] == "table_cmi"
    if has_cert_col:
        mod_sub = summary_df[summary_df["metric"] == "model_cmi"]
        for m in methods:
            if m in unconstrained_set or m == "privcir":
                cert_labels.append("✗")
                cert_colors.append("#fadbd8")
            elif m.endswith("+repair") or m.endswith("+decouple"):
                cert_labels.append("≈ floor")
                cert_colors.append("#d6eaf8")
            else:
                m_cmi = mod_sub[mod_sub["method"].astype(str) == m]["mean"]
                if not m_cmi.empty and float(m_cmi.max()) > 1e-8:
                    cert_labels.append("✗")
                    cert_colors.append("#fadbd8")
                else:
                    cert_labels.append("✓ (0)")
                    cert_colors.append("#d5f5e3")

    for col_idx, (m_name, m_key, _, direction) in enumerate(present):
        if m_name == "table_cmi":
            continue
        sub = summary_df[
            (summary_df["metric"] == m_name) & (summary_df["metric_key"] == m_key)
        ].copy()
        asc = direction == "lower"
        if has_constrained:
            c_sub = sub[sub["method"].astype(str).isin(constrained_methods)].copy()
            c_sub["rank"] = c_sub.groupby(["dataset", "eps"])["mean"].rank(
                ascending=asc, method="average"
            )
            c_ranks = c_sub.groupby("method")["rank"].mean()
            for row_idx, method in enumerate(methods):
                if method in c_ranks.index:
                    mat[row_idx, col_idx] = float(c_ranks.loc[method])
                elif method in unconstrained_set:
                    # Reference rank against the unconstrained-included pool for context
                    u_sub = sub.copy()
                    u_sub["rank"] = u_sub.groupby(["dataset", "eps"])["mean"].rank(
                        ascending=asc, method="average"
                    )
                    u_ranks = u_sub.groupby("method")["rank"].mean()
                    if method in u_ranks.index:
                        mat[row_idx, col_idx] = float(u_ranks.loc[method])
        else:
            sub["rank"] = sub.groupby(["dataset", "eps"])["mean"].rank(
                ascending=asc, method="average"
            )
            mean_ranks = sub.groupby("method")["rank"].mean()
            for row_idx, method in enumerate(methods):
                if method in mean_ranks.index:
                    mat[row_idx, col_idx] = float(mean_ranks.loc[method])

    fig_h = max(4.2, 0.36 * len(methods) + 1.5)
    fig, ax = plt.subplots(figsize=(max(6.8, 1.08 * len(present) + 2.4), fig_h))
    masked = np.ma.masked_invalid(mat)
    cmap = plt.get_cmap("YlGnBu_r").with_extremes(bad="#eeeeee")
    im = ax.imshow(masked, cmap=cmap, aspect="auto")

    if has_cert_col:
        from matplotlib.patches import Rectangle

        for i, (c_lbl, c_bg) in enumerate(zip(cert_labels, cert_colors)):
            ax.add_patch(
                Rectangle((-0.5, i - 0.5), 1.0, 1.0, facecolor=c_bg, edgecolor="none", zorder=2)
            )
            ax.text(
                0,
                i,
                c_lbl,
                ha="center",
                va="center",
                fontsize=8.0,
                color="#111111",
                fontweight="bold",
                zorder=3,
            )

    ax.set_xticks(np.arange(len(present)))
    ax.set_xticklabels([ms[2] for ms in present], rotation=25, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(len(methods)))
    y_labels = [
        (f"{_METHOD_LABELS.get(m, m)} [ref]" if m in unconstrained_set and has_constrained else _METHOD_LABELS.get(m, m))
        for m in methods
    ]
    ax.set_yticklabels(y_labels, fontsize=8.5)

    def _fam(m: str) -> str:
        low = m.lower()
        if low in unconstrained_set and has_constrained:
            return "unconstrained_ref"
        if "aim" in low:
            return "aim"
        if "mst" in low:
            return "mst"
        if "privbayes" in low:
            return "privbayes"
        return "other"

    for r_i in range(1, len(methods)):
        f_prev = _fam(methods[r_i - 1])
        f_cur = _fam(methods[r_i])
        if f_cur != f_prev:
            is_ref_border = f_cur == "unconstrained_ref"
            ax.axhline(
                r_i - 0.5,
                color="#222222" if is_ref_border else "white",
                linestyle="--" if is_ref_border else "-",
                linewidth=1.8 if is_ref_border else 2.0,
            )
    # Visual dividers between CI, Fidelity, and Downstream metric groups
    ax.axvline(0.5, color="white", linewidth=2.0)
    if len(present) > 4:
        ax.axvline(3.5, color="white", linewidth=2.0)

    for i in range(len(methods)):
        for j in range(len(present)):
            val = mat[i, j]
            if np.isfinite(val):
                cell_col = cmap(im.norm(val))
                ax.text(
                    j,
                    i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=_text_color_for_bg(cell_col),
                    fontweight="medium",
                )

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(
        "Mean Rank Among Constrained Methods (Lower = Better)"
        if has_constrained
        else "Mean Rank Across (Dataset, eps) — Lower is Better",
        fontsize=8.5,
    )
    ax.set_title("End-to-End B1 Method Rank Summary (Constrained Pool + Unconstrained Ref.)", fontsize=11)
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
