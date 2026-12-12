"""E4 certification figures: model_cmi vs table_cmi scatter, violation rates, and ablation rejections."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style

_CERT_LABELS: dict[str, str] = {
    **_METHOD_LABELS,
    "privci_aim": "PrivCI-AIM (SepIndex)",
    "privci_aim_triangulated": "PrivCI-AIM (triangulated)",
    "privci_aim_direct_only": "PrivCI-AIM (direct-only)",
    "privci_aim_planned": "PrivCI-AIM (planned)",
}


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


def _filter_datasets(df: pd.DataFrame, datasets: Sequence[str] | None) -> pd.DataFrame:
    if datasets is None:
        return df
    wanted = {str(d).strip().lower() for d in datasets}
    return df[df["dataset"].astype(str).str.lower().isin(wanted)]


def plot_model_vs_table_cmi(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Log-log scatter of exact model_cmi (floored at 1e-12) vs empirical table_cmi."""
    work = _filter_datasets(df, datasets)
    if work.empty:
        return []

    outputs: list[Path] = []
    ds_list = sorted(work["dataset"].astype(str).unique())

    def _draw_panel(ax: plt.Axes, ds_df: pd.DataFrame, title: str) -> None:
        primary_c = str(ds_df["constraint_set"].iloc[0])
        m_df = ds_df[
            (ds_df["metric"].astype(str) == "model_cmi")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ][["run_id", "method", "value"]].rename(columns={"value": "model_cmi"})
        t_df = ds_df[
            (ds_df["metric"].astype(str) == "table_cmi")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ][["run_id", "value"]].rename(columns={"value": "table_cmi"})
        merged = m_df.merge(t_df, on="run_id", how="inner")
        if merged.empty:
            return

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

        for method in sorted(merged["method"].astype(str).unique()):
            sub = merged[merged["method"].astype(str) == method]
            color, _, marker = _method_style(method)
            xs = np.clip(sub["model_cmi"].to_numpy(dtype=np.float64), 1e-12, None)
            ys = np.clip(sub["table_cmi"].to_numpy(dtype=np.float64), 1e-12, None)
            ax.scatter(
                xs,
                ys,
                s=28,
                color=color,
                marker=marker,
                alpha=0.75,
                label=_CERT_LABELS.get(method, method),
                zorder=3,
            )

        ax.axvline(
            1e-8,
            color="#e45756",
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            label=r"Certification threshold ($10^{-8}$)",
            zorder=2,
        )
        if cmi_floor_val is not None and cmi_floor_val > 0.0:
            ax.axhline(
                cmi_floor_val,
                color="#333333",
                linestyle=":",
                linewidth=1.2,
                alpha=0.8,
                label=f"Asymptotic floor ({cmi_floor_val:.2e})",
                zorder=2,
            )
        if cmi_floor_sim_val is not None and cmi_floor_sim_val > 0.0:
            ax.axhline(
                cmi_floor_sim_val,
                color="#79706e",
                linestyle="-.",
                linewidth=1.1,
                alpha=0.75,
                label=f"Simulated floor ({cmi_floor_sim_val:.2e})",
                zorder=2,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Model CMI (nats, clamped $\geq 10^{-12}$)", fontsize=9.5)
        ax.set_ylabel("Table CMI (nats, log scale)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)

    for ds in ds_list:
        ds_df = work[work["dataset"].astype(str) == ds]
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        _draw_panel(ax, ds_df, f"E4 Certification ({ds}): Model CMI vs Table CMI")
        handles, _ = ax.get_legend_handles_labels()
        extra: list[Any] = []
        if handles:
            leg = ax.legend(
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                fontsize=7.5,
                frameon=True,
            )
            extra.append(leg)
        fig.tight_layout()
        pdf_p, png_p = _save_fig(
            fig, out_dir, f"certification_scatter_{ds}", extra_artists=extra
        )
        outputs.extend([pdf_p, png_p])

    if len(ds_list) > 1:
        fig, axes = plt.subplots(
            1, len(ds_list), figsize=(max(6.4, 4.8 * len(ds_list)), 4.6), sharey=True
        )
        axes_arr = np.atleast_1d(axes).ravel()
        handle_map: dict[str, Any] = {}
        for idx, ds in enumerate(ds_list):
            _draw_panel(axes_arr[idx], work[work["dataset"].astype(str) == ds], ds)
            if idx > 0:
                axes_arr[idx].set_ylabel("")
            for h, lbl in zip(*axes_arr[idx].get_legend_handles_labels()):
                handle_map.setdefault(lbl, h)
        extra_all: list[Any] = []
        sup = fig.suptitle("E4 Certification: Model CMI vs Table CMI", fontsize=11.5, y=0.98)
        extra_all.append(sup)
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
            extra_all.append(leg)
            fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.94))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        pdf_p, png_p = _save_fig(
            fig, out_dir, "certification_scatter_all", extra_artists=extra_all
        )
        outputs.extend([pdf_p, png_p])

    return outputs


def plot_violation_rates(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Bar chart of exact CI violation rate (model_cmi > 1e-8) across methods."""
    work = _filter_datasets(df, datasets)
    v_df = work[work["metric"].astype(str) == "model_ci_violated"]
    if v_df.empty:
        return []

    by_m = v_df.groupby("method")["value"].mean().sort_values(ascending=True)
    methods = list(by_m.index.astype(str))
    rates = by_m.to_numpy(dtype=np.float64) * 100.0
    colors = [_method_style(m)[0] for m in methods]
    labels = [_CERT_LABELS.get(m, m) for m in methods]

    fig, ax = plt.subplots(figsize=(max(6.4, 0.65 * len(methods) + 2.0), 4.4))
    x = np.arange(len(methods), dtype=np.float64)
    bars = ax.bar(x, rates, color=colors, edgecolor="#222222", linewidth=0.7, zorder=3)
    for bar, r_val in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            r_val + 1.5,
            f"{r_val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 112.0)
    ax.set_ylabel("Exact CI Violation Rate (%)", fontsize=10)
    ax.set_title("E4 Certification: Fraction of Runs with Model CMI > 1e-8", fontsize=11)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    fig.tight_layout()
    pdf_p, png_p = _save_fig(fig, out_dir, "certification_violation_rates")
    return [pdf_p, png_p]


def plot_ablation_rejections(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Compare rejected candidates and utility across wrong-graph and moral-graph ablations."""
    work = _filter_datasets(df, datasets)
    if work.empty:
        return []

    ablation_methods = [
        "privci_aim",
        "privci_aim_triangulated",
        "privci_aim_direct_only",
        "privci_privbayes",
        "privci_privbayes_moral",
    ]
    present = [m for m in ablation_methods if m in set(work["method"].astype(str).unique())]
    if not present:
        return []

    rej_df = work[
        (work["method"].astype(str).isin(present))
        & (work["metric"].astype(str) == "n_rejected_total")
    ]
    tvd_df = work[
        (work["method"].astype(str).isin(present))
        & (work["metric"].astype(str) == "tvd_to_opt")
        & (work["metric_key"].astype(str) == "2")
    ]
    if rej_df.empty:
        return []

    n_cols = 2 if not tvd_df.empty else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.8 * n_cols, 4.4))
    axes_arr = np.atleast_1d(axes).ravel()
    x = np.arange(len(present), dtype=np.float64)
    colors = [_method_style(m)[0] for m in present]
    labels = [_CERT_LABELS.get(m, m) for m in present]

    # Panel 1: mean total rejected candidates
    rej_means, rej_cis = [], []
    for m in present:
        m_v, ci = _mean_ci95(
            rej_df[rej_df["method"].astype(str) == m]["value"].to_numpy(dtype=np.float64)
        )
        rej_means.append(m_v)
        rej_cis.append(ci)
    rej_m_arr = np.asarray(rej_means, dtype=np.float64)
    rej_c_arr = np.asarray(rej_cis, dtype=np.float64)
    rej_yerr = (
        np.vstack([np.minimum(np.maximum(rej_m_arr, 0.0), rej_c_arr), rej_c_arr])
        if np.any(rej_c_arr > 0.0)
        else None
    )
    axes_arr[0].bar(
        x,
        rej_means,
        yerr=rej_yerr,
        capsize=3,
        color=colors,
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    axes_arr[0].set_xticks(x)
    axes_arr[0].set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    axes_arr[0].set_ylabel("Mean Rejected Candidates", fontsize=9.5)
    axes_arr[0].set_title("Candidate Rejections by Admission Test", fontsize=10.5)
    axes_arr[0].grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)

    if n_cols == 2:
        tvd_means, tvd_cis = [], []
        for m in present:
            m_v, ci = _mean_ci95(
                tvd_df[tvd_df["method"].astype(str) == m]["value"].to_numpy(dtype=np.float64)
            )
            tvd_means.append(m_v)
            tvd_cis.append(ci)
        tvd_m_arr = np.asarray(tvd_means, dtype=np.float64)
        tvd_c_arr = np.asarray(tvd_cis, dtype=np.float64)
        tvd_yerr = (
            np.vstack([np.minimum(np.maximum(tvd_m_arr, 0.0), tvd_c_arr), tvd_c_arr])
            if np.any(tvd_c_arr > 0.0)
            else None
        )
        axes_arr[1].bar(
            x,
            tvd_means,
            yerr=tvd_yerr,
            capsize=3,
            color=colors,
            edgecolor="#222222",
            linewidth=0.7,
            zorder=3,
        )
        axes_arr[1].set_xticks(x)
        axes_arr[1].set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
        axes_arr[1].set_ylabel("2-way TVD to OptRepair", fontsize=9.5)
        axes_arr[1].set_title("Fidelity Cost of Stricter Checks", fontsize=10.5)
        axes_arr[1].grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)

    fig.tight_layout()
    pdf_p, png_p = _save_fig(fig, out_dir, "certification_ablation_rejections")
    return [pdf_p, png_p]


def generate_certification_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Read e4.csv and generate certification scatter, violation rate, and ablation figures."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e4.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E4 results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        raise ValueError(f"E4 results CSV is empty: {csv_path}")

    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "certification")
    outputs: list[Path] = []
    outputs.extend(plot_model_vs_table_cmi(df, out_dir=fig_dir, datasets=datasets))
    outputs.extend(plot_violation_rates(df, out_dir=fig_dir, datasets=datasets))
    outputs.extend(plot_ablation_rejections(df, out_dir=fig_dir, datasets=datasets))
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E4 certification figures from e4.csv.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    args = parser.parse_args(argv)

    ds_list = [p.strip() for p in args.datasets.split(",") if p.strip()] if args.datasets else None
    paths = generate_certification_plots(args.results_dir, out_dir=args.out_dir, datasets=ds_list)
    if paths:
        print(f"Generated {len(paths)} certification plot file(s) in {paths[0].parent}")
    else:
        print("No matching E4 metrics found to plot.")


if __name__ == "__main__":
    main()
