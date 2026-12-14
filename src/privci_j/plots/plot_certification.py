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
from privci_j.plots.style import (
    add_sample_note,
    apply_pub_rc,
    maybe_suptitle,
    pretty_dataset_label,
    save_fig as _save_fig,
)

apply_pub_rc()

_CERT_LABELS: dict[str, str] = {
    **_METHOD_LABELS,
    "privci_aim": "PrivCI-AIM (SepIndex)",
    "privci_aim_triangulated": "PrivCI-AIM (triangulated)",
    "privci_aim_direct_only": "PrivCI-AIM (direct-only)",
    "privci_aim_planned": "PrivCI-AIM (planned)",
}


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

    def _draw_panel(
        ax: plt.Axes,
        ds_df: pd.DataFrame,
        title: str,
        *,
        exact_floor_labels: bool = True,
    ) -> None:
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
        use_sim = cmi_floor_sim_val is not None and cmi_floor_sim_val > 0.0
        active_floor = cmi_floor_sim_val if use_sim else cmi_floor_val

        uniq_methods = sorted(merged["method"].astype(str).unique())
        cert_methods = [
            m
            for m in uniq_methods
            if float(merged[merged["method"].astype(str) == m]["model_cmi"].median()) <= 1e-8
        ]
        cert_x_map: dict[str, float] = {}
        if cert_methods:
            # Place exact-zero certified points in a dedicated left strip around 1e-12
            log_xs = np.linspace(-12.35, -11.65, len(cert_methods))
            for m, lx in zip(cert_methods, log_xs):
                cert_x_map[m] = 10.0 ** float(lx)

        for method in uniq_methods:
            sub = merged[merged["method"].astype(str) == method]
            color, _, marker = _method_style(method)
            raw_x = sub["model_cmi"].to_numpy(dtype=np.float64)
            base_x = cert_x_map.get(method, 1e-12)
            xs = np.where(raw_x <= 1e-12, base_x, np.clip(raw_x, 1e-10, None))
            ys = np.clip(sub["table_cmi"].to_numpy(dtype=np.float64), 1e-12, None)
            ax.scatter(
                xs,
                ys,
                s=30,
                color=color,
                marker=marker,
                alpha=0.78,
                label=_CERT_LABELS.get(method, method),
                zorder=3,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.relim()
        ax.autoscale_view()
        x_lo = min(ax.get_xlim()[0], 2.0e-13)
        x_hi = max(ax.get_xlim()[1], 5e-2)
        ax.set_xlim(x_lo, x_hi)
        ax.axvspan(x_lo, 5e-11, facecolor="#edf7ed", alpha=0.50, zorder=0)
        # Broken-axis separator band between exact =0 strip and positive log axis
        ax.axvspan(5e-11, 2e-10, facecolor="white", edgecolor="none", zorder=4)
        ax.axvline(5e-11, color="#888888", linestyle="-", linewidth=0.7, alpha=0.7, zorder=4)
        ax.axvline(2e-10, color="#888888", linestyle="-", linewidth=0.7, alpha=0.7, zorder=4)
        ax.axvspan(2e-10, 1e-8, facecolor="#f4f9f4", alpha=0.35, zorder=0)
        ax.axvspan(1e-8, x_hi, facecolor="#fdecea", alpha=0.35, zorder=0)
        ax.set_xticks([1e-12, 1e-8, 1e-6, 1e-4, 1e-2])
        ax.set_xticklabels(["= 0\n(exact)", r"$10^{-8}$", r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$"])
        ax.text(
            3.5e-13,
            0.96,
            "Certified\n(Model CMI = 0)",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=7.3,
            color="#1e6b34",
        )
        ax.text(
            x_hi * 0.65,
            0.96,
            "Violating",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="top",
            fontsize=7.5,
            color="#b03a2e",
        )

        # Call out false-safe direct-only points that appear near/below the active floor
        if active_floor is not None and active_floor > 0.0:
            dir_sub = merged[merged["method"].astype(str) == "privci_aim_direct_only"]
            floor_thresh = cmi_floor_p95_val if (use_sim and cmi_floor_p95_val is not None) else active_floor * 1.15
            false_safe = dir_sub[
                (dir_sub["model_cmi"] > 1e-8) & (dir_sub["table_cmi"] <= floor_thresh)
            ]
            if not false_safe.empty:
                fx = float(false_safe["model_cmi"].median())
                fy = float(false_safe["table_cmi"].median())
                ax.annotate(
                    "False-safe table CMI\n(direct-only violates model)",
                    xy=(fx, fy),
                    xytext=(fx * 0.015, max(fy * 0.35, 1e-4)),
                    fontsize=6.8,
                    color="#922b21",
                    ha="right",
                    arrowprops={"arrowstyle": "->", "color": "#922b21", "lw": 0.9},
                    bbox={"facecolor": "white", "alpha": 0.80, "edgecolor": "#f5b7b1", "pad": 1.5},
                    zorder=5,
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
        if use_sim:
            if cmi_floor_p05_val is not None and cmi_floor_p95_val is not None:
                ax.axhspan(
                    cmi_floor_p05_val,
                    cmi_floor_p95_val,
                    facecolor="#c8e6c9",
                    alpha=0.45,
                    zorder=0,
                    label=("Sim. floor (5–95%)" if exact_floor_labels else "Sim. floor (5–95%)"),
                )
            lbl_sim = f"Simulated floor ({cmi_floor_sim_val:.2e})" if exact_floor_labels else "Simulated floor"
            ax.axhline(
                cmi_floor_sim_val,
                color="#1e6b34",
                linestyle="-.",
                linewidth=1.2,
                alpha=0.85,
                label=lbl_sim,
                zorder=2,
            )
        elif cmi_floor_val is not None and cmi_floor_val > 0.0:
            lbl_asym = f"Asymptotic floor ({cmi_floor_val:.2e})" if exact_floor_labels else "Asymptotic floor"
            ax.axhline(
                cmi_floor_val,
                color="#333333",
                linestyle=":",
                linewidth=1.2,
                alpha=0.8,
                label=lbl_asym,
                zorder=2,
            )

        ax.set_xlabel("Exact Model CMI (nats)", fontsize=9.5)
        ax.set_ylabel("Table CMI (nats, log scale)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)

    for ds in ds_list:
        ds_df = work[work["dataset"].astype(str) == ds]
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        _draw_panel(ax, ds_df, f"Certification ({pretty_dataset_label(ds)}): Model CMI vs. Table CMI", exact_floor_labels=True)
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
        n_cols = min(3, len(ds_list))
        n_rows = int(np.ceil(len(ds_list) / float(n_cols)))
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(max(6.4, 4.7 * n_cols), 4.2 * n_rows), sharey=True, squeeze=False
        )
        axes_arr = axes.ravel()
        handle_map: dict[str, Any] = {}
        for idx, ds in enumerate(ds_list):
            _draw_panel(
                axes_arr[idx],
                work[work["dataset"].astype(str) == ds],
                pretty_dataset_label(ds),
                exact_floor_labels=False,
            )
            if idx % n_cols != 0:
                axes_arr[idx].set_ylabel("")
            for h, lbl in zip(*axes_arr[idx].get_legend_handles_labels()):
                handle_map.setdefault(lbl, h)
        for ax in axes_arr[len(ds_list):]:
            ax.axis("off")
        extra_all: list[Any] = []
        sup = maybe_suptitle(fig, "Certification: Exact Model CMI vs. Empirical Table CMI", fontsize=11.5, y=0.99)
        if sup is not None:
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
            rect_bottom = 0.19 if n_rows == 1 else 0.14
            fig.tight_layout(rect=(0.0, rect_bottom, 1.0, 0.94))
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
    if np.any(rates <= 0.0) and np.any(rates > 0.0):
        split_v = next(i for i, r_val in enumerate(rates) if r_val > 0.0)
        ax.axvline(split_v - 0.5, color="#7f8c8d", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_ylabel("Exact CI Violation Rate (%)", fontsize=10)
    ax.set_title("Exact CI Violation Rate Across All Runs (Model CMI > 10⁻⁸)", fontsize=11)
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
    """Compare paired rejection and fidelity deltas of stricter/weaker admission ablations per dataset."""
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

    # Build paired comparisons (ablation vs exact admission baseline) per dataset
    pairs: list[tuple[str, str, str, str]] = []
    avail_set = set(present)
    if {"privci_aim", "privci_aim_triangulated"}.issubset(avail_set):
        pairs.append(("privci_aim_triangulated", "privci_aim", "Triangulated\nvs. SepIndex", "#1f7a7a"))
    if {"privci_aim", "privci_aim_direct_only"}.issubset(avail_set):
        pairs.append(("privci_aim_direct_only", "privci_aim", "Direct-only\nvs. SepIndex", "#c0392b"))
    if {"privci_privbayes", "privci_privbayes_moral"}.issubset(avail_set):
        pairs.append(("privci_privbayes_moral", "privci_privbayes", "Moral graph\nvs. d-sep", "#7d3c98"))

    ds_list = sorted(rej_df["dataset"].astype(str).unique())
    if not pairs:
        # Fallback: per-method bars if pairs aren't both present
        n_cols = 2 if not tvd_df.empty else 1
        fig, axes = plt.subplots(1, n_cols, figsize=(5.8 * n_cols, 4.4))
        axes_arr = np.atleast_1d(axes).ravel()
        x = np.arange(len(present), dtype=np.float64)
        colors = [_method_style(m)[0] for m in present]
        labels = [_CERT_LABELS.get(m, m) for m in present]
        rej_means, rej_cis = zip(*[_mean_ci95(rej_df[rej_df["method"].astype(str) == m]["value"].to_numpy(dtype=np.float64)) for m in present])
        axes_arr[0].bar(x, rej_means, yerr=rej_cis, capsize=3, color=colors, edgecolor="#222222", linewidth=0.7, zorder=3)
        axes_arr[0].set_xticks(x)
        axes_arr[0].set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
        axes_arr[0].set_ylabel("Mean Rejected Candidates", fontsize=9.5)
        axes_arr[0].set_title("Candidate Rejections by Admission Test", fontsize=10.5)
        axes_arr[0].grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
        fig.tight_layout()
        pdf_p, png_p = _save_fig(fig, out_dir, "certification_ablation_rejections")
        return [pdf_p, png_p]

    join_cols = ["dataset", "fold", "eps", "seed"]
    n_cols = 2 if not tvd_df.empty else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(max(6.2, (1.6 * len(ds_list) + 2.5) * n_cols), 4.6))
    axes_arr = np.atleast_1d(axes).ravel()
    x_ds = np.arange(len(ds_list), dtype=np.float64)
    w = 0.72 / max(1, len(pairs))

    for p_idx, (m_abl, m_base, p_lbl, p_col) in enumerate(pairs):
        offset = (p_idx - (len(pairs) - 1) / 2.0) * w
        rej_diffs_m, rej_diffs_ci = [], []
        tvd_diffs_m, tvd_diffs_ci = [], []
        for ds in ds_list:
            ra = rej_df[(rej_df["dataset"] == ds) & (rej_df["method"] == m_abl)][join_cols + ["value"]].rename(columns={"value": "a"})
            rb = rej_df[(rej_df["dataset"] == ds) & (rej_df["method"] == m_base)][join_cols + ["value"]].rename(columns={"value": "b"})
            rm = ra.merge(rb, on=join_cols, how="inner")
            m_v, c_v = _mean_ci95((rm["a"] - rm["b"]).to_numpy(dtype=np.float64)) if not rm.empty else (0.0, 0.0)
            rej_diffs_m.append(m_v)
            rej_diffs_ci.append(c_v)

            if n_cols == 2:
                ta = tvd_df[(tvd_df["dataset"] == ds) & (tvd_df["method"] == m_abl)][join_cols + ["value"]].rename(columns={"value": "a"})
                tb = tvd_df[(tvd_df["dataset"] == ds) & (tvd_df["method"] == m_base)][join_cols + ["value"]].rename(columns={"value": "b"})
                tm = ta.merge(tb, on=join_cols, how="inner")
                tm_v, tc_v = _mean_ci95((tm["a"] - tm["b"]).to_numpy(dtype=np.float64)) if not tm.empty else (0.0, 0.0)
                tvd_diffs_m.append(tm_v)
                tvd_diffs_ci.append(tc_v)

        axes_arr[0].bar(
            x_ds + offset,
            rej_diffs_m,
            width=w * 0.90,
            yerr=rej_diffs_ci if any(c > 0 for c in rej_diffs_ci) else None,
            capsize=3,
            color=p_col,
            edgecolor="#222222",
            linewidth=0.7,
            label=p_lbl.replace("\n", " "),
            zorder=3,
        )
        if n_cols == 2:
            bars_t = axes_arr[1].bar(
                x_ds + offset,
                tvd_diffs_m,
                width=w * 0.90,
                yerr=tvd_diffs_ci if any(c > 0 for c in tvd_diffs_ci) else None,
                capsize=3,
                color=p_col,
                edgecolor="#222222",
                linewidth=0.7,
                label=p_lbl.replace("\n", " "),
                zorder=3,
            )
            if m_abl == "privci_aim_direct_only":
                for bar, tvd_d, ci_d in zip(bars_t, tvd_diffs_m, tvd_diffs_ci):
                    if tvd_d < -1e-4:
                        axes_arr[1].text(
                            bar.get_x() + bar.get_width() / 2.0,
                            tvd_d - ci_d - 0.0005,
                            "violates CI",
                            ha="center",
                            va="top",
                            fontsize=6.5,
                            color="#922b21",
                            fontweight="bold",
                        )

    for ax in axes_arr:
        ax.axhline(0.0, color="#333333", linestyle="-", linewidth=0.9, zorder=2)
        ax.set_xticks(x_ds)
        ax.set_xticklabels([pretty_dataset_label(ds) for ds in ds_list], rotation=18, ha="right", fontsize=8.8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)

    axes_arr[0].set_ylabel(r"$\Delta$ Rejected Candidates (Ablation $-$ Exact)", fontsize=9.5)
    axes_arr[0].set_title("Paired Rejection Difference per Dataset", fontsize=10.5)
    if n_cols == 2:
        axes_arr[1].set_ylabel(r"$\Delta$ 2-way TVD to OptRepair (>0: worse)", fontsize=9.5)
        axes_arr[1].set_title("Paired Fidelity Cost of Wrong Graph", fontsize=10.5)

    handles, lbls = axes_arr[0].get_legend_handles_labels()
    extra_abl: list[Any] = []
    sup = maybe_suptitle(fig, "Wrong-Graph & Moral-Graph Ablations (Paired Against Exact Admission)", fontsize=11.5, y=0.99)
    if sup is not None:
        extra_abl.append(sup)
    leg = fig.legend(
        handles,
        lbls,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(lbls),
        fontsize=8.2,
        frameon=True,
    )
    extra_abl.append(leg)
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.93 if sup is not None else 0.98))
    pdf_p, png_p = _save_fig(fig, out_dir, "certification_ablation_rejections", extra_artists=extra_abl)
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
