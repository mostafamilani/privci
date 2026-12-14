"""E8 figures: tree MI ratio histograms, proxy side assignments, and planned vs incremental AIM."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
from pathlib import Path
from typing import Any, Sequence

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style
from privci_j.plots.style import (
    apply_clean_log_eps_ticks,
    apply_pub_rc,
    maybe_suptitle,
    pretty_dataset_label,
    save_fig as _save_fig,
)

apply_pub_rc()

_LABELS: dict[str, str] = {
    **_METHOD_LABELS,
    "privci_aim_planned": "PrivCI-AIM (planned)",
    "best_split": "BestSplit (non-priv)",
    "chow_liu_ci": "ChowLiu-CI (non-priv)",
}


def plot_e8_mi_ratio_hist(
    mi_df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot dodged distribution of mi_sum(method) / mi_sum(ChowLiu-CI) across epsilon and seeds."""
    if mi_df.empty:
        return []
    work = mi_df.copy()
    if datasets is not None:
        wanted = {str(d).strip().lower() for d in datasets}
        work = work[work["dataset"].astype(str).str.lower().isin(wanted)]
    work = work[work["method"].astype(str).isin(["privci_mst", "prefair_g"])]
    if work.empty:
        return []

    outputs: list[Path] = []
    for bm in sorted(work["benchmark"].astype(str).unique()):
        bm_df = work[work["benchmark"].astype(str) == bm]
        ds_list = sorted(bm_df["dataset"].astype(str).unique())
        n_cols = min(3, len(ds_list))
        n_rows = int(np.ceil(len(ds_list) / float(n_cols)))
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(4.8 * n_cols, 3.8 * n_rows), squeeze=False
        )
        flat_axes = axes.ravel()
        legend_handles: dict[str, Any] = {}
        rng_jitter = np.random.default_rng(0)

        for ax, ds in zip(flat_axes, ds_list):
            sub = bm_df[bm_df["dataset"].astype(str) == ds]
            eps_vals = sorted(pd.to_numeric(sub["eps"], errors="coerce").dropna().unique().tolist())
            present_methods = [m for m in ("privci_mst", "prefair_g") if (sub["method"].astype(str) == m).any()]
            x_centers = np.arange(len(eps_vals), dtype=np.float64)
            width = 0.34 if len(present_methods) > 1 else 0.45

            for m_idx, method in enumerate(present_methods):
                offset = (m_idx - (len(present_methods) - 1) / 2.0) * (width + 0.04)
                color, _, _ = _method_style(method)
                lbl = _LABELS.get(method, method)
                positions, groups = [], []
                for e_idx, ev in enumerate(eps_vals):
                    vals = sub[
                        (sub["method"].astype(str) == method)
                        & np.isclose(pd.to_numeric(sub["eps"], errors="coerce"), float(ev), atol=1e-9)
                    ]["mi_ratio_vs_cl_ci"].to_numpy(dtype=np.float64)
                    vals = vals[np.isfinite(vals)]
                    if vals.size > 0:
                        pos = x_centers[e_idx] + offset
                        positions.append(pos)
                        groups.append(vals)
                        jx = pos + rng_jitter.uniform(-width * 0.22, width * 0.22, size=vals.size)
                        ax.scatter(jx, vals, s=16, color=color, alpha=0.65, zorder=4)
                if groups:
                    bp = ax.boxplot(
                        groups,
                        positions=positions,
                        widths=width,
                        patch_artist=True,
                        showfliers=False,
                        manage_ticks=False,
                    )
                    for patch in bp["boxes"]:
                        patch.set_facecolor(color)
                        patch.set_edgecolor("#222222")
                        patch.set_alpha(0.55)
                        patch.set_linewidth(0.8)
                    for elem in ("medians", "whiskers", "caps"):
                        for line in bp[elem]:
                            line.set_color("#111111")
                            line.set_linewidth(1.0)
                    legend_handles.setdefault(
                        lbl, Patch(facecolor=color, edgecolor="#222222", alpha=0.7, label=lbl)
                    )

            ref_line = ax.axhline(
                1.0,
                color="#222222",
                linestyle="--",
                linewidth=1.2,
                label="ChowLiu-CI (1.0)",
                zorder=2,
            )
            legend_handles.setdefault("ChowLiu-CI (1.0)", ref_line)
            ax.set_xticks(x_centers)
            ax.set_xticklabels([f"{e:g}" for e in eps_vals], fontsize=8.5)
            ax.set_xlim(-0.55, max(0.55, len(eps_vals) - 0.45))
            ax.set_title(pretty_dataset_label(ds), fontsize=9.8)
            ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=8.8)
            ax.set_ylabel(r"$\mathrm{MI}_{\mathrm{sum}} / \mathrm{MI}_{\mathrm{sum}}(\mathrm{ChowLiu\text{-}CI})$", fontsize=8.5)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)

        for ax in flat_axes[len(ds_list):]:
            ax.axis("off")

        sup = maybe_suptitle(fig, f"Private Tree Selection Quality vs. ChowLiu-CI ({bm})", fontsize=11, y=0.99)
        extra: list[Any] = [sup] if sup is not None else []
        if legend_handles:
            leg = fig.legend(
                list(legend_handles.values()),
                list(legend_handles.keys()),
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=len(legend_handles),
                fontsize=8.5,
                frameon=True,
            )
            extra.append(leg)
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94 if sup is not None else 0.99))
        outputs.extend(_save_fig(fig, out_dir, f"e8_mi_ratio_hist_{bm.lower()}", extra_artists=extra))

    return outputs


def plot_e8_proxy_sides(
    sides_df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot 'where proxies go' stacked L/R/isolated frequencies per dataset and method."""
    if sides_df.empty:
        return []
    work = sides_df.copy()
    if datasets is not None:
        wanted = {str(d).strip().lower() for d in datasets}
        work = work[work["dataset"].astype(str).str.lower().isin(wanted)]
    if work.empty:
        return []

    priv_order = ("privci_mst", "privci_aim", "privci_aim_planned", "prefair_g")
    outputs: list[Path] = []

    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        priv_methods = [m for m in priv_order if (ds_df["method"].astype(str) == m).any()]
        if not priv_methods:
            continue
        attrs = sorted(ds_df["attr"].astype(str).unique())
        if not attrs:
            continue

        # Extract non-private reference sides if present
        bs_map = (
            ds_df[ds_df["method"].astype(str) == "best_split"]
            .groupby("attr")["side"]
            .first()
            .to_dict()
        )
        cl_map = (
            ds_df[ds_df["method"].astype(str) == "chow_liu_ci"]
            .groupby("attr")["side"]
            .first()
            .to_dict()
        )

        fig, axes = plt.subplots(
            1,
            len(priv_methods),
            figsize=(max(4.4, 3.8 * len(priv_methods)), max(3.6, 0.55 * len(attrs) + 2.0)),
            squeeze=False,
            sharey=True,
        )
        flat_axes = axes.ravel()

        for ax, method in zip(flat_axes, priv_methods):
            m_df = ds_df[ds_df["method"].astype(str) == method]
            y_pos = np.arange(len(attrs), dtype=np.float64)
            l_pct, r_pct, iso_pct = [], [], []
            for attr in attrs:
                a_sides = m_df[m_df["attr"].astype(str) == attr]["side"].astype(str)
                tot = float(max(1, len(a_sides)))
                l_pct.append(100.0 * float((a_sides == "L").sum()) / tot)
                r_pct.append(100.0 * float((a_sides == "R").sum()) / tot)
                iso_pct.append(100.0 * float((a_sides == "isolated").sum()) / tot)

            l_arr = np.asarray(l_pct, dtype=np.float64)
            r_arr = np.asarray(r_pct, dtype=np.float64)
            iso_arr = np.asarray(iso_pct, dtype=np.float64)

            ax.barh(y_pos, l_arr, color="#e45756", alpha=0.85, edgecolor="#222222", linewidth=0.5, label="L (X side)")
            ax.barh(y_pos, r_arr, left=l_arr, color="#4c78a8", alpha=0.85, edgecolor="#222222", linewidth=0.5, label="R (Y side)")
            ax.barh(y_pos, iso_arr, left=l_arr + r_arr, color="#bab0ac", alpha=0.85, edgecolor="#222222", linewidth=0.5, label="Isolated")

            ylabels = []
            for y_i, attr in enumerate(attrs):
                if ds.lower().startswith("b4_"):
                    if attr.startswith("W"):
                        role_lbl = f"{attr} (proxy)"
                    elif attr.startswith("UX"):
                        role_lbl = f"{attr} (X-only)"
                    elif attr.startswith("UY"):
                        role_lbl = f"{attr} (Y-only)"
                    elif attr.startswith("N"):
                        role_lbl = f"{attr} (noise)"
                    else:
                        role_lbl = attr
                else:
                    role_lbl = attr
                ylabels.append(role_lbl)

                # Overlay non-private reference side markers cleanly on bar row
                bs_s = bs_map.get(attr)
                if bs_s in ("L", "R"):
                    bs_x = 12.0 if bs_s == "L" else 88.0
                    ax.scatter([bs_x], [y_i - 0.14], marker="D", s=34, color="#111111", edgecolor="white", linewidth=0.7, zorder=5)
                cl_s = cl_map.get(attr)
                if cl_s in ("L", "R"):
                    cl_x = 12.0 if cl_s == "L" else 88.0
                    ax.scatter([cl_x], [y_i + 0.14], marker="*", s=64, color="#f1c40f", edgecolor="#111111", linewidth=0.6, zorder=5)

            ax.set_yticks(y_pos)
            ax.set_yticklabels(ylabels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0.0, 100.0)
            ax.set_xlabel("Frequency (%)", fontsize=8.5)
            title_m = _LABELS.get(method, method)
            if method == "privci_aim_planned" and ds.lower().startswith("b4_"):
                title_m += "\n(uniform workload min-cut)"
            ax.set_title(title_m, fontsize=9.2)
            ax.grid(True, axis="x", linestyle="--", alpha=0.35)

        handles, lbls = flat_axes[0].get_legend_handles_labels()
        if bs_map:
            handles.append(Line2D([0], [0], color="none", marker="D", markerfacecolor="#111111", markeredgecolor="white", markersize=6.0, label="BestSplit side"))
            lbls.append("BestSplit side")
        if cl_map:
            handles.append(Line2D([0], [0], color="none", marker="*", markerfacecolor="#f1c40f", markeredgecolor="#111111", markersize=8.5, label="ChowLiu-CI side"))
            lbls.append("ChowLiu-CI side")
        sup = maybe_suptitle(fig, f"Where Proxies Go: {pretty_dataset_label(ds)}", fontsize=11, y=0.99)
        extra_s: list[Any] = [sup] if sup is not None else []
        leg = fig.legend(
            handles,
            lbls,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(5, len(handles)),
            fontsize=8.0,
            frameon=True,
        )
        extra_s.append(leg)
        fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.92 if sup is not None else 0.98))
        outputs.extend(_save_fig(fig, out_dir, f"e8_proxy_sides_{ds}", extra_artists=extra_s))

    return outputs


def plot_e8_planned_vs_incremental(
    e8_df: pd.DataFrame,
    e3_df: pd.DataFrame | None,
    e2_df: pd.DataFrame | None,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Compare PrivCI-AIM (incremental) vs PrivCI-AIM-planned utility across epsilons."""
    if e8_df.empty:
        return []

    planned_df = e8_df[e8_df["method"].astype(str) == "privci_aim_planned"].copy()
    valid_keys: set[tuple[str, int, int]] = set()
    if {"dataset", "fold", "n_train"}.issubset(planned_df.columns):
        for _, row in planned_df[["dataset", "fold", "n_train"]].drop_duplicates().iterrows():
            valid_keys.add(
                (
                    str(row["dataset"]).strip().lower(),
                    int(row["fold"]),
                    int(row["n_train"]),
                )
            )

    frames = [planned_df]
    for ref_df in (e3_df, e2_df):
        if ref_df is not None and not ref_df.empty:
            sub = ref_df[ref_df["method"].astype(str).isin(["privci_aim", "aim"])].copy()
            if "n_frac" in sub.columns:
                sub = sub[np.isclose(pd.to_numeric(sub["n_frac"], errors="coerce"), 1.0, atol=1e-9)]
            if not sub.empty and valid_keys and {"dataset", "fold", "n_train"}.issubset(sub.columns):
                mask = [
                    (
                        str(ds).strip().lower(),
                        int(fl),
                        int(nt),
                    )
                    in valid_keys
                    for ds, fl, nt in zip(sub["dataset"], sub["fold"], sub["n_train"])
                ]
                sub = sub[mask]
            if not sub.empty:
                frames.append(sub)

    work = pd.concat(frames, ignore_index=True)
    if datasets is not None:
        wanted = {str(d).strip().lower() for d in datasets}
        work = work[work["dataset"].astype(str).str.lower().isin(wanted)]
    if work.empty:
        return []

    outputs: list[Path] = []
    metric_specs = [
        ("tvd_to_opt", "2", "2-way TVD to OptRepair (lower better)"),
        ("workload_err", "all", "Workload Error (lower better)"),
        ("auc", "lr", "AUC LogReg (higher better)"),
    ]

    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        present = [
            ms
            for ms in metric_specs
            if not ds_df[(ds_df["metric"] == ms[0]) & (ds_df["metric_key"] == ms[1])].empty
        ]
        if not present:
            continue

        fig, axes = plt.subplots(
            1, len(present), figsize=(4.6 * len(present), 3.8), squeeze=False
        )
        flat_axes = axes.ravel()
        legend_handles: dict[str, Any] = {}

        for ax, (m_name, m_key, ylabel) in zip(flat_axes, present):
            m_sub = ds_df[(ds_df["metric"] == m_name) & (ds_df["metric_key"] == m_key)]
            for method in ("privci_aim", "privci_aim_planned", "aim"):
                mdf = m_sub[m_sub["method"].astype(str) == method]
                if mdf.empty:
                    continue
                eps_vals = sorted(mdf["eps"].astype(float).unique())
                means, cis = [], []
                for ev in eps_vals:
                    vals = mdf[mdf["eps"].astype(float) == ev]["value"].to_numpy(dtype=np.float64)
                    mu, ci = _mean_ci95(vals)
                    means.append(mu)
                    cis.append(ci)
                if method == "privci_aim":
                    ls, marker, color, lw = "-", "o", "#4c78a8", 1.8
                elif method == "privci_aim_planned":
                    ls, marker, color, lw = "--", "*", "#1f4e79", 1.8
                else:
                    ls, marker, color, lw = ":", "x", "#7f7f7f", 1.3
                lbl = _LABELS.get(method, method)
                means_arr = np.asarray(means, dtype=np.float64)
                cis_arr = np.asarray(cis, dtype=np.float64)
                low_err = np.minimum(np.maximum(means_arr, 0.0), cis_arr)
                h = ax.errorbar(
                    eps_vals,
                    means_arr,
                    yerr=np.vstack([low_err, cis_arr]),
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=6.0,
                    linewidth=lw,
                    capsize=3.0,
                    label=lbl,
                )
                legend_handles.setdefault(lbl, h)

            all_eps_ds = sorted(
                {
                    float(e)
                    for e in m_sub["eps"].dropna().unique()
                    if np.isfinite(float(e)) and float(e) > 0.0
                }
            )
            apply_clean_log_eps_ticks(ax, all_eps_ds)
            ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.35)

        sup = maybe_suptitle(
            fig,
            f"Incremental vs. Planned Side Assignment: {pretty_dataset_label(ds)}",
            fontsize=11,
            y=0.99,
        )
        extra_pi: list[Any] = [sup] if sup is not None else []
        if legend_handles:
            leg = fig.legend(
                list(legend_handles.values()),
                list(legend_handles.keys()),
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=len(legend_handles),
                fontsize=8.5,
                frameon=True,
            )
            extra_pi.append(leg)
        fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.92 if sup is not None else 0.98))
        outputs.extend(_save_fig(fig, out_dir, f"e8_planned_vs_incremental_{ds}", extra_artists=extra_pi))

    return outputs


def generate_selection_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Generate E8 selection quality, proxy-side, and planned-vs-incremental figures."""
    res_dir = Path(results_dir)
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "selection")
    outputs: list[Path] = []

    mi_path = res_dir / "e8_mi_ratios.csv"
    if mi_path.is_file():
        mi_df = pd.read_csv(mi_path, encoding="utf-8")
        outputs.extend(plot_e8_mi_ratio_hist(mi_df, out_dir=fig_dir, datasets=datasets))

    sides_path = res_dir / "e8_proxy_sides.csv"
    if sides_path.is_file():
        sides_df = pd.read_csv(sides_path, encoding="utf-8")
        outputs.extend(plot_e8_proxy_sides(sides_df, out_dir=fig_dir, datasets=datasets))

    e8_path = res_dir / "e8.csv"
    if e8_path.is_file():
        e8_df = pd.read_csv(e8_path, encoding="utf-8")
        e3_df = (
            pd.read_csv(res_dir / "e3.csv", encoding="utf-8")
            if (res_dir / "e3.csv").is_file()
            else None
        )
        e2_df = (
            pd.read_csv(res_dir / "e2.csv", encoding="utf-8")
            if (res_dir / "e2.csv").is_file()
            else None
        )
        outputs.extend(
            plot_e8_planned_vs_incremental(
                e8_df, e3_df, e2_df, out_dir=fig_dir, datasets=datasets
            )
        )

    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E8 selection-quality figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    args = parser.parse_args(argv)

    datasets = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets
        else None
    )
    paths = generate_selection_plots(
        args.results_dir, out_dir=args.out_dir, datasets=datasets
    )
    print(f"Generated {len(paths)} selection plot files.")


if __name__ == "__main__":
    main()
