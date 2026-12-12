"""E3 figures: boxplots by epsilon, Pareto trajectories, and rho*N^2 crossover lines."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import colorsys
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style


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


def _ordered_methods(methods: Sequence[str]) -> list[str]:
    order_pref = [
        "privci_mst",
        "mst+repair",
        "mst+decouple",
        "mst",
        "privci_aim",
        "aim+repair",
        "aim+decouple",
        "aim",
        "privci_privbayes",
        "privbayes+repair",
        "privbayes+decouple",
        "privbayes",
        "privcir",
        "prefair_g",
    ]
    rank = {m: i for i, m in enumerate(order_pref)}
    return sorted({str(m) for m in methods}, key=lambda m: (rank.get(m, 999), m))


def _tint_rgb(base_color: str, white_frac: float) -> tuple[float, float, float]:
    rgb = mcolors.to_rgb(base_color)
    t = max(0.0, min(1.0, float(white_frac)))
    return tuple((1.0 - t) * c + t * 1.0 for c in rgb)


def _variant_box_style(method: str) -> tuple[tuple[float, float, float], float, str]:
    """Return distinct (facecolor, alpha, hatch) across enforcement variants per family."""
    m = str(method).strip().lower()
    base_color, _, _ = _method_style(m)
    if m.startswith("privci_"):
        return _tint_rgb(base_color, 0.0), 0.85, ""
    if m == "prefair_g":
        return _tint_rgb(base_color, 0.15), 0.78, "--"
    if m == "privcir":
        return _tint_rgb(base_color, 0.15), 0.78, "xx"
    if "+repair" in m:
        return _tint_rgb(base_color, 0.38), 0.82, "//"
    if "+decouple" in m:
        return _tint_rgb(base_color, 0.56), 0.82, "\\\\"
    return _tint_rgb(base_color, 0.75), 0.88, ".."


def _shade_by_eps(base_color: str, rank: int, total: int) -> tuple[float, float, float]:
    rgb = mcolors.to_rgb(base_color)
    h, _, _ = colorsys.rgb_to_hls(*rgb)
    t = 1.0 if total <= 1 else float(rank) / float(total - 1)
    light = 0.80 - 0.38 * t
    sat = min(1.0, 0.45 + 0.50 * t)
    return colorsys.hls_to_rgb(h, max(0.0, min(1.0, light)), max(0.0, min(1.0, sat)))


def _filter_df(
    df: pd.DataFrame,
    datasets: Sequence[str] | None,
    methods: Sequence[str] | None,
) -> pd.DataFrame:
    out = df.copy()
    if datasets is not None:
        wanted_ds = {str(d).strip().lower() for d in datasets}
        out = out[out["dataset"].astype(str).str.lower().isin(wanted_ds)]
    if methods is not None:
        wanted_m = {str(m).strip().lower() for m in methods}
        out = out[out["method"].astype(str).str.lower().isin(wanted_m)]
    return out


def plot_e3_boxplots(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot per-dataset boxplots by epsilon at the largest available n_frac."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        max_nf = float(ds_df["n_frac"].astype(float).max())
        ds_df = ds_df[ds_df["n_frac"].astype(float) == max_nf]
        primary_c = str(ds_df["constraint_set"].iloc[0])

        metric_specs = [
            ("table_cmi", primary_c, "Table CMI (nats)", "table_cmi", True),
            ("tvd_k", "2", "2-way TVD to Train", "tvd_2", False),
            ("tvd_to_opt", "2", "2-way TVD to OptRepair", "tvd_to_opt_2", False),
            ("auc", "lr", "AUC (LogReg)", "auc_lr", False),
            ("auc", "xgb", "AUC (XGBoost)", "auc_xgb", False),
            ("dp_gap", "lr", "DP Gap (LogReg)", "dp_gap_lr", False),
            ("eo_gap", "lr", "EO Gap (LogReg)", "eo_gap_lr", False),
        ]

        for metric, m_key, ylabel, stem_m, use_log in metric_specs:
            sub = ds_df[
                (ds_df["metric"].astype(str) == metric)
                & (ds_df["metric_key"].astype(str) == m_key)
            ]
            if sub.empty:
                continue

            eps_vals = sorted(sub["eps"].astype(float).unique())
            meth_list = _ordered_methods(sub["method"].astype(str).unique())
            n_m = len(meth_list)
            if not eps_vals or n_m == 0:
                continue

            fig_w = max(7.2, 1.45 * len(eps_vals) * max(1, n_m // 4) + 2.0)
            fig, ax = plt.subplots(figsize=(min(15.0, fig_w), 4.6))

            group_width = 0.80
            box_w = group_width / float(max(1, n_m))
            x_centers = np.arange(len(eps_vals), dtype=np.float64)

            legend_handles = []
            for m_idx, method in enumerate(meth_list):
                face_col, box_alpha, hatch_pat = _variant_box_style(method)
                offset = (m_idx - (n_m - 1) / 2.0) * box_w
                positions = []
                data_groups = []
                for e_idx, eps_v in enumerate(eps_vals):
                    vals = sub[
                        (sub["eps"].astype(float) == eps_v)
                        & (sub["method"].astype(str) == method)
                    ]["value"].to_numpy(dtype=np.float64)
                    if use_log:
                        vals = np.clip(vals, 1e-12, None)
                    if vals.size > 0:
                        positions.append(x_centers[e_idx] + offset)
                        data_groups.append(vals)

                if not data_groups:
                    continue
                bp = ax.boxplot(
                    data_groups,
                    positions=positions,
                    widths=box_w * 0.86,
                    patch_artist=True,
                    showfliers=False,
                    manage_ticks=False,
                )
                for patch in bp["boxes"]:
                    patch.set_facecolor(face_col)
                    patch.set_edgecolor("#222222")
                    patch.set_alpha(box_alpha)
                    patch.set_linewidth(0.8)
                    if hatch_pat:
                        patch.set_hatch(hatch_pat)
                for elem in ("medians", "whiskers", "caps"):
                    for line in bp[elem]:
                        line.set_color("#222222")
                        line.set_linewidth(0.9)
                if bp["boxes"]:
                    bp["boxes"][0].set_label(_METHOD_LABELS.get(method, method))
                    legend_handles.append(bp["boxes"][0])

            if use_log:
                ax.set_yscale("log")
            ax.set_xticks(x_centers)
            ax.set_xticklabels([f"{e:g}" for e in eps_vals], fontsize=9)
            ax.set_xlim(-0.6, len(eps_vals) - 0.4)
            ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f"E3 {ds}: {ylabel} by $\\varepsilon$", fontsize=11)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)

            extra: list[Any] = []
            if legend_handles:
                leg = ax.legend(
                    handles=legend_handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.16),
                    ncol=min(4, len(legend_handles)),
                    fontsize=7.5,
                    frameon=True,
                )
                extra.append(leg)

            fig.tight_layout()
            pdf_p, png_p = _save_fig(
                fig, out_dir, f"e3_{ds}_boxplot_{stem_m}", extra_artists=extra
            )
            outputs.extend([pdf_p, png_p])

    return outputs


def plot_e3_pareto(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot per-dataset Pareto trajectories of table_cmi vs tvd_2 and auc."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        max_nf = float(ds_df["n_frac"].astype(float).max())
        ds_df = ds_df[ds_df["n_frac"].astype(float) == max_nf]
        primary_c = str(ds_df["constraint_set"].iloc[0])

        cmi_df = ds_df[
            (ds_df["metric"].astype(str) == "table_cmi")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ][["run_id", "method", "eps", "value"]].rename(columns={"value": "table_cmi"})

        floor_df = ds_df[
            (ds_df["metric"].astype(str) == "cmi_floor")
            & (ds_df["metric_key"].astype(str) == primary_c)
        ]
        cmi_floor_val = float(floor_df["value"].mean()) if not floor_df.empty else None

        y_specs = [
            ("tvd_k", "2", "2-way TVD to Train (lower better)", "tvd2"),
            ("auc", "lr", "AUC LogReg (higher better)", "auc_lr"),
            ("auc", "xgb", "AUC XGBoost (higher better)", "auc_xgb"),
        ]
        for y_metric, y_key, y_label, stem_y in y_specs:
            y_df = ds_df[
                (ds_df["metric"].astype(str) == y_metric)
                & (ds_df["metric_key"].astype(str) == y_key)
            ][["run_id", "value"]].rename(columns={"value": "y_val"})
            merged = cmi_df.merge(y_df, on="run_id", how="inner")
            if merged.empty:
                continue

            agg = (
                merged.groupby(["method", "eps"], as_index=False)[["table_cmi", "y_val"]]
                .mean()
                .sort_values(["method", "eps"])
            )
            eps_sorted = sorted(agg["eps"].astype(float).unique())
            eps_rank = {e: i for i, e in enumerate(eps_sorted)}
            meth_list = _ordered_methods(agg["method"].astype(str).unique())

            fig, ax = plt.subplots(figsize=(6.8, 4.8))
            for method in meth_list:
                mdf = agg[agg["method"].astype(str) == method].sort_values("eps")
                if mdf.empty:
                    continue
                color, ls, marker = _method_style(method)
                xs = np.clip(mdf["table_cmi"].to_numpy(dtype=np.float64), 1e-12, None)
                ys = mdf["y_val"].to_numpy(dtype=np.float64)
                ax.plot(
                    xs,
                    ys,
                    color=color,
                    linestyle=ls,
                    linewidth=1.5,
                    alpha=0.85,
                    label=_METHOD_LABELS.get(method, method),
                    zorder=2,
                )
                for x_v, y_v, eps_v in zip(xs, ys, mdf["eps"].astype(float)):
                    pt_col = _shade_by_eps(color, eps_rank[eps_v], len(eps_sorted))
                    scatter_kwargs: dict[str, Any] = {
                        "s": 36,
                        "color": pt_col,
                        "marker": marker,
                        "linewidth": 0.8,
                        "zorder": 3,
                    }
                    if marker not in ("x", "+", "|", "_"):
                        scatter_kwargs["edgecolor"] = color
                    ax.scatter(x_v, y_v, **scatter_kwargs)
                    ax.annotate(
                        f"{eps_v:g}",
                        (x_v, y_v),
                        textcoords="offset points",
                        xytext=(3, 3),
                        fontsize=6.5,
                        color="#222222",
                    )

            if cmi_floor_val is not None and cmi_floor_val > 0.0:
                ax.axvline(
                    cmi_floor_val,
                    color="#555555",
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.7,
                    label=f"Sampling floor ({cmi_floor_val:.2e})",
                    zorder=1,
                )

            ax.set_xscale("log")
            ax.set_xlabel("Table CMI (nats, log scale)", fontsize=10)
            ax.set_ylabel(y_label, fontsize=10)
            ax.set_title(f"E3 {ds}: Pareto Tradeoff (Table CMI vs {stem_y})", fontsize=11)
            ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)

            leg = ax.legend(
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                fontsize=7.5,
                frameon=True,
            )
            fig.tight_layout()
            pdf_p, png_p = _save_fig(
                fig, out_dir, f"e3_{ds}_pareto_{stem_y}", extra_artists=[leg]
            )
            outputs.extend([pdf_p, png_p])

    return outputs


def plot_e3_rho_n2(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot per-dataset lines vs rho * N^2 with 95% confidence bands."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds].copy()
        ds_df["rho_n2"] = ds_df["rho"].astype(float) * (ds_df["n_train"].astype(float) ** 2)

        metric_specs = [
            ("tvd_to_opt", "2", "2-way TVD to OptRepair", "tvd_to_opt_2"),
            ("tvd_k", "2", "2-way TVD to Train", "tvd_2"),
            ("auc", "lr", "AUC (LogReg)", "auc_lr"),
        ]
        for metric, m_key, ylabel, stem_m in metric_specs:
            sub = ds_df[
                (ds_df["metric"].astype(str) == metric)
                & (ds_df["metric_key"].astype(str) == m_key)
            ]
            if sub.empty:
                continue

            meth_list = _ordered_methods(sub["method"].astype(str).unique())
            fig, ax = plt.subplots(figsize=(6.8, 4.6))
            for method in meth_list:
                msub = sub[sub["method"].astype(str) == method]
                pts: list[tuple[float, float, float, float]] = []
                for _, grp in msub.groupby(["eps", "n_frac"], sort=True):
                    x_v = float(grp["rho_n2"].mean())
                    vals = grp["value"].to_numpy(dtype=np.float64)
                    m_v, ci = _mean_ci95(vals)
                    pts.append((x_v, m_v, max(0.0, m_v - ci), m_v + ci))
                if not pts:
                    continue
                pts.sort(key=lambda t: t[0])
                xs = [p[0] for p in pts]
                means = [p[1] for p in pts]
                lows = [p[2] for p in pts]
                highs = [p[3] for p in pts]

                color, ls, marker = _method_style(method)
                x_arr = np.asarray(xs, dtype=np.float64)
                y_arr = np.asarray(means, dtype=np.float64)
                ax.plot(
                    x_arr,
                    y_arr,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=4.0,
                    linewidth=1.6,
                    label=_METHOD_LABELS.get(method, method),
                    zorder=3,
                )
                if np.any(np.asarray(highs) > np.asarray(lows)):
                    ax.fill_between(x_arr, lows, highs, color=color, alpha=0.10, zorder=2)

            ax.set_xscale("log")
            ax.set_xlabel(r"$\rho \cdot N^2$ (log scale)", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f"E3 {ds}: {ylabel} vs $\\rho \\cdot N^2$", fontsize=11)
            ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)
            leg = ax.legend(
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                fontsize=7.5,
                frameon=True,
            )
            fig.tight_layout()
            pdf_p, png_p = _save_fig(
                fig, out_dir, f"e3_{ds}_rho_n2_{stem_m}", extra_artists=[leg]
            )
            outputs.extend([pdf_p, png_p])

    return outputs


def generate_e3_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Read e3.csv and generate boxplots, Pareto tradeoffs, and rho*N^2 curves."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e3.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E3 results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        raise ValueError(f"E3 results CSV is empty: {csv_path}")

    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "e3")
    outputs: list[Path] = []
    outputs.extend(plot_e3_boxplots(df, out_dir=fig_dir, datasets=datasets, methods=methods))
    outputs.extend(plot_e3_pareto(df, out_dir=fig_dir, datasets=datasets, methods=methods))
    outputs.extend(plot_e3_rho_n2(df, out_dir=fig_dir, datasets=datasets, methods=methods))
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E3 figures from e3.csv.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    args = parser.parse_args(argv)

    ds_list = [p.strip() for p in args.datasets.split(",") if p.strip()] if args.datasets else None
    m_list = [p.strip() for p in args.methods.split(",") if p.strip()] if args.methods else None
    paths = generate_e3_plots(
        args.results_dir, out_dir=args.out_dir, datasets=ds_list, methods=m_list
    )
    if paths:
        print(f"Generated {len(paths)} E3 plot file(s) in {paths[0].parent}")
    else:
        print("No matching E3 metrics found to plot.")


if __name__ == "__main__":
    main()
