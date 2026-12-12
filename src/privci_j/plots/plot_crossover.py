"""Crossover line plots (vs rho * N^2) and winner-map heatmaps for E2."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Consistent method family colours and enforcement linestyles (Section 15)
_FAMILY_COLORS: dict[str, str] = {
    "aim": "#4c78a8",
    "mst": "#54a24b",
    "privbayes": "#b279a2",
    "privcir": "#e45756",
    "prefair": "#f58518",
}

_METHOD_LABELS: dict[str, str] = {
    "privci_aim": "PrivCI-AIM (struct)",
    "privci_aim_planned": "PrivCI-AIM (planned)",
    "privci_aim_triangulated": "PrivCI-AIM (triangulated)",
    "privci_aim_direct_only": "PrivCI-AIM (direct-only)",
    "aim+repair": "AIM+Repair",
    "aim+repair_c3": "AIM+Repair (3-cycle)",
    "aim+decouple": "AIM+Decouple",
    "aim": "AIM (unconstrained)",
    "privci_mst": "PrivCI-MST (struct)",
    "mst+repair": "MST+Repair",
    "mst+repair_c3": "MST+Repair (3-cycle)",
    "mst+decouple": "MST+Decouple",
    "mst": "MST (unconstrained)",
    "privci_privbayes": "PrivCI-PrivBayes (d-sep)",
    "privci_privbayes_moral": "PrivCI-PrivBayes (moral)",
    "privbayes+repair": "PrivBayes+Repair",
    "privbayes+repair_c3": "PrivBayes+Repair (3-cycle)",
    "privbayes+decouple": "PrivBayes+Decouple",
    "privbayes": "PrivBayes (unconstrained)",
    "privcir": "PrivCIR (soft)",
    "prefair_g": "PreFair-G",
}


def _method_style(method: str) -> tuple[str, str, str]:
    m = str(method).strip().lower()
    if m == "privci_aim_triangulated":
        return "#72b7b2", "--", "P"
    if m == "privci_aim_direct_only":
        return "#d62728", "-.", "X"
    if m == "privci_aim_planned":
        return "#1f4e79", ":", "*"

    if "aim" in m:
        color = _FAMILY_COLORS["aim"]
    elif "mst" in m:
        color = _FAMILY_COLORS["mst"]
    elif "privbayes" in m:
        color = _FAMILY_COLORS["privbayes"]
    elif "privcir" in m:
        color = _FAMILY_COLORS["privcir"]
    elif "prefair" in m:
        color = _FAMILY_COLORS["prefair"]
    else:
        color = "#79706e"

    if m == "privci_privbayes_moral":
        ls, marker = "-", "v"
    elif m.startswith("privci_") or m == "prefair_g":
        ls, marker = "-", "o"
    elif m.endswith("+repair_c3"):
        ls, marker = "-.", "P"
    elif m.endswith("+repair"):
        ls, marker = "--", "s"
    elif m.endswith("+decouple"):
        ls, marker = "-.", "^"
    elif m == "privcir":
        ls, marker = ":", "D"
    else:
        ls, marker = ":", "x"
    return color, ls, marker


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


def _scenario_label(dataset: str, structures: Mapping[str, dict[str, Any]], run_ids: Sequence[str]) -> str:
    for rid in run_ids:
        payload = structures.get(str(rid))
        if payload and isinstance(payload.get("b4_params"), dict):
            bp = payload["b4_params"]
            return (
                f"a={bp.get('a')}, b={bp.get('b')}, c={bp.get('c')} "
                f"(m={bp.get('m')}, k={bp.get('k')}, d={bp.get('d')})"
            )
    return str(dataset)


def _scenario_sort_key(dataset: str, structures: Mapping[str, dict[str, Any]], run_ids: Sequence[str]) -> tuple[float, float, str]:
    for rid in run_ids:
        payload = structures.get(str(rid))
        if payload and isinstance(payload.get("b4_params"), dict):
            bp = payload["b4_params"]
            return (float(bp.get("a", 0.0)), float(bp.get("b", 0.0)), str(dataset))
    return (0.0, 0.0, str(dataset))


def _scenario_truth(
    structures: Mapping[str, dict[str, Any]],
    run_ids: Sequence[str],
) -> dict[str, Any] | None:
    for rid in run_ids:
        payload = structures.get(str(rid))
        if payload and isinstance(payload.get("b4_truth"), dict):
            return payload["b4_truth"]
    return None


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


def _plot_crossover_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    title: str,
    ylabel: str,
    *,
    ref_lines: Sequence[tuple[float, str, str, str]] = (),
) -> None:
    work = sub.copy()
    work["rho_n2"] = work["rho"].astype(float) * (work["n_train"].astype(float) ** 2)

    methods = sorted(
        work["method"].astype(str).unique(),
        key=lambda m: (0 if m.startswith("privci_") else 1 if "+repair" in m else 2 if "+decouple" in m else 3, m),
    )

    for method in methods:
        msub = work[work["method"].astype(str) == method]
        xs = sorted(msub["rho_n2"].unique())
        means, lows, highs = [], [], []
        for x_val in xs:
            vals = msub[msub["rho_n2"] == x_val]["value"].to_numpy(dtype=np.float64)
            m_val, ci = _mean_ci95(vals)
            means.append(m_val)
            lows.append(max(0.0, m_val - ci))
            highs.append(m_val + ci)

        color, ls, marker = _method_style(method)
        label = _METHOD_LABELS.get(method, method)
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(means, dtype=np.float64)
        ax.plot(
            x_arr,
            y_arr,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=4.5,
            linewidth=1.8,
            label=label,
            zorder=3,
        )
        if np.any(np.asarray(highs) > np.asarray(lows)):
            ax.fill_between(x_arr, lows, highs, color=color, alpha=0.12, zorder=2)

    for y_val, r_color, r_ls, r_label in ref_lines:
        ax.axhline(
            y_val,
            color=r_color,
            linestyle=r_ls,
            linewidth=1.2,
            alpha=0.55,
            label=r_label,
            zorder=1,
        )

    ax.set_xscale("log")
    ax.set_xlabel(r"$\rho \cdot N^2$ (log scale)", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)


def _kl_exact_ref_lines(
    metric: str,
    metric_key: str,
    structures: Mapping[str, dict[str, Any]],
    run_ids: Sequence[str],
) -> list[tuple[float, str, str, str]]:
    if metric != "kl_exact" or str(metric_key) != "true":
        return []
    truth = _scenario_truth(structures, run_ids)
    if not truth:
        return []
    lines: list[tuple[float, str, str, str]] = []
    rc = truth.get("true_repair_cost")
    if rc is not None and math.isfinite(float(rc)):
        lines.append((float(rc), "#6c757d", ":", "Pop. repair cost CMI(X;Y|Z)"))
    bc = truth.get("true_bestsplit_cost")
    if bc is not None and math.isfinite(float(bc)):
        lines.append((float(bc), "#e45756", "-.", "Pop. BestSplit CMI(L;R|Z)"))
    return lines


def plot_crossover_curves(
    df: pd.DataFrame,
    structures: Mapping[str, dict[str, Any]],
    *,
    metric: str = "tvd_to_opt",
    metric_key: str = "2",
    out_dir: Path,
) -> list[Path]:
    """Plot metric vs rho * N^2 per B4 scenario and as a combined multi-panel figure."""
    sub = df[
        (df["metric"].astype(str) == metric)
        & (df["metric_key"].astype(str) == str(metric_key))
    ]
    if sub.empty:
        return []

    datasets = sorted(
        sub["dataset"].astype(str).unique(),
        key=lambda ds: _scenario_sort_key(
            ds,
            structures,
            sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique(),
        ),
    )

    ylabel = (
        f"TVD to OptRepair (k={metric_key})"
        if metric == "tvd_to_opt"
        else f"KL(P_{metric_key} || P_hat) [nats]"
        if metric == "kl_exact"
        else f"{metric} ({metric_key})"
    )

    outputs: list[Path] = []
    for ds in datasets:
        ds_sub = sub[sub["dataset"].astype(str) == ds]
        ds_rids = ds_sub["run_id"].astype(str).unique()
        title = _scenario_label(ds, structures, ds_rids)
        ref_lines = _kl_exact_ref_lines(metric, metric_key, structures, ds_rids)
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        _plot_crossover_panel(ax, ds_sub, title, ylabel, ref_lines=ref_lines)
        ax.legend(fontsize=8, frameon=True, loc="best")
        fig.tight_layout()
        pdf_p, png_p = _save_fig(fig, out_dir, f"crossover_{metric}_{metric_key}_{ds}")
        outputs.extend([pdf_p, png_p])

    if len(datasets) >= 1:
        n_panels = len(datasets)
        fig, axes = plt.subplots(
            1, n_panels, figsize=(max(6.0, 4.8 * n_panels), 4.6), sharey=True
        )
        axes_arr = np.atleast_1d(axes).ravel()
        handle_map: dict[str, Any] = {}
        for idx, ds in enumerate(datasets):
            ds_sub = sub[sub["dataset"].astype(str) == ds]
            ds_rids = ds_sub["run_id"].astype(str).unique()
            title = _scenario_label(ds, structures, ds_rids)
            ref_lines = _kl_exact_ref_lines(metric, metric_key, structures, ds_rids)
            _plot_crossover_panel(
                axes_arr[idx],
                ds_sub,
                title,
                ylabel if idx == 0 else "",
                ref_lines=ref_lines,
            )
            for h, lbl in zip(*axes_arr[idx].get_legend_handles_labels()):
                handle_map.setdefault(lbl, h)

        extra_artists: list[Any] = []
        suptitle = fig.suptitle(f"E2 Controlled Crossover: {ylabel}", fontsize=11.5, y=0.98)
        extra_artists.append(suptitle)
        if handle_map:
            labels = list(handle_map.keys())
            handles = [handle_map[lbl] for lbl in labels]
            legend = fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=min(4, len(handles)),
                fontsize=8,
                frameon=True,
            )
            extra_artists.append(legend)
            fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.94))
        else:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        pdf_p, png_p = _save_fig(
            fig,
            out_dir,
            f"crossover_{metric}_{metric_key}_all",
            extra_artists=extra_artists,
        )
        outputs.extend([pdf_p, png_p])

    return outputs


def plot_winner_heatmap(
    df: pd.DataFrame,
    structures: Mapping[str, dict[str, Any]],
    *,
    metric: str = "tvd_to_opt",
    metric_key: str = "2",
    x_axis: str = "rho_n2",
    n_train: int | None = None,
    stem_suffix: str = "",
    out_dir: Path,
) -> tuple[Path, Path] | None:
    """Plot winner-map heatmap across proxy strengths and privacy/data scale."""
    sub = df[
        (df["metric"].astype(str) == metric)
        & (df["metric_key"].astype(str) == str(metric_key))
        & (~df["method"].astype(str).isin(["aim", "mst", "privbayes"]))
    ].copy()
    if n_train is not None and "n_train" in sub.columns:
        sub = sub[sub["n_train"].astype(int) == int(n_train)]
    if sub.empty:
        return None

    if x_axis == "rho_n2":
        sub["x_col"] = sub["rho"].astype(float) * (sub["n_train"].astype(float) ** 2)
        x_label = r"$\rho \cdot N^2$"
        fmt_x = lambda v: f"{v:.2g}"
    elif x_axis == "eps":
        sub["x_col"] = sub["eps"].astype(float)
        x_label = r"Privacy budget $\varepsilon$"
        fmt_x = lambda v: f"{v:g}"
    else:
        raise ValueError(f"x_axis must be 'rho_n2' or 'eps', got {x_axis!r}.")

    datasets = sorted(
        sub["dataset"].astype(str).unique(),
        key=lambda ds: _scenario_sort_key(
            ds,
            structures,
            sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique(),
        ),
    )
    x_vals = sorted(sub["x_col"].unique())
    methods = sorted(sub["method"].astype(str).unique())
    if not datasets or not x_vals or not methods:
        return None

    palette = [
        "#4c78a8",
        "#f58518",
        "#54a24b",
        "#e45756",
        "#b279a2",
        "#72b7b2",
        "#ff9da6",
        "#9d755d",
        "#eeca3b",
        "#bab0ac",
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#17becf",
    ]
    method_to_idx = {m: i for i, m in enumerate(methods)}

    grid_idx = np.full((len(datasets), len(x_vals)), -1, dtype=int)
    annots: list[list[str]] = [["" for _ in x_vals] for _ in datasets]

    for r_i, ds in enumerate(datasets):
        for c_j, xv in enumerate(x_vals):
            cell = sub[(sub["dataset"].astype(str) == ds) & (sub["x_col"] == xv)]
            if cell.empty:
                continue
            by_m = cell.groupby("method")["value"].mean()
            best_m = str(by_m.idxmin())
            best_v = float(by_m.min())
            grid_idx[r_i, c_j] = method_to_idx[best_m]
            short = _METHOD_LABELS.get(best_m, best_m).replace(" (struct)", "")
            annots[r_i][c_j] = f"{short}\n{best_v:.4f}"

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap([palette[i % len(palette)] for i in range(len(methods))])
    fig, ax = plt.subplots(
        figsize=(max(6.2, 1.35 * len(x_vals) + 2.2), max(3.6, 0.9 * len(datasets) + 1.8))
    )
    masked = np.ma.masked_where(grid_idx < 0, grid_idx)
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(1, len(methods) - 1), aspect="auto")

    for r_i in range(len(datasets)):
        for c_j in range(len(x_vals)):
            if grid_idx[r_i, c_j] >= 0:
                ax.text(
                    c_j,
                    r_i,
                    annots[r_i][c_j],
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#111111",
                    fontweight="medium",
                )

    y_labels = [
        _scenario_label(ds, structures, sub[sub["dataset"].astype(str) == ds]["run_id"].astype(str).unique())
        for ds in datasets
    ]
    ax.set_xticks(np.arange(len(x_vals)))
    ax.set_xticklabels([fmt_x(v) for v in x_vals], fontsize=8.5)
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel("B4 Scenario", fontsize=10)
    n_suffix = f" (N={int(n_train)})" if n_train is not None else ""
    ax.set_title(f"E2 Winner Map ({metric}, key={metric_key}){n_suffix}", fontsize=11)

    present_indices = sorted({int(v) for v in grid_idx.ravel() if v >= 0})
    legend_patches = [
        Patch(
            facecolor=palette[i % len(palette)],
            edgecolor="#222222",
            label=_METHOD_LABELS.get(methods[i], methods[i]),
        )
        for i in present_indices
    ]
    extra_artists: list[Any] = []
    if legend_patches:
        legend = ax.legend(
            handles=legend_patches,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=min(3, len(legend_patches)),
            fontsize=8,
            frameon=True,
        )
        extra_artists.append(legend)

    fig.tight_layout()
    return _save_fig(
        fig,
        out_dir,
        f"winner_map_{metric}_{metric_key}_{x_axis}{stem_suffix}",
        extra_artists=extra_artists,
    )


def generate_crossover_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """Read e2.csv + structures/*.json and generate crossover and winner-map PDF/PNGs."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e2.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E2 results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        raise ValueError(f"E2 results CSV is empty: {csv_path}")

    structures = _load_structures(res_dir / "structures")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "crossover")
    n_vals = (
        sorted({int(x) for x in df["n_train"].dropna().unique()})
        if "n_train" in df.columns
        else []
    )

    outputs: list[Path] = []
    for metric, key in (
        ("tvd_to_opt", "2"),
        ("tvd_to_opt", "1"),
        ("tvd_to_opt", "workload"),
        ("kl_exact", "true"),
    ):
        outputs.extend(
            plot_crossover_curves(
                df, structures, metric=metric, metric_key=key, out_dir=fig_dir
            )
        )
        res_rho = plot_winner_heatmap(
            df,
            structures,
            metric=metric,
            metric_key=key,
            x_axis="rho_n2",
            out_dir=fig_dir,
        )
        if res_rho is not None:
            outputs.extend(res_rho)

        if len(n_vals) > 1:
            for nv in n_vals:
                res_n = plot_winner_heatmap(
                    df,
                    structures,
                    metric=metric,
                    metric_key=key,
                    x_axis="eps",
                    n_train=nv,
                    stem_suffix=f"_n{nv}",
                    out_dir=fig_dir,
                )
                if res_n is not None:
                    outputs.extend(res_n)
            res_eps = plot_winner_heatmap(
                df,
                structures,
                metric=metric,
                metric_key=key,
                x_axis="eps",
                n_train=n_vals[-1],
                out_dir=fig_dir,
            )
            if res_eps is not None:
                outputs.extend(res_eps)
        else:
            res_eps = plot_winner_heatmap(
                df,
                structures,
                metric=metric,
                metric_key=key,
                x_axis="eps",
                out_dir=fig_dir,
            )
            if res_eps is not None:
                outputs.extend(res_eps)

    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate E2 crossover curves and winner-map heatmaps."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/journal",
        help="Directory containing e2.csv and structures/*.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Figure output directory (defaults to <results-dir>/figures/crossover).",
    )
    args = parser.parse_args(argv)
    paths = generate_crossover_plots(args.results_dir, out_dir=args.out_dir)
    if paths:
        print(f"Generated {len(paths)} crossover plot file(s) in {paths[0].parent}")
    else:
        print("No matching E2 metrics found to plot.")


if __name__ == "__main__":
    main()
