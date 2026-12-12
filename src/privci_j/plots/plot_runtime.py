"""E9 figures: runtime phase breakdowns, scaling vs d/|C|/k/N, and admission micro-benchmark."""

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

_PHASE_COLORS: dict[str, str] = {
    "admission": "#e45756",
    "init": "#72b7b2",
    "compress": "#bab0ac",
    "select": "#f58518",
    "measure": "#54a24b",
    "fit": "#4c78a8",
    "sample": "#b279a2",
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


def _ordered_methods(methods: Sequence[str]) -> list[str]:
    pref = [
        "privci_mst",
        "mst",
        "privci_aim",
        "aim",
        "privci_privbayes",
        "privbayes",
    ]
    rank = {m: i for i, m in enumerate(pref)}
    return sorted({str(m) for m in methods}, key=lambda m: (rank.get(m, 999), m))


def _enrich_scale_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Attach per-run_id dim_d, card_k, n_c, and privbayes_degree columns."""
    out = df.copy()
    for col, metric in (
        ("dim_d", "dim_d"),
        ("card_k", "card_k"),
        ("n_c", "n_constraints"),
        ("privbayes_degree", "privbayes_degree"),
    ):
        sub = out[out["metric"].astype(str) == metric]
        if not sub.empty:
            mapping = sub.groupby("run_id")["value"].first().to_dict()
            out[col] = out["run_id"].map(mapping)
        else:
            out[col] = np.nan
    return out


def plot_runtime_vs_dim(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot total runtime vs d (with PrivBayes k=2->1 transition annotation) and phase breakdown."""
    work = _enrich_scale_cols(df)
    if methods is not None:
        wanted = {str(m).strip().lower() for m in methods}
        work = work[work["method"].astype(str).str.lower().isin(wanted)]
    if work.empty:
        return []

    # Filter to dimension sweep slice (mode k, mode n_c, mode n_train)
    rt = work[work["metric"].astype(str) == "runtime_s"].copy()
    if rt.empty or rt["dim_d"].isna().all():
        return []
    rt["dim_d"] = rt["dim_d"].astype(int)
    rt["card_k"] = rt["card_k"].fillna(2).astype(int)
    rt["n_c"] = rt["n_c"].fillna(1).astype(int)

    anchor_k = int(rt["card_k"].mode().iloc[0])
    anchor_nc = int(rt["n_c"].mode().iloc[0])
    anchor_n = int(rt["n_train"].mode().iloc[0])
    dim_rt = rt[
        (rt["card_k"] == anchor_k)
        & (rt["n_c"] == anchor_nc)
        & (rt["n_train"] == anchor_n)
    ]
    if dim_rt.empty:
        dim_rt = rt

    tot = dim_rt[dim_rt["metric_key"].astype(str) == "total"]
    if tot.empty:
        return []

    outputs: list[Path] = []
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax0, ax1 = axes

    ordered = _ordered_methods(tot["method"].unique())
    ds_vals = sorted(tot["dim_d"].unique())

    for m in ordered:
        msub = tot[tot["method"].astype(str) == m]
        if msub.empty:
            continue
        xs = sorted(msub["dim_d"].unique())
        ys, cis = [], []
        for x in xs:
            mu, hw = _mean_ci95(msub[msub["dim_d"] == x]["value"].to_numpy(dtype=float))
            ys.append(max(1e-4, mu))
            cis.append(hw)
        color, ls, marker = _method_style(m)
        ax0.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=5,
            linewidth=1.8,
            label=_METHOD_LABELS.get(m, m),
        )

    # Annotate PrivBayes degree 2 -> 1 transition when present
    pb_rows = tot[tot["method"].astype(str).str.contains("privbayes")].dropna(
        subset=["privbayes_degree"]
    )
    if not pb_rows.empty:
        deg_by_d = pb_rows.groupby("dim_d")["privbayes_degree"].first().to_dict()
        trans_ds = [d for d, deg in sorted(deg_by_d.items()) if int(deg) == 1]
        if trans_ds and any(int(deg) >= 2 for deg in deg_by_d.values()):
            d_trans = min(trans_ds)
            ax0.axvline(d_trans, color="#b279a2", linestyle="--", linewidth=1.2, alpha=0.8)
            ax0.text(
                d_trans,
                ax0.get_ylim()[1] * 0.7 if ax0.get_ylim()[1] > 0 else 1.0,
                f" PrivBayes\n k: 2 → 1\n (d ≥ {d_trans})",
                color="#7c3e6b",
                fontsize=8,
                va="top",
            )

    ax0.set_yscale("log")
    ax0.set_xlabel("Dimensionality d")
    ax0.set_ylabel("Total Runtime (s, log scale)")
    ax0.set_title(f"End-to-End Runtime vs d (k={anchor_k}, N={anchor_n}, |C|={anchor_nc})")
    ax0.set_xticks(ds_vals)
    ax0.grid(True, which="both", linestyle=":", alpha=0.4)

    # Panel 2: Phase breakdown for structural methods at each d
    struct_methods = [m for m in ordered if m.startswith("privci_")] or ordered
    phases = ["admission", "init", "compress", "select", "measure", "fit", "sample"]
    bar_labels: list[str] = []
    bar_data: dict[str, list[float]] = {p: [] for p in phases}
    for d_val in ds_vals:
        for m in struct_methods:
            sub_dm = dim_rt[(dim_rt["dim_d"] == d_val) & (dim_rt["method"].astype(str) == m)]
            if sub_dm.empty:
                continue
            short_m = m.replace("privci_", "PCI-")
            bar_labels.append(f"d={d_val}\n{short_m}")
            for p in phases:
                pval = sub_dm[sub_dm["metric_key"].astype(str) == p]["value"]
                bar_data[p].append(float(pval.mean()) if not pval.empty else 0.0)

    if bar_labels:
        x_pos = np.arange(len(bar_labels))
        bottom = np.zeros(len(bar_labels), dtype=float)
        for p in phases:
            vals = np.asarray(bar_data[p], dtype=float)
            if np.all(vals == 0.0):
                continue
            ax1.bar(
                x_pos,
                vals,
                bottom=bottom,
                color=_PHASE_COLORS.get(p, "#999999"),
                label=p,
                width=0.72,
            )
            bottom += vals
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(bar_labels, fontsize=7, rotation=35, ha="right")
        ax1.set_ylabel("Mean Phase Time (s)")
        ax1.set_title("Phase Breakdown Across d")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.4)
        ax1.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True)

    handles, labels = ax0.get_legend_handles_labels()
    extra: list[Any] = []
    leg = None
    if handles:
        leg = fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(3, len(labels)),
            frameon=True,
            fontsize=8,
        )
        extra.append(leg)
    title = fig.suptitle("E9 Scalability with Dimensionality d", y=0.98)
    extra.append(title)
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.94))
    outputs.extend(_save_fig(fig, out_dir, "e9_runtime_vs_dim", extra_artists=extra))
    return outputs


def plot_runtime_vs_constraints_and_n(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot runtime scaling across |C|, cardinality k, and sample size N."""
    work = _enrich_scale_cols(df)
    if methods is not None:
        wanted = {str(m).strip().lower() for m in methods}
        work = work[work["method"].astype(str).str.lower().isin(wanted)]
    tot = work[(work["metric"].astype(str) == "runtime_s") & (work["metric_key"].astype(str) == "total")].copy()
    if tot.empty:
        return []

    tot["dim_d"] = tot["dim_d"].fillna(20).astype(int)
    tot["card_k"] = tot["card_k"].fillna(2).astype(int)
    tot["n_c"] = tot["n_c"].fillna(1).astype(int)
    anchor_d = int(tot["dim_d"].mode().iloc[0])
    anchor_k = int(tot["card_k"].mode().iloc[0])
    anchor_nc = int(tot["n_c"].mode().iloc[0])
    anchor_n = int(tot["n_train"].mode().iloc[0])

    # For card_k sweep, hold dim_d fixed: prefer anchor_d if >= 2 card_k values exist there,
    # otherwise pick the dim_d (at anchor_nc, anchor_n) with the most card_k levels (e.g. d=10).
    base_kn = tot[(tot["n_c"] == anchor_nc) & (tot["n_train"] == anchor_n)]
    if base_kn[base_kn["dim_d"] == anchor_d]["card_k"].nunique() >= 2:
        card_anchor_d = anchor_d
    elif not base_kn.empty:
        k_counts = base_kn.groupby("dim_d")["card_k"].nunique()
        card_anchor_d = int(k_counts.idxmax())
    else:
        card_anchor_d = anchor_d

    slices = [
        ("n_c", "Number of CI constraints |C|", tot[(tot["dim_d"] == anchor_d) & (tot["card_k"] == anchor_k) & (tot["n_train"] == anchor_n)]),
        ("card_k", f"Domain cardinality k (d={card_anchor_d})", tot[(tot["dim_d"] == card_anchor_d) & (tot["n_c"] == anchor_nc) & (tot["n_train"] == anchor_n)]),
        ("n_train", "Sample size N", tot[(tot["dim_d"] == anchor_d) & (tot["card_k"] == anchor_k) & (tot["n_c"] == anchor_nc)]),
    ]
    active = [(col, xlabel, sub) for col, xlabel, sub in slices if sub[col].nunique() >= 2]
    if not active:
        return []

    fig, axes = plt.subplots(1, len(active), figsize=(4.6 * len(active), 4.0), squeeze=False)
    ordered = _ordered_methods(tot["method"].unique())

    for ax, (col, xlabel, sub) in zip(axes[0], active):
        for m in ordered:
            msub = sub[sub["method"].astype(str) == m]
            if msub.empty:
                continue
            xs = sorted(msub[col].unique())
            ys = [max(1e-4, float(msub[msub[col] == x]["value"].mean())) for x in xs]
            color, ls, marker = _method_style(m)
            ax.plot(
                xs,
                ys,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=5,
                linewidth=1.8,
                label=_METHOD_LABELS.get(m, m),
            )
        ax.set_yscale("log")
        if col == "n_train":
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Total Runtime (s, log scale)")
        ax.grid(True, which="both", linestyle=":", alpha=0.4)

    handles, labels = axes[0][0].get_legend_handles_labels()
    extra: list[Any] = []
    if handles:
        leg = fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(3, len(labels)),
            frameon=True,
            fontsize=8,
        )
        extra.append(leg)
    title = fig.suptitle("E9 Runtime Scaling vs |C|, k, and N", y=0.98)
    extra.append(title)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.94))
    return list(_save_fig(fig, out_dir, "e9_runtime_scaling", extra_artists=extra))


def plot_admission_microbench(
    micro_df: pd.DataFrame,
    *,
    out_dir: Path,
) -> list[Path]:
    """Plot standalone MultiSepIndex.admits vs DSepIndex.admits latency across d and |C|."""
    if micro_df.empty:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax0, ax1 = axes

    for nc in sorted(micro_df["n_constraints"].unique()):
        sub = micro_df[micro_df["n_constraints"] == nc].sort_values("d")
        ax0.plot(
            sub["d"],
            sub["multi_sep_us_per_call"],
            marker="o",
            linestyle="-",
            linewidth=1.8,
            label=f"MultiSepIndex (|C|={nc})",
        )
        ax1.plot(
            sub["d"],
            sub["dsep_us_per_call"],
            marker="s",
            linestyle="--",
            linewidth=1.8,
            label=f"DSepIndex (|C|={nc})",
        )

    for ax, title_s in (
        (ax0, "MultiSepIndex.admits (Union-Find)"),
        (ax1, "DSepIndex.admits (NetworkX DAG)"),
    ):
        ax.set_yscale("log")
        ax.set_xlabel("Dimensionality d")
        ax.set_ylabel("Latency per admits() call (µs, log)")
        ax.set_title(title_s)
        ax.set_xticks(sorted(micro_df["d"].unique()))
        ax.grid(True, which="both", linestyle=":", alpha=0.4)
        ax.legend(loc="best", fontsize=8, frameon=True)

    title = fig.suptitle("E9 Standalone Admission-Test Micro-Benchmark", y=1.02)
    return list(_save_fig(fig, out_dir, "e9_admission_microbench", extra_artists=[title]))


def plot_aim_rejections_and_memory(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot PrivCI-AIM rejected candidate counts and admission overhead fraction across d and |C|."""
    work = _enrich_scale_cols(df)
    if methods is not None:
        wanted = {str(m).strip().lower() for m in methods}
        work = work[work["method"].astype(str).str.lower().isin(wanted)]
    sub_frac = work[work["metric"].astype(str) == "admission_overhead_frac"].copy()
    sub_rej = work[work["metric"].astype(str) == "n_rejected_total"].copy()
    if sub_frac.empty and sub_rej.empty:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax0, ax1 = axes

    if not sub_frac.empty:
        sub_frac["dim_d"] = sub_frac["dim_d"].fillna(20).astype(int)
        sub_frac["card_k"] = sub_frac["card_k"].fillna(2).astype(int)
        sub_frac["n_c"] = sub_frac["n_c"].fillna(1).astype(int)
        ak = int(sub_frac["card_k"].mode().iloc[0])
        anc = int(sub_frac["n_c"].mode().iloc[0])
        an = int(sub_frac["n_train"].mode().iloc[0])
        anc_frac = sub_frac[
            (sub_frac["card_k"] == ak)
            & (sub_frac["n_c"] == anc)
            & (sub_frac["n_train"] == an)
        ]
        if not anc_frac.empty:
            sub_frac = anc_frac
        struct = [m for m in _ordered_methods(sub_frac["method"].unique()) if m.startswith("privci_")]
        for m in struct:
            msub = sub_frac[sub_frac["method"].astype(str) == m]
            xs = sorted(msub["dim_d"].unique())
            ys = [100.0 * float(msub[msub["dim_d"] == x]["value"].mean()) for x in xs]
            color, ls, marker = _method_style(m)
            ax0.plot(xs, ys, color=color, linestyle=ls, marker=marker, linewidth=1.8, label=_METHOD_LABELS.get(m, m))
        ax0.set_xlabel("Dimensionality d")
        ax0.set_ylabel("Admission Time (% of Total Runtime)")
        ax0.set_title("Admission Overhead Fraction vs d")
        ax0.set_xticks(sorted(sub_frac["dim_d"].unique()))
        ax0.grid(True, linestyle=":", alpha=0.45)
        ax0.legend(loc="best", fontsize=8, frameon=True)

    if not sub_rej.empty:
        sub_rej["dim_d"] = sub_rej["dim_d"].fillna(20).astype(int)
        sub_rej["card_k"] = sub_rej["card_k"].fillna(2).astype(int)
        sub_rej["n_c"] = sub_rej["n_c"].fillna(1).astype(int)
        rk = int(sub_rej["card_k"].mode().iloc[0])
        rnc = int(sub_rej["n_c"].mode().iloc[0])
        rn = int(sub_rej["n_train"].mode().iloc[0])
        anc_rej = sub_rej[
            (sub_rej["card_k"] == rk)
            & (sub_rej["n_c"] == rnc)
            & (sub_rej["n_train"] == rn)
        ]
        if not anc_rej.empty:
            sub_rej = anc_rej
        aim_rej = sub_rej[sub_rej["method"].astype(str) == "privci_aim"]
        if aim_rej.empty:
            aim_rej = sub_rej[sub_rej["method"].astype(str).str.startswith("privci_")]
        for m in _ordered_methods(aim_rej["method"].unique()):
            msub = aim_rej[aim_rej["method"].astype(str) == m]
            xs = sorted(msub["dim_d"].unique())
            ys = [float(msub[msub["dim_d"] == x]["value"].mean()) for x in xs]
            color, ls, marker = _method_style(m)
            ax1.plot(xs, ys, color=color, linestyle=ls, marker=marker, linewidth=1.8, label=_METHOD_LABELS.get(m, m))
        ax1.set_xlabel("Dimensionality d")
        ax1.set_ylabel("Total Rejected Candidates")
        ax1.set_title("Structural Candidate Rejections vs d")
        ax1.set_xticks(sorted(aim_rej["dim_d"].unique()))
        ax1.grid(True, linestyle=":", alpha=0.45)
        ax1.legend(loc="best", fontsize=8, frameon=True)

    title = fig.suptitle("E9 Admission Overhead & Candidate Rejections", y=0.98)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    return list(_save_fig(fig, out_dir, "e9_admission_overhead", extra_artists=[title]))


def generate_runtime_plots(
    results_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Generate all E9 Scalability PDF and PNG figures from e9.csv and e9_admission_microbench.csv."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e9.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E9 results CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "runtime")

    outputs: list[Path] = []
    outputs.extend(plot_runtime_vs_dim(df, out_dir=fig_dir, methods=methods))
    outputs.extend(plot_runtime_vs_constraints_and_n(df, out_dir=fig_dir, methods=methods))
    outputs.extend(plot_aim_rejections_and_memory(df, out_dir=fig_dir, methods=methods))

    micro_path = res_dir / "e9_admission_microbench.csv"
    if micro_path.is_file():
        micro_df = pd.read_csv(micro_path, encoding="utf-8")
        outputs.extend(plot_admission_microbench(micro_df, out_dir=fig_dir))

    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E9 Scalability figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    args = parser.parse_args(argv)

    ms = [s.strip() for s in args.methods.split(",") if s.strip()] if args.methods else None
    outputs = generate_runtime_plots(
        args.results_dir, out_dir=args.out_dir, methods=ms
    )
    print(f"Generated {len(outputs)} E9 plot files.")


if __name__ == "__main__":
    main()
