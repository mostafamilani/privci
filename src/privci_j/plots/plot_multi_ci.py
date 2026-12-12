"""E5 figures: utility, residual CMI, per-cycle repair conflict, and admission time vs |C|."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style

_EXTRA_LABELS: dict[str, str] = {
    **_METHOD_LABELS,
    "mst+repair_c3": "MST+Repair (3-cycle)",
    "aim+repair_c3": "AIM+Repair (3-cycle)",
    "privbayes+repair_c3": "PrivBayes+Repair (3-cycle)",
}


def _e5_style(method: str) -> tuple[str, Any, str]:
    color, ls, marker = _method_style(method)
    if str(method).strip().lower().endswith("+repair_c3"):
        return color, (0, (3, 1, 1, 1)), "P"
    return color, ls, marker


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
        "mst+repair",
        "mst+repair_c3",
        "mst+decouple",
        "mst",
        "privci_aim",
        "aim+repair",
        "aim+repair_c3",
        "aim+decouple",
        "aim",
        "privci_privbayes",
        "privbayes+repair",
        "privbayes+repair_c3",
        "privbayes+decouple",
        "privbayes",
        "prefair_g",
        "privcir",
    ]
    rank = {m: i for i, m in enumerate(pref)}
    return sorted({str(m) for m in methods}, key=lambda m: (rank.get(m, 999), m))


def _attach_n_constraints(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["n_c"] = (
        out["constraint_set"]
        .astype(str)
        .str.extract(r"(\d+)", expand=False)
        .astype(int)
    )
    return out


def _filter_df(
    df: pd.DataFrame,
    datasets: Sequence[str] | None,
    methods: Sequence[str] | None,
) -> pd.DataFrame:
    out = _attach_n_constraints(df)
    if datasets is not None:
        wanted_ds = {str(d).strip().lower() for d in datasets}
        out = out[out["dataset"].astype(str).str.lower().isin(wanted_ds)]
    if methods is not None:
        wanted_m = {str(m).strip().lower() for m in methods}
        out = out[out["method"].astype(str).str.lower().isin(wanted_m)]
    return out


def plot_e5_utility_vs_constraints(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot 2-way TVD and downstream AUC vs number of constraints |C| per dataset."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        panels: list[tuple[str, str, str]] = [("tvd_k", "2", "2-way TVD (lower is better)")]
        for clf in ("lr", "xgb"):
            has_clf = not ds_df[
                (ds_df["metric"].astype(str) == "auc")
                & (ds_df["metric_key"].astype(str) == clf)
            ].empty
            if has_clf:
                panels.append(("auc", clf, f"AUC ({clf.upper()})"))

        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(4.8 * len(panels), 4.0),
            squeeze=False,
        )
        ordered = _ordered_methods(ds_df["method"].unique())

        for ax, (metric, mkey, ylabel) in zip(axes[0], panels):
            sub = ds_df[
                (ds_df["metric"].astype(str) == metric)
                & (ds_df["metric_key"].astype(str) == mkey)
            ]
            if sub.empty:
                ax.set_visible(False)
                continue
            for m in ordered:
                msub = sub[sub["method"].astype(str) == m]
                if msub.empty:
                    continue
                xs = sorted(msub["n_c"].unique())
                ys, ci_vals = [], []
                for x in xs:
                    mu, hw = _mean_ci95(msub[msub["n_c"] == x]["value"].to_numpy(dtype=float))
                    ys.append(mu)
                    ci_vals.append(hw)
                color, ls, marker = _e5_style(m)
                y_arr = np.asarray(ys, dtype=float)
                c_arr = np.asarray(ci_vals, dtype=float)
                ax.plot(
                    xs,
                    y_arr,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=5,
                    linewidth=1.8,
                    label=_EXTRA_LABELS.get(m, m),
                )
                if np.any(c_arr > 0):
                    ax.fill_between(
                        xs,
                        np.maximum(0.0, y_arr - c_arr),
                        y_arr + c_arr,
                        color=color,
                        alpha=0.14,
                    )
            ax.set_xlabel("Number of CI constraints |C|")
            ax.set_ylabel(ylabel)
            ax.set_xticks(sorted(sub["n_c"].unique()))
            ax.grid(True, linestyle=":", alpha=0.45)

        handles, labels = axes[0][0].get_legend_handles_labels()
        extra: list[Any] = []
        if handles:
            leg = fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=min(4, len(labels)),
                frameon=True,
                fontsize=8,
            )
            extra.append(leg)
        title = fig.suptitle(f"E5 Multi-CI Utility vs |C| ({ds})", y=0.98)
        extra.append(title)
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.94))
        outputs.extend(_save_fig(fig, out_dir, f"e5_utility_{ds}", extra_artists=extra))

    return outputs


def plot_e5_residual_cmi_vs_constraints(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot max_table_cmi vs |C| and per-cycle sequential-repair conflict trajectories."""
    work = _filter_df(df, datasets, methods)
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        cyc_df = ds_df[ds_df["metric"].astype(str) == "repair_cycle_cmi"].copy()
        has_cyc = not cyc_df.empty

        fig, axes = plt.subplots(
            1,
            2 if has_cyc else 1,
            figsize=(10.4 if has_cyc else 5.6, 4.2),
            squeeze=False,
        )

        # Panel 1: max_table_cmi vs |C|
        ax0 = axes[0][0]
        sub = ds_df[ds_df["metric"].astype(str) == "max_table_cmi"]
        ordered = _ordered_methods(sub["method"].unique())
        for m in ordered:
            msub = sub[sub["method"].astype(str) == m]
            if msub.empty:
                continue
            xs = sorted(msub["n_c"].unique())
            ys = [
                max(
                    1e-9,
                    float(msub[msub["n_c"] == x]["value"].mean()),
                )
                for x in xs
            ]
            color, ls, marker = _e5_style(m)
            ax0.plot(
                xs,
                ys,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=5,
                linewidth=1.8,
                label=_EXTRA_LABELS.get(m, m),
            )
        ax0.axhline(1e-8, color="#333333", linestyle=":", linewidth=1.1, label="Structural model_cmi ≤ 1e-8")
        ax0.set_yscale("log")
        ax0.set_xlabel("Number of CI constraints |C|")
        ax0.set_ylabel("max_c table_cmi (nats, log scale)")
        ax0.set_title("Worst-case Residual Violation vs |C|")
        if not sub.empty:
            ax0.set_xticks(sorted(sub["n_c"].unique()))
        ax0.grid(True, which="both", linestyle=":", alpha=0.4)

        extra: list[Any] = []
        if has_cyc:
            ax1 = axes[0][1]
            max_nc = int(cyc_df["n_c"].max())
            cyc_sub = cyc_df[cyc_df["n_c"] == max_nc].copy()
            # Prefer a 3-cycle repair method if available, else any repair method with cycles
            c3_methods = [m for m in _ordered_methods(cyc_sub["method"].unique()) if m.endswith("+repair_c3")]
            chosen_m = c3_methods[0] if c3_methods else _ordered_methods(cyc_sub["method"].unique())[0]
            m_df = cyc_sub[cyc_sub["method"].astype(str) == chosen_m].copy()
            extracted = m_df["metric_key"].astype(str).str.extract(r"^cycle_(\d+)_(.+)$")
            m_df["cycle"] = extracted[0].astype(int)
            m_df["c_name"] = extracted[1].astype(str)

            for c_name in sorted(m_df["c_name"].unique()):
                c_rows = m_df[m_df["c_name"] == c_name]
                xs = sorted(c_rows["cycle"].unique())
                ys = [max(1e-9, float(c_rows[c_rows["cycle"] == x]["value"].mean())) for x in xs]
                ax1.plot(xs, ys, marker="o", linewidth=1.8, label=c_name)
            ax1.set_yscale("log")
            ax1.set_xlabel("Sequential Repair Cycle")
            ax1.set_ylabel("Post-cycle Empirical CMI (nats)")
            ax1.set_title(f"{_EXTRA_LABELS.get(chosen_m, chosen_m)} (|C|={max_nc})")
            ax1.set_xticks(sorted(m_df["cycle"].unique()))
            ax1.grid(True, which="both", linestyle=":", alpha=0.4)
            ax1.legend(loc="best", fontsize=8, frameon=True)

        handles, labels = ax0.get_legend_handles_labels()
        if handles:
            leg = fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=min(4, len(labels)),
                frameon=True,
                fontsize=8,
            )
            extra.append(leg)
        title = fig.suptitle(f"E5 Multi-CI Residual CMI & Repair Conflict ({ds})", y=0.98)
        extra.append(title)
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.94))
        outputs.extend(_save_fig(fig, out_dir, f"e5_cmi_{ds}", extra_artists=extra))

    return outputs


def plot_e5_admission_time(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Plot admission-test runtime (seconds) vs |C| for structural methods."""
    work = _filter_df(df, datasets, methods)
    adm = work[work["metric"].astype(str) == "runtime_s"]
    adm = adm[adm["metric_key"].astype(str) == "admission"]
    if adm.empty:
        return []

    outputs: list[Path] = []
    ds_list = sorted(adm["dataset"].astype(str).unique())
    if not ds_list:
        return []
    # Facet per dataset to avoid cross-dataset dropout bias when datasets have different max |C|
    fig, axes = plt.subplots(
        1,
        len(ds_list),
        figsize=(max(5.8, 4.4 * len(ds_list)), 4.2),
        squeeze=False,
        sharey=True,
    )
    structural = [
        m
        for m in _ordered_methods(adm["method"].unique())
        if m.startswith("privci_") or m == "prefair_g"
    ]
    handle_map: dict[str, Any] = {}
    for idx, (ax, ds) in enumerate(zip(axes[0], ds_list)):
        ds_adm = adm[adm["dataset"].astype(str) == ds]
        for m in structural:
            msub = ds_adm[ds_adm["method"].astype(str) == m]
            if msub.empty:
                continue
            xs = sorted(msub["n_c"].unique())
            ys, cis = [], []
            for x in xs:
                mu, hw = _mean_ci95(msub[msub["n_c"] == x]["value"].to_numpy(dtype=float))
                ys.append(mu)
                cis.append(hw)
            color, ls, marker = _e5_style(m)
            y_arr = np.asarray(ys, dtype=float)
            c_arr = np.asarray(cis, dtype=float)
            lbl = _EXTRA_LABELS.get(m, m)
            line = ax.plot(
                xs,
                y_arr,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=5,
                linewidth=1.8,
                label=lbl,
            )
            if line:
                handle_map.setdefault(lbl, line[0])
            if np.any(c_arr > 0):
                ax.fill_between(
                    xs,
                    np.maximum(0.0, y_arr - c_arr),
                    y_arr + c_arr,
                    color=color,
                    alpha=0.14,
                )

        ax.set_xlabel("Number of CI constraints |C|")
        if idx == 0:
            ax.set_ylabel("Admission Time (s)")
        ax.set_title(ds)
        ax.set_xticks(sorted(ds_adm["n_c"].unique()))
        ax.grid(True, linestyle=":", alpha=0.45)

    extra: list[Any] = []
    sup = fig.suptitle("E5 Structural Admission Overhead vs |C|", y=0.98)
    extra.append(sup)
    if handle_map:
        lbls = list(handle_map.keys())
        leg = fig.legend(
            [handle_map[l] for l in lbls],
            lbls,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(4, len(lbls)),
            frameon=True,
            fontsize=8,
        )
        extra.append(leg)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.94))
    outputs.extend(_save_fig(fig, out_dir, "e5_admission_time", extra_artists=extra))
    return outputs


def generate_multi_ci_plots(
    results_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
) -> list[Path]:
    """Generate all E5 Multi-CI PDF and PNG figures from results/journal/e5.csv."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e5.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"E5 results CSV not found: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "multi_ci")

    outputs: list[Path] = []
    outputs.extend(
        plot_e5_utility_vs_constraints(df, out_dir=fig_dir, datasets=datasets, methods=methods)
    )
    outputs.extend(
        plot_e5_residual_cmi_vs_constraints(df, out_dir=fig_dir, datasets=datasets, methods=methods)
    )
    outputs.extend(
        plot_e5_admission_time(df, out_dir=fig_dir, datasets=datasets, methods=methods)
    )
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E5 Multi-CI figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None)
    args = parser.parse_args(argv)

    ds = [s.strip() for s in args.datasets.split(",") if s.strip()] if args.datasets else None
    ms = [s.strip() for s in args.methods.split(",") if s.strip()] if args.methods else None
    outputs = generate_multi_ci_plots(
        args.results_dir, out_dir=args.out_dir, datasets=ds, methods=ms
    )
    print(f"Generated {len(outputs)} E5 plot files.")


if __name__ == "__main__":
    main()
