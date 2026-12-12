"""E7 figures: tvd_to_clean, clean-test AUC, and CMI vs epsilon across B3 corruptions."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privci_j.benchmarks.data_quality import B3_CORRUPTIONS, classify_severity
from privci_j.plots.plot_crossover import _METHOD_LABELS, _mean_ci95, _method_style

_DATASET_RE = re.compile(
    r"^(?P<source>[a-z0-9_-]+)_(?P<corr>label_leakage|default_imputation|selection_bias)_q(?P<qtok>[0-9p]+)$"
)

_CORR_LABELS: dict[str, str] = {
    "label_leakage": "Label Leakage",
    "default_imputation": "Default Imputation",
    "selection_bias": "Selection Bias",
}

_SEV_ORDER: tuple[str, ...] = ("low", "med", "high")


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
        "mst",
        "privci_aim",
        "aim+repair",
        "aim",
        "privci_privbayes",
        "privbayes+repair",
        "privbayes",
        "prefair_g",
        "privcir",
    ]
    rank = {m: i for i, m in enumerate(pref)}
    return sorted({str(m) for m in methods}, key=lambda m: (rank.get(m, 999), m))


def _load_e7_structures(structures_dir: Path) -> dict[str, dict[str, Any]]:
    meta_by_dataset: dict[str, dict[str, Any]] = {}
    if not structures_dir.is_dir():
        return meta_by_dataset
    for p in sorted(structures_dir.glob("e7_*.json")):
        with p.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ds = payload.get("dataset")
        if ds and ds not in meta_by_dataset and payload.get("source_dataset"):
            meta_by_dataset[str(ds)] = {
                "source_dataset": str(payload["source_dataset"]),
                "corruption": str(payload["corruption"]),
                "strength": float(payload["strength"]),
                "severity": str(payload.get("severity") or classify_severity(payload["corruption"], float(payload["strength"]))),
            }
    return meta_by_dataset


def _parse_b3_dataset_meta(
    dataset_name: str,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, str, float, str]:
    ds = str(dataset_name).strip().lower()
    if meta_by_dataset and ds in meta_by_dataset:
        m = meta_by_dataset[ds]
        return (
            str(m["source_dataset"]),
            str(m["corruption"]),
            float(m["strength"]),
            str(m["severity"]),
        )
    match = _DATASET_RE.match(ds)
    if match:
        src = match.group("source")
        corr = match.group("corr")
        q_val = float(match.group("qtok").replace("p", "."))
        sev = classify_severity(corr, q_val)
        return src, corr, q_val, sev
    return ds, "unknown", 0.0, "med"


def _attach_meta(
    df: pd.DataFrame,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    parsed = [
        _parse_b3_dataset_meta(ds, meta_by_dataset)
        for ds in out["dataset"].astype(str)
    ]
    out["source_dataset"] = [p[0] for p in parsed]
    out["corruption"] = [p[1] for p in parsed]
    out["strength"] = [p[2] for p in parsed]
    out["severity"] = [p[3] for p in parsed]

    if datasets is not None:
        wanted = {str(d).strip().lower() for d in datasets}
        out = out[out["source_dataset"].isin(wanted)]
    return out


def _plot_faceted_vs_eps(
    work: pd.DataFrame,
    *,
    source_dataset: str,
    metric: str,
    metric_key: str,
    ylabel: str,
    title: str,
    stem: str,
    out_dir: Path,
    use_log_y: bool = False,
    show_clean_ref: bool = False,
    show_corrupt_ref: bool = True,
    cmi_floor_ref: bool = False,
) -> list[Path]:
    sub = work[
        (work["source_dataset"] == source_dataset)
        & (work["metric"].astype(str) == metric)
        & (work["metric_key"].astype(str) == metric_key)
    ]
    if sub.empty:
        return []

    corrs = [c for c in B3_CORRUPTIONS if (sub["corruption"] == c).any()]
    sevs = [s for s in _SEV_ORDER if (sub["severity"] == s).any()]
    if not corrs or not sevs:
        return []

    fig, axes = plt.subplots(
        len(corrs),
        len(sevs),
        figsize=(4.4 * len(sevs) + 0.8, 3.2 * len(corrs) + 0.9),
        squeeze=False,
        sharex=True,
    )

    priv_methods = _ordered_methods(
        [
            m
            for m in sub["method"].astype(str).unique()
            if m not in ("clean_real", "corrupt_real")
        ]
    )
    legend_handles: dict[str, Any] = {}

    for r_idx, corr in enumerate(corrs):
        for c_idx, sev in enumerate(sevs):
            ax = axes[r_idx, c_idx]
            cell = sub[(sub["corruption"] == corr) & (sub["severity"] == sev)]
            if cell.empty:
                ax.axis("off")
                continue

            q_val = float(cell["strength"].iloc[0])

            for method in priv_methods:
                m_df = cell[cell["method"].astype(str) == method]
                if m_df.empty:
                    continue
                eps_vals = sorted(m_df["eps"].astype(float).unique())
                means, cis = [], []
                for ev in eps_vals:
                    vals = m_df[m_df["eps"].astype(float) == ev]["value"].to_numpy(dtype=np.float64)
                    if use_log_y:
                        vals = np.clip(vals, 1e-12, None)
                    mu, ci = _mean_ci95(vals)
                    means.append(mu)
                    cis.append(ci)
                color, ls, marker = _method_style(method)
                lbl = _METHOD_LABELS.get(method, method)
                means_arr = np.asarray(means, dtype=np.float64)
                cis_arr = np.asarray(cis, dtype=np.float64)
                if use_log_y:
                    low_err = np.minimum(np.maximum(means_arr - 1e-12, 0.0), cis_arr)
                else:
                    low_err = np.minimum(np.maximum(means_arr, 0.0), cis_arr)
                line = ax.errorbar(
                    eps_vals,
                    means_arr,
                    yerr=np.vstack([low_err, cis_arr]),
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=4.5,
                    linewidth=1.5,
                    capsize=2.5,
                    alpha=0.92,
                    label=lbl,
                )
                legend_handles.setdefault(lbl, line)

            if show_clean_ref:
                clean_rows = cell[cell["method"].astype(str) == "clean_real"]
                if not clean_rows.empty:
                    ref_val = float(clean_rows["value"].mean())
                    if use_log_y:
                        ref_val = max(1e-12, ref_val)
                    h = ax.axhline(
                        ref_val,
                        color="#2ca02c",
                        linestyle="-.",
                        linewidth=1.2,
                        label="Clean Real",
                    )
                    legend_handles.setdefault("Clean Real", h)

            if show_corrupt_ref:
                corr_rows = cell[cell["method"].astype(str) == "corrupt_real"]
                if not corr_rows.empty:
                    ref_val = float(corr_rows["value"].mean())
                    if use_log_y:
                        ref_val = max(1e-12, ref_val)
                    h = ax.axhline(
                        ref_val,
                        color="#333333",
                        linestyle="--",
                        linewidth=1.1,
                        label="Corrupt Real",
                    )
                    legend_handles.setdefault("Corrupt Real", h)

            if cmi_floor_ref:
                fl = work[
                    (work["source_dataset"] == source_dataset)
                    & (work["corruption"] == corr)
                    & (work["severity"] == sev)
                    & (work["metric"].astype(str) == "cmi_floor")
                ]
                if not fl.empty:
                    fl_val = max(1e-12, float(fl["value"].mean()))
                    h = ax.axhline(
                        fl_val,
                        color="#79706e",
                        linestyle=":",
                        linewidth=1.2,
                        label="CMI Floor",
                    )
                    legend_handles.setdefault("CMI Floor", h)

            ax.set_xscale("log")
            if use_log_y:
                ax.set_yscale("log")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.set_title(f"{_CORR_LABELS.get(corr, corr)} ({sev}, q={q_val:g})", fontsize=9.5)
            if r_idx == len(corrs) - 1:
                ax.set_xlabel(r"Privacy budget $\varepsilon$", fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9)

    sup = fig.suptitle(f"{title}: {source_dataset}", fontsize=11.5, y=0.99)
    extra: list[Any] = [sup]
    if legend_handles:
        leg = fig.legend(
            list(legend_handles.values()),
            list(legend_handles.keys()),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(4, len(legend_handles)),
            fontsize=8,
            frameon=True,
        )
        extra.append(leg)

    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.94))
    return list(_save_fig(fig, out_dir, stem, extra_artists=extra))


def plot_e7_tvd_to_clean(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot 2-way TVD to clean train vs epsilon across B3 corruptions and severities."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    outputs: list[Path] = []
    for src in sorted(work["source_dataset"].unique().tolist()):
        outputs.extend(
            _plot_faceted_vs_eps(
                work,
                source_dataset=src,
                metric="tvd_to_clean",
                metric_key="2",
                ylabel="2-way TVD to Clean (lower better)",
                title="E7 Data Quality — 2-way TVD to Clean",
                stem=f"e7_{src}_tvd_to_clean",
                out_dir=out_dir,
                use_log_y=False,
                show_clean_ref=False,
                show_corrupt_ref=True,
            )
        )
    return outputs


def plot_e7_downstream_auc(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
    classifier: str = "lr",
) -> list[Path]:
    """Plot clean-test downstream AUC vs epsilon across B3 corruptions and severities."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    clf_key = str(classifier).strip().lower()
    outputs: list[Path] = []
    for src in sorted(work["source_dataset"].unique().tolist()):
        outputs.extend(
            _plot_faceted_vs_eps(
                work,
                source_dataset=src,
                metric="auc",
                metric_key=clf_key,
                ylabel=f"Clean-Test AUC ({clf_key.upper()}, higher better)",
                title=f"E7 Data Quality — Clean-Test AUC ({clf_key.upper()})",
                stem=f"e7_{src}_auc_{clf_key}",
                out_dir=out_dir,
                use_log_y=False,
                show_clean_ref=True,
                show_corrupt_ref=True,
            )
        )
    return outputs


def plot_e7_cmi_vs_eps(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    meta_by_dataset: Mapping[str, Mapping[str, Any]] | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Plot empirical table_cmi vs epsilon across B3 corruptions and severities."""
    work = _attach_meta(df, meta_by_dataset=meta_by_dataset, datasets=datasets)
    outputs: list[Path] = []
    for src in sorted(work["source_dataset"].unique().tolist()):
        outputs.extend(
            _plot_faceted_vs_eps(
                work,
                source_dataset=src,
                metric="table_cmi",
                metric_key="dq_clean",
                ylabel="Table CMI (nats, lower better)",
                title="E7 Data Quality — Spurious Dependence Removal",
                stem=f"e7_{src}_table_cmi",
                out_dir=out_dir,
                use_log_y=True,
                show_clean_ref=True,
                show_corrupt_ref=True,
                cmi_floor_ref=True,
            )
        )
    return outputs


def generate_data_quality_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
) -> list[Path]:
    """Read results/journal/e7.csv and structures/e7_*.json, and save PDF + PNG figures."""
    res_dir = Path(results_dir)
    csv_path = res_dir / "e7.csv"
    if not csv_path.is_file():
        return []
    df = pd.read_csv(csv_path, encoding="utf-8")
    if df.empty:
        return []

    meta_by_dataset = _load_e7_structures(res_dir / "structures")
    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "data_quality")

    outputs: list[Path] = []
    outputs.extend(
        plot_e7_tvd_to_clean(
            df, out_dir=fig_dir, meta_by_dataset=meta_by_dataset, datasets=datasets
        )
    )
    for clf in ("lr", "xgb"):
        if not df[(df["metric"] == "auc") & (df["metric_key"] == clf)].empty:
            outputs.extend(
                plot_e7_downstream_auc(
                    df,
                    out_dir=fig_dir,
                    meta_by_dataset=meta_by_dataset,
                    datasets=datasets,
                    classifier=clf,
                )
            )
    outputs.extend(
        plot_e7_cmi_vs_eps(
            df, out_dir=fig_dir, meta_by_dataset=meta_by_dataset, datasets=datasets
        )
    )
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate E7 data-quality figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    args = parser.parse_args(argv)

    datasets = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets
        else None
    )
    paths = generate_data_quality_plots(
        args.results_dir, out_dir=args.out_dir, datasets=datasets
    )
    print(f"Generated {len(paths)} E7 data-quality plot files.")


if __name__ == "__main__":
    main()
