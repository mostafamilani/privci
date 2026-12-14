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
from privci_j.plots.style import (
    apply_pub_rc,
    enforcement_style,
    maybe_suptitle,
    method_family,
    pretty_dataset_label,
    save_fig as _save_fig,
)

apply_pub_rc()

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


def _eps_token(eps_val: float) -> str:
    val = float(eps_val)
    if abs(val - round(val)) < 1e-12:
        return str(int(round(val)))
    return f"{val:g}".replace(".", "p")


def _select_plot_methods(avail: Sequence[str], explicit_methods: Sequence[str] | None) -> list[str]:
    ordered = _ordered_methods(avail)
    if explicit_methods is not None or len(ordered) <= 8:
        return ordered
    # Focus E5 narrative on structural vs sequential repair (+ unconstrained & prior-work refs)
    return [m for m in ordered if not m.endswith("+decouple")]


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
    eps_filter: float | None = None,
    stem_suffix: str = "",
) -> list[Path]:
    """Plot 2-way TVD and downstream AUC vs number of constraints |C| per dataset."""
    work = _filter_df(df, datasets, methods)
    if eps_filter is not None and "eps" in work.columns:
        work = work[np.isclose(work["eps"].astype(float), float(eps_filter), atol=1e-9)]
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        ds_pretty = pretty_dataset_label(ds)
        eps_disp = float(ds_df["eps"].iloc[0]) if "eps" in ds_df.columns and not ds_df.empty else None
        eps_lbl = f", $\\varepsilon={eps_disp:g}$" if eps_disp is not None else ""

        panels: list[tuple[str, str, str]] = [("tvd_k", "2", "2-way TVD to Train (lower better)")]
        for clf in ("lr", "xgb"):
            has_clf = not ds_df[
                (ds_df["metric"].astype(str) == "auc")
                & (ds_df["metric_key"].astype(str) == clf)
            ].empty
            if has_clf:
                clf_lbl = "LogReg" if clf == "lr" else "XGBoost"
                panels.append(("auc", clf, f"AUC ({clf_lbl}, higher better)"))

        ordered = _select_plot_methods(ds_df["method"].unique(), methods)
        avail_fams = [
            fam
            for fam in ("mst", "aim", "privbayes")
            if any(method_family(m) == fam for m in ordered)
        ]
        # Facet by family when >= 2 families are present to avoid 14-line spaghetti
        if len(avail_fams) >= 2:
            fam_titles = {"mst": "MST Family", "aim": "AIM Family", "privbayes": "PrivBayes Family"}
            n_rows = len(avail_fams)
            n_cols = len(panels)
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(4.6 * n_cols, max(3.6, 2.9 * n_rows)),
                squeeze=False,
                sharex=True,
            )
            handle_map_f: dict[str, Any] = {}
            for r_idx, fam in enumerate(avail_fams):
                fam_ms = [m for m in ordered if method_family(m) == fam]
                if fam == "mst":
                    fam_ms.extend(m for m in ordered if m in ("prefair_g", "privcir"))
                for c_idx, (metric, mkey, ylabel) in enumerate(panels):
                    ax = axes[r_idx, c_idx]
                    sub = ds_df[
                        (ds_df["metric"].astype(str) == metric)
                        & (ds_df["metric_key"].astype(str) == mkey)
                    ]
                    if sub.empty:
                        ax.set_visible(False)
                        continue
                    for m in fam_ms:
                        msub = sub[sub["method"].astype(str) == m]
                        if msub.empty:
                            continue
                        xs = sorted(msub["n_c"].unique())
                        ys, ci_vals = [], []
                        for x in xs:
                            mu, hw = _mean_ci95(msub[msub["n_c"] == x]["value"].to_numpy(dtype=float))
                            ys.append(mu)
                            ci_vals.append(hw)
                        color, ls, marker = enforcement_style(m)
                        lw = 1.15 if m in ("mst", "aim", "privbayes") else 1.8
                        y_arr = np.asarray(ys, dtype=float)
                        c_arr = np.asarray(ci_vals, dtype=float)
                        if m.startswith("privci_"):
                            lbl = "Structural (PrivCI)"
                        elif m.endswith("+repair_c3"):
                            lbl = "+Repair (3-cycle)"
                        elif m.endswith("+repair"):
                            lbl = "+Repair (1-cycle)"
                        elif m.endswith("+decouple"):
                            lbl = "+Decouple"
                        elif m in ("mst", "aim", "privbayes"):
                            lbl = "Unconstrained"
                        elif m == "privcir":
                            lbl = "PrivCIR (soft, |C|=1 only)"
                        else:
                            lbl = _EXTRA_LABELS.get(m, m)
                        line, = ax.plot(
                            xs,
                            y_arr,
                            color=color,
                            linestyle=ls,
                            marker=marker,
                            markersize=4.8,
                            linewidth=lw,
                            label=lbl,
                        )
                        handle_map_f.setdefault(lbl, line)
                        if np.any(c_arr > 0):
                            ax.fill_between(
                                xs,
                                np.maximum(0.0, y_arr - c_arr),
                                y_arr + c_arr,
                                color=color,
                                alpha=0.08,
                            )
                    if r_idx == n_rows - 1:
                        ax.set_xlabel("Number of CI Constraints |C|")
                    ax.set_ylabel(f"{fam_titles[fam]}\n{ylabel}" if c_idx == 0 else ylabel)
                    ax.set_xticks(sorted(sub["n_c"].unique()))
                    ax.grid(True, linestyle=":", alpha=0.45)

            extra: list[Any] = []
            if handle_map_f:
                lbls = list(handle_map_f.keys())
                leg = fig.legend(
                    [handle_map_f[l] for l in lbls],
                    lbls,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 0.02),
                    ncol=min(4, len(lbls)),
                    frameon=True,
                    fontsize=7.8,
                )
                extra.append(leg)
            title = maybe_suptitle(fig, f"Multi-CI Utility vs. |C|: {ds_pretty}{eps_lbl}", y=0.99)
            if title is not None:
                extra.append(title)
            fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.94 if title is not None else 0.99), w_pad=2.2)
            outputs.extend(_save_fig(fig, out_dir, f"e5_utility_{ds}{stem_suffix}", extra_artists=extra))
            continue

        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(4.9 * len(panels), 4.1),
            squeeze=False,
        )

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
                lbl = _EXTRA_LABELS.get(m, m)
                if m == "privcir":
                    lbl = "PrivCIR (soft, |C|=1 only)"
                ax.plot(
                    xs,
                    y_arr,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=5,
                    linewidth=1.8,
                    label=lbl,
                )
                if np.any(c_arr > 0):
                    ax.fill_between(
                        xs,
                        np.maximum(0.0, y_arr - c_arr),
                        y_arr + c_arr,
                        color=color,
                        alpha=0.07,
                    )
            ax.set_xlabel("Number of CI Constraints |C|")
            ax.set_ylabel(ylabel)
            ax.set_xticks(sorted(sub["n_c"].unique()))
            ax.grid(True, linestyle=":", alpha=0.45)

        handles, labels = axes[0][0].get_legend_handles_labels()
        extra = []
        if handles:
            leg = fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.02),
                ncol=min(4, len(labels)),
                frameon=True,
                fontsize=7.8,
            )
            extra.append(leg)
        title = maybe_suptitle(fig, f"Multi-CI Utility vs. |C|: {ds_pretty}{eps_lbl}", y=0.98)
        if title is not None:
            extra.append(title)
        fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.93 if title is not None else 0.99), w_pad=2.2)
        outputs.extend(_save_fig(fig, out_dir, f"e5_utility_{ds}{stem_suffix}", extra_artists=extra))

    return outputs


def _compute_excess_cmi_df(ds_df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Return per-(run_id, method, n_c) max excess table CMI above cmi_floor, or fallback."""
    ex = ds_df[ds_df["metric"].astype(str) == "max_excess_table_cmi"].copy()
    if not ex.empty:
        return ex[["run_id", "method", "n_c", "value"]], True

    t_cmi = ds_df[ds_df["metric"].astype(str) == "table_cmi"][
        ["run_id", "method", "n_c", "metric_key", "value"]
    ].rename(columns={"value": "table_cmi"})
    c_fl = ds_df[ds_df["metric"].astype(str) == "cmi_floor"][
        ["run_id", "metric_key", "value"]
    ].rename(columns={"value": "cmi_floor"})
    if not t_cmi.empty and not c_fl.empty:
        merged = t_cmi.merge(c_fl, on=["run_id", "metric_key"], how="inner")
        if not merged.empty:
            merged["value"] = np.maximum(0.0, merged["table_cmi"] - merged["cmi_floor"])
            agg = merged.groupby(["run_id", "method", "n_c"], as_index=False)["value"].max()
            return agg, True

    fb = ds_df[ds_df["metric"].astype(str) == "max_table_cmi"].copy()
    return fb[["run_id", "method", "n_c", "value"]], False


def plot_e5_residual_cmi_vs_constraints(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    eps_filter: float | None = None,
    stem_suffix: str = "",
) -> list[Path]:
    """Plot excess residual CMI vs |C| and intra-cycle sequential-repair conflict trajectories."""
    work = _filter_df(df, datasets, methods)
    if eps_filter is not None and "eps" in work.columns:
        work = work[np.isclose(work["eps"].astype(float), float(eps_filter), atol=1e-9)]
    if work.empty:
        return []

    outputs: list[Path] = []
    for ds in sorted(work["dataset"].astype(str).unique()):
        ds_df = work[work["dataset"].astype(str) == ds]
        ds_pretty = pretty_dataset_label(ds)
        eps_disp = float(ds_df["eps"].iloc[0]) if "eps" in ds_df.columns and not ds_df.empty else None
        eps_lbl = f", $\\varepsilon={eps_disp:g}$" if eps_disp is not None else ""

        step_df = ds_df[ds_df["metric"].astype(str) == "repair_step_cmi"].copy()
        cyc_df = ds_df[ds_df["metric"].astype(str) == "repair_cycle_cmi"].copy()
        has_conflict = (not step_df.empty) or (not cyc_df.empty)

        fig, axes = plt.subplots(
            1,
            2 if has_conflict else 1,
            figsize=(11.8 if has_conflict else 6.0, 4.5),
            squeeze=False,
        )

        # Panel 1: max excess CMI above sampling floor (or max_table_cmi fallback) vs |C|
        from matplotlib.lines import Line2D

        ax0 = axes[0][0]
        sub, is_excess = _compute_excess_cmi_df(ds_df)
        ordered = _select_plot_methods(sub["method"].unique(), methods)
        y_floor_log = 1e-5
        any_clipped = False
        for m in ordered:
            msub = sub[sub["method"].astype(str) == m]
            if msub.empty:
                continue
            xs = sorted(msub["n_c"].unique())
            raw_ys = [float(msub[msub["n_c"] == x]["value"].mean()) for x in xs]
            ys = [max(y_floor_log, v) for v in raw_ys]
            clipped_flags = [v <= y_floor_log for v in raw_ys]
            color, ls, marker = _e5_style(m)
            lbl = _EXTRA_LABELS.get(m, m)
            if m == "privcir":
                lbl = "PrivCIR (soft, |C|=1 only)"
            ax0.plot(
                xs,
                ys,
                color=color,
                linestyle=ls,
                linewidth=1.8,
                label=lbl,
                zorder=2,
            )
            for xv, yv, is_clip in zip(xs, ys, clipped_flags):
                if is_clip:
                    any_clipped = True
                if marker in ("x", "+", "|", "_"):
                    ax0.scatter([xv], [yv], color=color, marker=marker, s=30, zorder=3)
                else:
                    ax0.scatter(
                        [xv],
                        [yv],
                        facecolor=("white" if is_clip else color),
                        edgecolor=color,
                        marker=marker,
                        s=32,
                        linewidth=1.4 if is_clip else 0.8,
                        zorder=3,
                    )
        if any_clipped:
            ax0.plot(
                [],
                [],
                linestyle="None",
                marker="o",
                markerfacecolor="white",
                markeredgecolor="#333333",
                markersize=5.5,
                label="Open marker: ≤ floor (0 excess)",
            )

        ax0.set_yscale("log")
        ax0.relim()
        ax0.autoscale_view()
        y_lo, y_hi = ax0.get_ylim()
        new_lo = min(y_lo, y_floor_log * 0.6)
        ax0.set_ylim(new_lo, max(y_hi, 1e-2))
        if is_excess:
            ax0.axhspan(new_lo, y_floor_log * 2.5, facecolor="#edf7ed", alpha=0.55, zorder=0)
            ax0.text(
                0.03,
                0.04,
                "Sampling-floor band\n(Structural Model CMI = 0)",
                transform=ax0.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.3,
                color="#1e6b34",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#c8e6c9", "pad": 1.5},
            )
            ax0.set_ylabel("Excess Table CMI Above Floor (nats, log)")
            ax0.set_title("Worst-Case Residual Violation Above Floor vs. |C|")
        else:
            ax0.axhline(1e-8, color="#333333", linestyle=":", linewidth=1.1, label="Structural Model CMI ≤ 1e-8")
            ax0.set_ylabel("Worst-Case Table CMI (nats, log)")
            ax0.set_title("Worst-Case Residual Violation vs. |C|")

        ax0.set_xlabel("Number of CI Constraints |C|")
        if not sub.empty:
            ax0.set_xticks(sorted(sub["n_c"].unique()))
        ax0.grid(True, which="both", linestyle=":", alpha=0.4)

        extra: list[Any] = []
        if not step_df.empty:
            ax1 = axes[0][1]
            max_nc = int(step_df["n_c"].max())
            s_sub = step_df[step_df["n_c"] == max_nc].copy()
            c3_methods = [m for m in _ordered_methods(s_sub["method"].unique()) if m.endswith("+repair_c3")]
            chosen_m = c3_methods[0] if c3_methods else _ordered_methods(s_sub["method"].unique())[0]
            m_df = s_sub[s_sub["method"].astype(str) == chosen_m].copy()
            ext = m_df["metric_key"].astype(str).str.extract(r"^s(\d+)_c(\d+)_([^_].*?)__(.+)$")
            m_df["step"] = ext[0].astype(int)
            m_df["cycle"] = ext[1].astype(int)
            m_df["c_name"] = ext[3].astype(str)

            for c_name in sorted(m_df["c_name"].unique()):
                c_rows = m_df[m_df["c_name"] == c_name]
                xs = sorted(c_rows["step"].unique())
                ys = [max(1e-6, float(c_rows[c_rows["step"] == x]["value"].mean())) for x in xs]
                ax1.plot(xs, ys, marker="o", markersize=4.0, linewidth=1.7, label=c_name)

            # Mark cycle boundaries
            cyc_bounds = m_df.groupby("cycle")["step"].max().sort_index()
            for cyc_num, s_end in cyc_bounds.items():
                if cyc_num < cyc_bounds.index.max():
                    ax1.axvline(float(s_end) + 0.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
            # Overlay sampling floor and structural=0 context on conflict panel
            fl_rows = ds_df[ds_df["metric"].astype(str) == "cmi_floor"]
            if not fl_rows.empty:
                fl_val = float(fl_rows["value"].mean())
                if fl_val > 0.0:
                    ax1.axhline(
                        fl_val,
                        color="#2c3e50",
                        linestyle=":",
                        linewidth=1.2,
                        label=f"Sampling floor ({fl_val:.1e})",
                    )
            ax1.text(
                0.03,
                0.04,
                "Structural Model CMI = 0",
                transform=ax1.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.2,
                color="#1e6b34",
                bbox={"facecolor": "#edf7ed", "alpha": 0.85, "edgecolor": "#c8e6c9", "pad": 1.5},
            )
            ax1.set_yscale("log")
            ax1.set_xlabel("Sequential Repair Step (within cycles)")
            ax1.set_ylabel("Empirical CMI After Each Step (nats)")
            ax1.set_title(f"Intra-Cycle Repair Conflict: {_EXTRA_LABELS.get(chosen_m, chosen_m)} (|C|={max_nc})")
            ax1.grid(True, which="both", linestyle=":", alpha=0.4)
            ax1.legend(loc="best", fontsize=7.5, frameon=True, ncol=min(2, m_df["c_name"].nunique() + 1))
        elif not cyc_df.empty:
            ax1 = axes[0][1]
            max_nc = int(cyc_df["n_c"].max())
            cyc_sub = cyc_df[cyc_df["n_c"] == max_nc].copy()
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
            ax1.set_title(f"Repair Conflict: {_EXTRA_LABELS.get(chosen_m, chosen_m)} (|C|={max_nc})")
            ax1.set_xticks(sorted(m_df["cycle"].unique()))
            ax1.grid(True, which="both", linestyle=":", alpha=0.4)
            ax1.legend(loc="best", fontsize=8, frameon=True)

        handles, labels = ax0.get_legend_handles_labels()
        if handles:
            leg = fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.02),
                ncol=min(4, len(labels)),
                frameon=True,
                fontsize=7.8,
            )
            extra.append(leg)
        title = maybe_suptitle(fig, f"Multi-CI Residual CMI & Repair Conflict: {ds_pretty}{eps_lbl}", y=0.98)
        if title is not None:
            extra.append(title)
        fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.93 if title is not None else 0.99), w_pad=2.8)
        outputs.extend(_save_fig(fig, out_dir, f"e5_cmi_{ds}{stem_suffix}", extra_artists=extra))

    return outputs


def plot_e5_admission_time(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    datasets: Sequence[str] | None = None,
    methods: Sequence[str] | None = None,
    eps_filter: float | None = None,
) -> list[Path]:
    """Plot admission-test runtime (% of total runtime, or seconds fallback) vs |C|."""
    work = _filter_df(df, datasets, methods)
    if eps_filter is not None and "eps" in work.columns:
        work = work[np.isclose(work["eps"].astype(float), float(eps_filter), atol=1e-9)]
    rt = work[work["metric"].astype(str) == "runtime_s"]
    adm = rt[rt["metric_key"].astype(str) == "admission"].copy()
    tot_rt = rt[rt["metric_key"].astype(str) == "total"][["run_id", "value"]].rename(columns={"value": "total_s"})
    if adm.empty:
        return []
    use_pct = not tot_rt.empty
    if use_pct:
        merged = adm.merge(tot_rt, on="run_id", how="inner")
        if not merged.empty:
            merged["value"] = 100.0 * merged["value"].to_numpy(dtype=float) / np.maximum(merged["total_s"].to_numpy(dtype=float), 1e-12)
            adm = merged
        else:
            use_pct = False

    outputs: list[Path] = []
    ds_list = sorted(adm["dataset"].astype(str).unique())
    if not ds_list:
        return []
    # Facet per dataset to avoid cross-dataset dropout bias when datasets have different max |C|
    n_cols = min(3, len(ds_list))
    n_rows = int(np.ceil(len(ds_list) / float(n_cols)))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(max(5.8, 4.4 * n_cols), 3.9 * n_rows),
        squeeze=False,
        sharey=True,
    )
    flat_axes = axes.ravel()
    structural = [
        m
        for m in _ordered_methods(adm["method"].unique())
        if m.startswith("privci_") or m == "prefair_g"
    ]
    handle_map: dict[str, Any] = {}
    for idx, (ax, ds) in enumerate(zip(flat_axes, ds_list)):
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
                    alpha=0.07,
                )

        ax.set_xlabel("Number of CI Constraints |C|")
        if idx % n_cols == 0:
            ax.set_ylabel("Admission Time (% of Total Runtime)" if use_pct else "Admission Time (s)")
        ax.set_title(pretty_dataset_label(ds))
        ax.set_xticks(sorted(ds_adm["n_c"].unique()))
        ax.grid(True, linestyle=":", alpha=0.45)

    for ax in flat_axes[len(ds_list):]:
        ax.axis("off")

    extra: list[Any] = []
    eps_disp = float(adm["eps"].iloc[0]) if "eps" in adm.columns and not adm.empty else None
    eps_lbl = f" ($\\varepsilon={eps_disp:g}$)" if eps_disp is not None else ""
    sup = maybe_suptitle(fig, f"Structural Admission Overhead vs. |C|{eps_lbl}", y=0.99)
    if sup is not None:
        extra.append(sup)
    if handle_map:
        lbls = list(handle_map.keys())
        leg = fig.legend(
            [handle_map[l] for l in lbls],
            lbls,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=min(4, len(lbls)),
            frameon=True,
            fontsize=8,
        )
        extra.append(leg)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.94 if sup is not None else 0.99), w_pad=2.2)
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

    eps_vals = (
        sorted(pd.to_numeric(df["eps"], errors="coerce").dropna().unique().tolist())
        if "eps" in df.columns
        else []
    )
    outputs: list[Path] = []
    if len(eps_vals) <= 1:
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

    anchor_eps = 1.0 if any(abs(e - 1.0) <= 1e-9 for e in eps_vals) else float(eps_vals[len(eps_vals) // 2])
    outputs.extend(
        plot_e5_utility_vs_constraints(
            df, out_dir=fig_dir, datasets=datasets, methods=methods, eps_filter=anchor_eps, stem_suffix=""
        )
    )
    outputs.extend(
        plot_e5_residual_cmi_vs_constraints(
            df, out_dir=fig_dir, datasets=datasets, methods=methods, eps_filter=anchor_eps, stem_suffix=""
        )
    )
    outputs.extend(
        plot_e5_admission_time(
            df, out_dir=fig_dir, datasets=datasets, methods=methods, eps_filter=anchor_eps
        )
    )
    for ev in eps_vals:
        suf = f"_e{_eps_token(ev)}"
        outputs.extend(
            plot_e5_utility_vs_constraints(
                df, out_dir=fig_dir, datasets=datasets, methods=methods, eps_filter=ev, stem_suffix=suf
            )
        )
        outputs.extend(
            plot_e5_residual_cmi_vs_constraints(
                df, out_dir=fig_dir, datasets=datasets, methods=methods, eps_filter=ev, stem_suffix=suf
            )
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
