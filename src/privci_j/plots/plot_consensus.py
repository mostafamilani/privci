"""Consensus structure graphs across seeds at representative epsilons (Section 15.2)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import networkx as nx

from privci_j.plots.plot_crossover import _METHOD_LABELS
from privci_j.plots.plot_structures import (
    _collect_all_nodes,
    _edges_from_payload,
    _load_structures,
    _role_sets,
    compute_dataset_layout,
    compute_separation_layout,
)
from privci_j.plots.style import apply_pub_rc, maybe_suptitle, pretty_dataset_label, save_fig as _save_fig

apply_pub_rc()

_LABELS: dict[str, str] = {
    **_METHOD_LABELS,
    "privci_aim_planned": "PrivCI-AIM (planned)",
}


def plot_consensus_graph(
    structures: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    methods: Sequence[str] = ("mst", "privci_mst", "prefair_g", "aim", "privci_aim"),
    eps_values: Sequence[float] = (0.5, 5.0),
    fold: int | None = None,
    out_dir: Path,
) -> list[Path]:
    """Plot edge selection frequency across seeds as edge opacity/width for one dataset."""
    ds_key = dataset.strip().lower()
    ds_all = [
        p
        for p in structures
        if str(p.get("dataset", "")).lower() == ds_key
        and str(p.get("constraint_set", "main")) == "main"
        and math.isclose(float(p.get("n_frac", 1.0) or 1.0), 1.0, abs_tol=1e-9)
    ]
    if not ds_all:
        return []

    if fold is None:
        folds = sorted(
            {
                int(p["fold"])
                for p in ds_all
                if p.get("fold") is not None and int(p["fold"]) > 0
            }
        )
        chosen_fold = (
            folds[0]
            if folds
            else (int(ds_all[0]["fold"]) if ds_all[0].get("fold") is not None else 0)
        )
    else:
        chosen_fold = int(fold)

    ds_fold = [
        p
        for p in ds_all
        if (int(p["fold"]) if p.get("fold") is not None else 0) == chosen_fold
    ]
    if not ds_fold:
        ds_fold = ds_all

    avail_eps = sorted(
        {
            float(p["eps"])
            for p in ds_fold
            if p.get("eps") is not None and math.isfinite(float(p["eps"]))
        }
    )
    target_eps = [
        ev
        for ev in eps_values
        if any(math.isclose(ae, float(ev), abs_tol=1e-9) for ae in avail_eps)
    ]
    if not target_eps:
        target_eps = avail_eps[:2]
    if not target_eps:
        return []

    target_methods = [
        m
        for m in methods
        if any(str(p.get("method", "")).lower() == m for p in ds_fold)
    ]
    if not target_methods:
        return []

    ref_payload = next(
        (p for p in ds_fold if str(p.get("method", "")).lower() == "chow_liu"),
        None,
    )
    if ref_payload is None:
        ref_payload = next(
            (p for p in ds_all if str(p.get("method", "")).lower() == "chow_liu"),
            ds_fold[0],
        )
    all_nodes = _collect_all_nodes(ds_fold)
    ref_constraints = next((p for p in ds_fold if p.get("constraints")), ref_payload)
    x_set, y_set, z_set = _role_sets(ref_constraints)
    ref_side_payload = next(
        (p for p in ds_fold if str(p.get("method", "")).lower() in ("chow_liu_ci", "privci_mst", "privci_aim")),
        ref_payload,
    )
    pos = compute_separation_layout(
        all_nodes,
        x_set,
        y_set,
        z_set,
        side_map=ref_side_payload.get("side") or {},
    )
    attrs = list(pos.keys())

    fig, axes = plt.subplots(
        len(target_eps),
        len(target_methods),
        figsize=(4.0 * len(target_methods), 3.8 * len(target_eps)),
        squeeze=False,
    )

    for r_idx, eps_val in enumerate(target_eps):
        for c_idx, method in enumerate(target_methods):
            ax = axes[r_idx, c_idx]
            raw_runs = [
                p
                for p in ds_fold
                if str(p.get("method", "")).lower() == method
                and p.get("eps") is not None
                and math.isclose(float(p["eps"]), float(eps_val), abs_tol=1e-9)
            ]
            if not raw_runs:
                ax.axis("off")
                continue

            # Never pool multiple experiments or multiple n_train values together
            exp_priority = {"e3": 0, "e2": 1, "e8": 2}
            avail_exps = {str(p.get("experiment", "")).lower() for p in raw_runs}
            chosen_exp = min(avail_exps, key=lambda e: (exp_priority.get(e, 9), e))
            runs = [p for p in raw_runs if str(p.get("experiment", "")).lower() == chosen_exp]
            n_trains = [int(p["n_train"]) for p in runs if p.get("n_train") is not None]
            if len(set(n_trains)) > 1:
                max_nt = max(n_trains)
                runs = [p for p in runs if p.get("n_train") is not None and int(p["n_train"]) == max_nt]
            by_seed: dict[int, Mapping[str, Any]] = {}
            for p in runs:
                by_seed.setdefault(int(p.get("seed", 0) or 0), p)
            runs = [by_seed[s] for s in sorted(by_seed)]

            edge_counts: dict[tuple[str, str], int] = {}
            for p in runs:
                for e in _edges_from_payload(p):
                    edge_counts[e] = edge_counts.get(e, 0) + 1

            n_runs = len(runs)
            g = nx.Graph()
            g.add_nodes_from(attrs)
            g.add_edges_from(edge_counts.keys())

            ax.axvspan(-0.70, 0.70, facecolor="#edf7ed", alpha=0.35, zorder=0)
            for edge, cnt in sorted(edge_counts.items()):
                freq = float(cnt) / float(n_runs)
                nx.draw_networkx_edges(
                    g,
                    pos,
                    ax=ax,
                    edgelist=[edge],
                    edge_color="#222222",
                    alpha=0.15 + 0.85 * freq,
                    width=0.7 + 2.6 * freq,
                    arrows=True,
                    arrowstyle="-",
                    connectionstyle="arc3,rad=0.08",
                    node_size=420,
                )

            # Omit numeric edge labels when >= 8 seeds or on dense graphs (e.g. AIM)
            if n_runs < 8 and len(edge_counts) <= len(attrs) + 2:
                edge_labels = {
                    e: f"{float(cnt)/float(n_runs):.2f}"
                    for e, cnt in edge_counts.items()
                    if float(cnt) / float(n_runs) >= 0.25
                }
                if edge_labels:
                    nx.draw_networkx_edge_labels(
                        g,
                        pos,
                        edge_labels=edge_labels,
                        ax=ax,
                        font_size=6.2,
                        bbox={"alpha": 0.65, "facecolor": "white", "edgecolor": "none", "pad": 0.3},
                    )

            node_colors = []
            for a in attrs:
                if a in x_set:
                    node_colors.append("#e45756")
                elif a in y_set:
                    node_colors.append("#4c78a8")
                elif a in z_set:
                    node_colors.append("#54a24b")
                else:
                    node_colors.append("#bab0ac")

            n_col = nx.draw_networkx_nodes(
                g,
                pos,
                ax=ax,
                nodelist=attrs,
                node_color=node_colors,
                edgecolors="#222222",
                linewidths=0.9,
                node_size=420,
            )
            if n_col is not None:
                n_col.set_zorder(4)
            lbl_dict = nx.draw_networkx_labels(
                g,
                pos,
                ax=ax,
                font_size=6.8,
                font_weight="bold",
                bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 0.5},
            )
            for txt in lbl_dict.values():
                txt.set_zorder(5)
            lbl = _LABELS.get(method, method)
            ax.set_title(f"{lbl}\n($\\varepsilon$={eps_val:g}, seeds={n_runs})", fontsize=8.8)
            ax.margins(x=0.22, y=0.18)
            ax.axis("off")

    legend_handles = [
        Patch(facecolor="#e45756", edgecolor="#222222", label="X (protected)"),
        Patch(facecolor="#4c78a8", edgecolor="#222222", label="Y (outcome)"),
        Patch(facecolor="#54a24b", edgecolor="#222222", label="Z (admissible)"),
        Patch(facecolor="#bab0ac", edgecolor="#222222", label="Free"),
        Line2D([0], [0], color="#222222", alpha=0.36, linewidth=1.35, label="25% seeds"),
        Line2D([0], [0], color="#222222", alpha=0.58, linewidth=2.00, label="50% seeds"),
        Line2D([0], [0], color="#222222", alpha=1.00, linewidth=3.30, label="100% seeds"),
    ]
    sup = maybe_suptitle(
        fig,
        f"Consensus Structure Graphs: {pretty_dataset_label(dataset)} (fold={chosen_fold})",
        fontsize=11.5,
        y=0.99,
    )
    extra_c: list[Any] = [sup] if sup is not None else []
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(7, len(legend_handles)),
        fontsize=8.0,
        frameon=True,
    )
    extra_c.append(leg)
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.94 if sup is not None else 0.99))
    return list(_save_fig(fig, out_dir, f"consensus_{ds_key}", extra_artists=extra_c))


def plot_consensus_difference(
    structures: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    eps_values: Sequence[float] = (0.5, 5.0),
    fold: int | None = None,
    out_dir: Path,
) -> list[Path]:
    """Plot consensus difference (PrivCI minus unconstrained) for MST and AIM."""
    ds_key = dataset.strip().lower()
    ds_all = [
        p
        for p in structures
        if str(p.get("dataset", "")).lower() == ds_key
        and str(p.get("constraint_set", "main")) == "main"
        and math.isclose(float(p.get("n_frac", 1.0) or 1.0), 1.0, abs_tol=1e-9)
    ]
    if not ds_all:
        return []

    if fold is None:
        folds = sorted({int(p["fold"]) for p in ds_all if p.get("fold") is not None and int(p["fold"]) > 0})
        chosen_fold = folds[0] if folds else (int(ds_all[0]["fold"]) if ds_all[0].get("fold") is not None else 0)
    else:
        chosen_fold = int(fold)
    ds_fold = [p for p in ds_all if (int(p["fold"]) if p.get("fold") is not None else 0) == chosen_fold] or ds_all

    avail_eps = sorted({float(p["eps"]) for p in ds_fold if p.get("eps") is not None and math.isfinite(float(p["eps"]))})
    target_eps = [ev for ev in eps_values if any(math.isclose(ae, float(ev), abs_tol=1e-9) for ae in avail_eps)] or avail_eps[:2]
    if not target_eps:
        return []

    pairs = [
        (m_c, m_u, lbl)
        for m_c, m_u, lbl in (("privci_mst", "mst", "PrivCI-MST − MST"), ("privci_aim", "aim", "PrivCI-AIM − AIM"))
        if any(str(p.get("method", "")).lower() == m_c for p in ds_fold)
        and any(str(p.get("method", "")).lower() == m_u for p in ds_fold)
    ]
    if not pairs:
        return []

    ref_constraints = next((p for p in ds_fold if p.get("constraints")), ds_fold[0])
    x_set, y_set, z_set = _role_sets(ref_constraints)
    ref_side = next(
        (p for p in ds_fold if str(p.get("method", "")).lower() in ("chow_liu_ci", "privci_mst", "privci_aim")),
        ds_fold[0],
    )
    all_nodes = _collect_all_nodes(ds_fold)
    pos = compute_separation_layout(all_nodes, x_set, y_set, z_set, side_map=ref_side.get("side") or {})
    attrs = list(pos.keys())

    fig, axes = plt.subplots(
        len(target_eps), len(pairs), figsize=(4.6 * len(pairs), 3.8 * len(target_eps)), squeeze=False
    )

    def _edge_freqs(method: str, eps_v: float) -> tuple[dict[tuple[str, str], float], int]:
        raw = [
            p
            for p in ds_fold
            if str(p.get("method", "")).lower() == method
            and p.get("eps") is not None
            and math.isclose(float(p["eps"]), float(eps_v), abs_tol=1e-9)
        ]
        if not raw:
            return {}, 0
        exp_priority = {"e3": 0, "e2": 1, "e8": 2}
        chosen_exp = min({str(p.get("experiment", "")).lower() for p in raw}, key=lambda e: (exp_priority.get(e, 9), e))
        runs = [p for p in raw if str(p.get("experiment", "")).lower() == chosen_exp]
        by_seed: dict[int, Mapping[str, Any]] = {}
        for p in runs:
            by_seed.setdefault(int(p.get("seed", 0) or 0), p)
        sel = [by_seed[s] for s in sorted(by_seed)]
        counts: dict[tuple[str, str], int] = {}
        for p in sel:
            for e in _edges_from_payload(p):
                counts[e] = counts.get(e, 0) + 1
        n_r = max(1, len(sel))
        return {e: float(c) / float(n_r) for e, c in counts.items()}, len(sel)

    for r_idx, eps_v in enumerate(target_eps):
        for c_idx, (m_c, m_u, p_lbl) in enumerate(pairs):
            ax = axes[r_idx, c_idx]
            f_c, n_c = _edge_freqs(m_c, eps_v)
            f_u, n_u = _edge_freqs(m_u, eps_v)
            if n_c == 0 or n_u == 0:
                ax.axis("off")
                continue
            g = nx.Graph()
            g.add_nodes_from(attrs)
            ax.axvspan(-0.70, 0.70, facecolor="#edf7ed", alpha=0.35, zorder=0)
            for edge in sorted(set(f_c) | set(f_u)):
                dfreq = f_c.get(edge, 0.0) - f_u.get(edge, 0.0)
                if abs(dfreq) < 0.10:
                    continue
                g.add_edge(*edge)
                is_add = dfreq > 0.0
                nx.draw_networkx_edges(
                    g,
                    pos,
                    ax=ax,
                    edgelist=[edge],
                    edge_color="#1f77b4" if is_add else "#d62728",
                    style="-" if is_add else "--",
                    alpha=min(1.0, 0.25 + 0.75 * abs(dfreq)),
                    width=0.9 + 2.8 * abs(dfreq),
                    arrows=True,
                    arrowstyle="-",
                    connectionstyle="arc3,rad=0.10",
                    node_size=420,
                )
            node_colors = [
                "#e45756" if a in x_set else "#4c78a8" if a in y_set else "#54a24b" if a in z_set else "#bab0ac"
                for a in attrs
            ]
            n_col = nx.draw_networkx_nodes(g, pos, ax=ax, nodelist=attrs, node_color=node_colors, edgecolors="#222222", linewidths=0.9, node_size=420)
            if n_col is not None:
                n_col.set_zorder(4)
            lbl_dict = nx.draw_networkx_labels(g, pos, ax=ax, font_size=6.8, font_weight="bold", bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 0.5})
            for txt in lbl_dict.values():
                txt.set_zorder(5)
            ax.set_title(f"{p_lbl} ($\\varepsilon$={eps_v:g}, n={min(n_c, n_u)})", fontsize=9.0)
            ax.margins(x=0.22, y=0.18)
            ax.axis("off")

    legend_handles = [
        Patch(facecolor="#e45756", edgecolor="#222222", label="X (protected)"),
        Patch(facecolor="#4c78a8", edgecolor="#222222", label="Y (outcome)"),
        Patch(facecolor="#54a24b", edgecolor="#222222", label="Z (admissible)"),
        Patch(facecolor="#bab0ac", edgecolor="#222222", label="Free"),
        Line2D([0], [0], color="#1f77b4", linestyle="-", linewidth=2.4, label="Added / more frequent in PrivCI"),
        Line2D([0], [0], color="#d62728", linestyle="--", linewidth=2.4, label="Removed / suppressed by PrivCI"),
    ]
    sup = maybe_suptitle(fig, f"Difference Consensus (PrivCI − Unconstrained): {pretty_dataset_label(dataset)} (fold={chosen_fold})", fontsize=11.0, y=0.99)
    extra_d: list[Any] = [sup] if sup is not None else []
    leg = fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=min(3, len(legend_handles)), fontsize=8.0, frameon=True)
    extra_d.append(leg)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.94 if sup is not None else 0.99))
    return list(_save_fig(fig, out_dir, f"consensus_diff_{ds_key}", extra_artists=extra_d))


def generate_consensus_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    eps_values: Sequence[float] = (0.5, 5.0),
    fold: int | None = None,
    benchmark: str | None = "B1",
) -> list[Path]:
    """Read structures/*.json and generate edge-frequency consensus figures per dataset."""
    res_dir = Path(results_dir)
    structures = _load_structures(res_dir / "structures")
    if not structures:
        return []

    filtered = [
        p
        for p in structures
        if (
            not p.get("experiment")
            or str(p.get("experiment", "")).lower() in ("e1", "e3", "e8")
        )
        and str(p.get("constraint_set", "main")) == "main"
        and math.isclose(float(p.get("n_frac", 1.0) or 1.0), 1.0, abs_tol=1e-9)
    ]
    if benchmark is not None and any(
        str(p.get("benchmark", "")).upper() == str(benchmark).strip().upper()
        for p in filtered
    ):
        bm_target = str(benchmark).strip().upper()
        filtered = [
            p
            for p in filtered
            if not p.get("benchmark") or str(p.get("benchmark", "")).upper() == bm_target
        ]
    else:
        filtered = [
            p
            for p in filtered
            if str(p.get("benchmark", "")).upper() not in ("B2", "B3", "B5")
        ]

    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "consensus")
    avail_ds = sorted(
        {
            str(p["dataset"]).lower()
            for p in filtered
            if p.get("dataset")
            and str(p.get("method", "")).lower() in ("mst", "privci_mst", "aim", "privci_aim")
        }
    )
    if datasets is not None:
        wanted = {str(d).strip().lower() for d in datasets}
        avail_ds = [d for d in avail_ds if d in wanted]

    outputs: list[Path] = []
    for ds in avail_ds:
        outputs.extend(
            plot_consensus_graph(
                filtered,
                dataset=ds,
                eps_values=eps_values,
                fold=fold,
                out_dir=fig_dir,
            )
        )
        outputs.extend(
            plot_consensus_difference(
                filtered,
                dataset=ds,
                eps_values=eps_values,
                fold=fold,
                out_dir=fig_dir,
            )
        )
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate consensus edge-frequency figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--fold", type=int, default=None)
    args = parser.parse_args(argv)

    datasets = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets
        else None
    )
    paths = generate_consensus_plots(
        args.results_dir,
        out_dir=args.out_dir,
        datasets=datasets,
        fold=args.fold,
    )
    print(f"Generated {len(paths)} consensus plot files.")


if __name__ == "__main__":
    main()
