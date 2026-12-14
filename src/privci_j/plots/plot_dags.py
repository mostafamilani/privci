"""Side-by-side DAG visual comparisons for PrivBayes vs PrivCI-PrivBayes vs moral ablation."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import networkx as nx
import numpy as np

from privci_j.plots.plot_crossover import _METHOD_LABELS
from privci_j.plots.style import apply_pub_rc, maybe_suptitle, pretty_dataset_label, save_fig as _save_fig

apply_pub_rc()


def _load_structures(structures_dir: Path) -> list[dict[str, Any]]:
    if not structures_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(structures_dir.glob("*.json")):
        with p.open("r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def _topological_layout(
    attrs: Sequence[str],
    dag_order: Sequence[str] | None,
    dag_parents: Mapping[str, Sequence[str]],
) -> tuple[dict[str, tuple[float, float]], dict[str, int]]:
    """Compute a staggered barycenter-sorted layered hierarchical DAG layout and layer map."""
    order = list(dag_order) if dag_order else list(attrs)
    layers: dict[str, int] = {}
    for v in order:
        pa = dag_parents.get(v, ())
        layers[v] = 0 if not pa else (1 + max(layers.get(p, 0) for p in pa))

    by_layer: dict[int, list[str]] = {}
    for v in attrs:
        by_layer.setdefault(layers.get(v, 0), []).append(v)

    max_layer = max(by_layer.keys(), default=0)
    pos: dict[str, tuple[float, float]] = {}
    x_step = 2.0
    y_step = 1.7
    single_toggle = 0
    for layer_idx in sorted(by_layer.keys()):
        nodes = by_layer[layer_idx]
        if layer_idx > 0:
            def _bary(node: str) -> tuple[float, str]:
                pa = [p for p in dag_parents.get(node, ()) if p in pos]
                if not pa:
                    return (0.0, node)
                return (float(np.mean([pos[p][0] for p in pa])), node)
            nodes = sorted(nodes, key=_bary)
        n_nodes = len(nodes)
        y_val = float(max_layer - layer_idx) * y_step
        if n_nodes == 1:
            # Stagger consecutive single-node layers horizontally so vertical chains don't occlude skip arcs
            x_off = -0.65 if (single_toggle % 2 == 0) else 0.65
            single_toggle += 1
            pos[nodes[0]] = (x_off, y_val)
        else:
            for j, node in enumerate(nodes):
                x_val = (float(j) - float(n_nodes - 1) / 2.0) * x_step
                pos[node] = (x_val, y_val)
    return pos, layers


def _role_sets(payload: Mapping[str, Any]) -> tuple[set[str], set[str], set[str]]:
    x_set, y_set, z_set = set(), set(), set()
    for c in payload.get("constraints") or ():
        x_set.update(c.get("X") or ())
        y_set.update(c.get("Y") or ())
        z_set.update(c.get("Z") or ())
    return x_set, y_set, z_set


def _is_main_full_frac(payload: Mapping[str, Any]) -> bool:
    cset = str(payload.get("constraint_set", "main"))
    if cset != "main":
        return False
    nf = payload.get("n_frac", 1.0)
    return nf is None or math.isclose(float(nf), 1.0, rel_tol=0.0, abs_tol=1e-9)


def plot_dag_comparison(
    structures: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    seed: int = 0,
    eps: float | None = None,
    fold: int | None = None,
    experiment: str | None = None,
    out_dir: Path,
) -> tuple[Path, Path] | None:
    """Plot side-by-side DAG panels for available PrivBayes variants on one dataset/seed."""
    target_methods = ("privbayes", "privci_privbayes", "privci_privbayes_moral")
    matched = [
        p
        for p in structures
        if str(p.get("dataset", "")).lower() == dataset.strip().lower()
        and int(p.get("seed", -1)) == int(seed)
        and str(p.get("method", "")).lower() in target_methods
        and p.get("dag_parents") is not None
        and _is_main_full_frac(p)
        and (eps is None or math_close_eps(p.get("eps"), eps))
        and (fold is None or (p.get("fold") is not None and int(p["fold"]) == int(fold)))
        and (experiment is None or str(p.get("experiment", "")).lower() == experiment.lower())
    ]
    if not matched:
        return None

    # Prefer (fold, eps) cells where privci_privbayes_moral is also present (e.g. E4 fold 1)
    if eps is None:
        moral_eps = sorted(
            {
                float(p["eps"])
                for p in matched
                if str(p.get("method", "")).lower() == "privci_privbayes_moral"
                and p.get("eps") is not None
            }
        )
        eps_vals = moral_eps or sorted(
            {float(p["eps"]) for p in matched if p.get("eps") is not None}
        )
        if eps_vals:
            chosen_eps = eps_vals[-1]
            matched = [p for p in matched if p.get("eps") is not None and math_close_eps(p["eps"], chosen_eps)]
    if fold is None:
        moral_folds = sorted(
            {
                int(p["fold"])
                for p in matched
                if str(p.get("method", "")).lower() == "privci_privbayes_moral"
                and p.get("fold") is not None
            }
        )
        folds = moral_folds or sorted({int(p["fold"]) for p in matched if p.get("fold") is not None})
        if folds:
            matched = [p for p in matched if p.get("fold") is not None and int(p["fold"]) == folds[0]]

    n_trains = sorted({int(p["n_train"]) for p in matched if p.get("n_train") is not None})
    if len(n_trains) > 1:
        matched = [p for p in matched if p.get("n_train") is not None and int(p["n_train"]) == n_trains[-1]]

    by_method: dict[str, Mapping[str, Any]] = {}
    for p in matched:
        m = str(p["method"]).lower()
        by_method.setdefault(m, p)

    panels = [by_method[m] for m in target_methods if m in by_method]
    if not panels:
        return None

    fig, axes = plt.subplots(
        1, len(panels), figsize=(max(5.6, 5.2 * len(panels)), 4.9)
    )
    axes_arr = list(np.atleast_1d(axes).ravel()) if "np" in globals() else (
        [axes] if len(panels) == 1 else list(axes)
    )

    unc_edges: set[tuple[str, str]] = set()
    if "privbayes" in by_method:
        for ch, ps in (by_method["privbayes"].get("dag_parents") or {}).items():
            for pa in ps:
                unc_edges.add((str(pa), str(ch)))

    any_colliders = False
    any_removed = False
    for ax, payload in zip(axes_arr, panels):
        method = str(payload["method"]).lower()
        dag_parents = payload["dag_parents"]
        attrs = list((payload.get("domain") or {}).keys()) or list(dag_parents.keys())
        x_set, y_set, z_set = _role_sets(payload)
        proxy_colliders = set(payload.get("proxy_colliders") or ())
        if proxy_colliders:
            any_colliders = True

        g = nx.DiGraph()
        g.add_nodes_from(attrs)
        normal_edges: list[tuple[str, str]] = []
        collider_edges: list[tuple[str, str]] = []
        panel_edges: set[tuple[str, str]] = set()
        for child, pa in dag_parents.items():
            for parent in pa:
                e_tup = (str(parent), str(child))
                panel_edges.add(e_tup)
                g.add_edge(*e_tup)
                if child in proxy_colliders:
                    collider_edges.append(e_tup)
                else:
                    normal_edges.append(e_tup)

        pos, layers = _topological_layout(attrs, payload.get("dag_order"), dag_parents)
        node_colors = []
        edge_colors = []
        linewidths = []
        for a in attrs:
            if a in x_set:
                node_colors.append("#e45756")
            elif a in y_set:
                node_colors.append("#4c78a8")
            elif a in z_set:
                node_colors.append("#54a24b")
            else:
                node_colors.append("#bab0ac")

            if a in proxy_colliders:
                edge_colors.append("#7b2cbf")
                linewidths.append(2.6)
            else:
                edge_colors.append("#222222")
                linewidths.append(1.0)

        removed = sorted(unc_edges - panel_edges) if (unc_edges and method != "privbayes") else []
        if removed:
            any_removed = True
            for r_idx, (u, v) in enumerate(removed):
                rad = 0.24 if (r_idx % 2 == 0) else -0.24
                nx.draw_networkx_edges(
                    g,
                    pos,
                    ax=ax,
                    edgelist=[(u, v)],
                    edge_color="#d62728",
                    style="--",
                    arrows=True,
                    arrowsize=12,
                    width=1.45,
                    alpha=0.80,
                    connectionstyle=f"arc3,rad={rad}",
                    node_size=560,
                )

        def _edge_rad(u: str, v: str, idx: int) -> float:
            diff = abs(layers.get(v, 0) - layers.get(u, 0))
            if diff <= 1:
                return 0.10
            return 0.28 if (idx % 2 == 0) else -0.28

        for idx_e, e in enumerate(normal_edges):
            nx.draw_networkx_edges(
                g,
                pos,
                ax=ax,
                edgelist=[e],
                edge_color="#444444",
                arrows=True,
                arrowsize=13,
                width=1.3,
                connectionstyle=f"arc3,rad={_edge_rad(e[0], e[1], idx_e)}",
                node_size=560,
            )
        for idx_e, e in enumerate(collider_edges):
            nx.draw_networkx_edges(
                g,
                pos,
                ax=ax,
                edgelist=[e],
                edge_color="#7b2cbf",
                arrows=True,
                arrowsize=15,
                width=2.2,
                connectionstyle=f"arc3,rad={_edge_rad(e[0], e[1], idx_e)}",
                node_size=560,
            )

        n_col = nx.draw_networkx_nodes(
            g,
            pos,
            ax=ax,
            node_color=node_colors,
            edgecolors=edge_colors,
            linewidths=linewidths,
            node_size=560,
        )
        if n_col is not None:
            n_col.set_zorder(4)
        lbl_dict = nx.draw_networkx_labels(
            g,
            pos,
            ax=ax,
            font_size=7.4,
            font_weight="bold",
            bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 0.5},
        )
        for txt in lbl_dict.values():
            txt.set_zorder(5)

        n_rej = int(payload.get("n_rejected_total", 0))
        lbl = _METHOD_LABELS.get(method, method)
        ax.set_title(f"{lbl}\n(rejected={n_rej}, proxy colliders={len(proxy_colliders)})", fontsize=9.5)
        ax.margins(x=0.22, y=0.18)
        ax.axis("off")

    legend_handles: list[Any] = [
        Patch(facecolor="#e45756", edgecolor="#222222", label="X (protected)"),
        Patch(facecolor="#4c78a8", edgecolor="#222222", label="Y (outcome)"),
        Patch(facecolor="#54a24b", edgecolor="#222222", label="Z (admissible)"),
        Patch(facecolor="#bab0ac", edgecolor="#222222", label="Free attribute"),
        Patch(facecolor="#bab0ac", edgecolor="#7b2cbf", linewidth=2.2, label="Proxy collider"),
    ]
    if any_colliders:
        legend_handles.append(
            Line2D([0], [0], color="#7b2cbf", linewidth=2.2, label="Collider arc")
        )
    if any_removed:
        legend_handles.append(
            Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.5, label="Removed edge")
        )
    eps_raw = panels[0].get("eps")
    eps_part = f", $\\varepsilon$={float(eps_raw):g}" if eps_raw is not None else ""
    sup = maybe_suptitle(
        fig,
        f"PrivBayes DAG Comparison: {pretty_dataset_label(dataset)} (seed={seed}{eps_part})",
        fontsize=11.5,
        y=0.98,
    )
    extra_dag: list[Any] = [sup] if sup is not None else []
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(7, len(legend_handles)),
        fontsize=8,
        frameon=True,
    )
    extra_dag.append(leg)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.92 if sup is not None else 0.98))
    return _save_fig(
        fig,
        out_dir,
        f"dag_{dataset}_s{int(seed)}",
        extra_artists=extra_dag,
    )


def math_close_eps(a: Any, b: float) -> bool:
    if a is None:
        return False
    return abs(float(a) - float(b)) <= 1e-9


def generate_dag_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    seed: int = 0,
    eps: float | None = None,
    fold: int | None = None,
    benchmark: str | None = None,
) -> list[Path]:
    """Read structures/*.json and generate PrivBayes DAG comparisons per dataset (B1 + B4)."""
    res_dir = Path(results_dir)
    structures = _load_structures(res_dir / "structures")
    if not structures:
        return []

    bm_norm = None if benchmark in (None, "", "all", "ALL") else str(benchmark).strip().upper()
    filtered = [
        p
        for p in structures
        if (
            not p.get("experiment")
            or str(p.get("experiment", "")).lower() in ("e2", "e3", "e4")
        )
        and (
            bm_norm is None
            or not p.get("benchmark")
            or str(p.get("benchmark", "")).upper() == bm_norm
        )
        and str(p.get("benchmark", "")).upper() not in ("B2", "B3", "B5")
        and _is_main_full_frac(p)
    ]

    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "dags")
    available_ds = sorted(
        {
            str(p["dataset"])
            for p in filtered
            if p.get("dag_parents") is not None and p.get("dataset") is not None
        }
    )
    target_ds = (
        [str(d).strip().lower() for d in datasets]
        if datasets is not None
        else available_ds
    )
    outputs: list[Path] = []
    for ds in target_ds:
        res = plot_dag_comparison(
            filtered, dataset=ds, seed=seed, eps=eps, fold=fold, out_dir=fig_dir
        )
        if res is not None:
            outputs.extend(res)
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate PrivBayes DAG comparison figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--fold", type=int, default=None)
    args = parser.parse_args(argv)

    ds_list = [p.strip() for p in args.datasets.split(",") if p.strip()] if args.datasets else None
    paths = generate_dag_plots(
        args.results_dir,
        out_dir=args.out_dir,
        datasets=ds_list,
        seed=int(args.seed),
        eps=args.eps,
        fold=args.fold,
    )
    if paths:
        print(f"Generated {len(paths)} DAG plot file(s) in {paths[0].parent}")
    else:
        print("No matching PrivBayes DAG structure JSONs found to plot.")


if __name__ == "__main__":
    main()
