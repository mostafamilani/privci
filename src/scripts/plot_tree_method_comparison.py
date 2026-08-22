#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot MST, PreFairG, and PrivCIG trees side by side.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--examples", type=Path, default=Path("results/tree_fairness_examples/tree_fairness_examples_eps1.csv"))
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/tree_method_comparisons"))
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--format", choices=["pdf", "png", "svg"], default="pdf")
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def eps_token(epsilon: float) -> str:
    return f"{epsilon:g}".replace(".", "-")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_meta(data_dir: Path, dataset: str, fold: int, method: str, epsilon: float) -> dict[str, Any]:
    path = data_dir / dataset / "mst_meta" / f"{dataset}-{fold}-{method}-e{eps_token(epsilon)}.meta.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing metadata: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload


def edge_key(u: str, v: str) -> tuple[str, str]:
    return tuple(sorted((u, v)))


def build_graph(nodes: list[str], meta: dict[str, Any]) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    edge_scores = {edge_key(str(e["u"]), str(e["v"])): e for e in meta.get("edge_mi", [])}
    for u, v in meta.get("edges", []):
        score = edge_scores.get(edge_key(str(u), str(v)), {})
        graph.add_edge(str(u), str(v), mi=float(score.get("mi") or 0.0), q=float(score.get("proxy_mi") or 0.0))
    return graph


def violating_edges(
    graph: nx.Graph,
    protected: list[str],
    outcomes: list[str],
    admissible: list[str],
) -> set[tuple[str, str]]:
    bad_edges: set[tuple[str, str]] = set()
    admissible_set = set(admissible)
    for s_node in protected:
        for o_node in outcomes:
            if s_node not in graph or o_node not in graph or not nx.has_path(graph, s_node, o_node):
                continue
            path = nx.shortest_path(graph, s_node, o_node)
            if any(node in admissible_set for node in path[1:-1]):
                continue
            for i in range(len(path) - 1):
                bad_edges.add(edge_key(path[i], path[i + 1]))
    return bad_edges


def role_color(node: str, protected: list[str], outcomes: list[str], admissible: list[str]) -> str:
    if node in protected:
        return "#D7263D"
    if node in outcomes:
        return "#F4C542"
    if node in admissible:
        return "#3FA34D"
    return "#9AA5B1"


def draw_panel(
    ax,
    graph: nx.Graph,
    title: str,
    pos: dict[str, Any],
    protected: list[str],
    outcomes: list[str],
    admissible: list[str],
) -> None:
    bad = violating_edges(graph, protected, outcomes, admissible)
    valid = len(bad) == 0
    is_tree = graph.number_of_edges() == max(0, graph.number_of_nodes() - 1) and nx.is_connected(graph)

    q_values = [float(data.get("q", 0.0)) for _, _, data in graph.edges(data=True)]
    q_max = max(q_values) if q_values else 1.0
    widths = [1.4 + 4.0 * (float(data.get("q", 0.0)) / q_max) for _, _, data in graph.edges(data=True)]
    edge_colors = [
        "#D7263D" if edge_key(u, v) in bad else "#4C78A8"
        for u, v in graph.edges()
    ]

    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=1250,
        node_color=[role_color(n, protected, outcomes, admissible) for n in graph.nodes()],
        edgecolors="#1F2933",
        linewidths=0.9,
    )
    nx.draw_networkx_edges(graph, pos, ax=ax, width=widths, edge_color=edge_colors, alpha=0.95)
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8)
    labels = {(u, v): f"{data.get('q', 0.0):.0f}" for u, v, data in graph.edges(data=True)}
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=labels, ax=ax, font_size=6, rotate=False)

    structure = "Tree" if is_tree else "Forest"
    validity = "valid" if valid else "invalid"
    q_sum = sum(q_values)
    mi_sum = sum(float(data.get("mi", 0.0)) for _, _, data in graph.edges(data=True))
    ax.set_title(f"{title}\n{structure}, {validity}; q={q_sum:.0f}, MI={mi_sum:.3f}", fontsize=10)
    ax.axis("off")


def plot_dataset(row: pd.Series, cfg: dict[str, Any], data_dir: Path, output_dir: Path, fmt: str, dpi: int) -> Path:
    dataset = str(row["dataset"])
    fold = int(row["fold"])
    epsilon = float(row["epsilon"])
    ds_cfg = cfg["datasets"][dataset]
    nodes = [str(x) for x in ds_cfg.get("FIDELITY", [])]
    protected = [str(x) for x in ds_cfg.get("PROTECTED", [])]
    outcomes = [str(x) for x in ds_cfg.get("OUTCOME", [])]
    admissible = [str(x) for x in ds_cfg.get("ADMISSIBLE", [])]

    metas = {
        "MST": read_meta(data_dir, dataset, fold, "mst", epsilon),
        "PreFairG": read_meta(data_dir, dataset, fold, "prefairg", epsilon),
        "PrivCIG": read_meta(data_dir, dataset, fold, "privcig", epsilon),
    }
    graphs = {method: build_graph(nodes, meta) for method, meta in metas.items()}

    union = nx.Graph()
    union.add_nodes_from(nodes)
    for graph in graphs.values():
        union.add_edges_from(graph.edges())
    pos = nx.spring_layout(union, seed=42, k=1.25 / max(1, len(nodes) ** 0.5))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, method in zip(axes, ["MST", "PreFairG", "PrivCIG"]):
        draw_panel(ax, graphs[method], method, pos, protected, outcomes, admissible)

    fig.suptitle(
        f"{dataset.upper()} fold={fold}, epsilon={epsilon:g}. "
        "Node colors: protected=red, outcome=yellow, admissible=green. Edge labels are q.",
        fontsize=12,
    )
    fig.tight_layout()
    out_path = output_dir / f"{dataset}_mst_prefairg_privcig_fold{fold}_eps{eps_token(epsilon)}.{fmt}"
    fig.savefig(out_path, dpi=dpi if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    examples = pd.read_csv(args.examples)
    if args.datasets:
        examples = examples[examples["dataset"].isin(args.datasets)].copy()
    if examples.empty:
        raise ValueError("No examples selected.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for _, row in examples.iterrows():
        out_path = plot_dataset(row, cfg, args.data_dir, args.output_dir, args.format, args.dpi)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
