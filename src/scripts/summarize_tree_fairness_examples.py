#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize example MST/PreFairG/PrivCIG structures where MST creates a "
            "protected-to-outcome path that does not pass through admissible attributes."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/tree_fairness_examples"))
    parser.add_argument("--datasets", nargs="+", default=["adult", "compas", "dutch", "german", "law"])
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--epsilon", type=float, default=1.0)
    return parser.parse_args()


def eps_token(epsilon: float) -> str:
    return f"{epsilon:g}".replace(".", "-")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_method_meta(data_dir: Path, dataset: str, fold: int, method: str, epsilon: float) -> dict[str, Any] | None:
    path = data_dir / dataset / "mst_meta" / f"{dataset}-{fold}-{method}-e{eps_token(epsilon)}.meta.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    edges = [tuple(edge) for edge in payload.get("edges", [])]
    edge_rows = payload.get("edge_mi", [])
    return {
        "path": path,
        "edges": edges,
        "edge_rows": edge_rows,
        "mi_sum": sum(float(row.get("mi") or 0.0) for row in edge_rows),
        "q_sum": sum(float(row.get("proxy_mi") or 0.0) for row in edge_rows),
    }


def violating_paths(
    nodes: list[str],
    edges: list[tuple[str, str]],
    protected: list[str],
    outcomes: list[str],
    admissible: list[str],
) -> list[list[str]]:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    paths: list[list[str]] = []
    admissible_set = set(admissible)
    for s_node in protected:
        for o_node in outcomes:
            if s_node not in graph or o_node not in graph:
                continue
            if not nx.has_path(graph, s_node, o_node):
                continue
            path = nx.shortest_path(graph, s_node, o_node)
            if not any(node in admissible_set for node in path[1:-1]):
                paths.append(path)
    return paths


def edge_key(edge: tuple[str, str]) -> tuple[str, str]:
    return tuple(sorted(edge))


def edge_score_map(meta: dict[str, Any]) -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    for row in meta["edge_rows"]:
        key = edge_key((str(row["u"]), str(row["v"])))
        out[key] = {
            "mi": float(row.get("mi") or 0.0),
            "q": float(row.get("proxy_mi") or 0.0),
        }
    return out


def format_path(path: list[str] | None) -> str:
    return " -> ".join(path) if path else ""


def format_edge_list(edges: set[tuple[str, str]], scores: dict[tuple[str, str], dict[str, float]]) -> str:
    parts = []
    for u, v in sorted(edges):
        score = scores.get((u, v), {"mi": 0.0, "q": 0.0})
        parts.append(f"{u}-{v} (mi={score['mi']:.4f}, q={score['q']:.1f})")
    return "; ".join(parts)


def summarize_dataset(
    data_dir: Path,
    dataset: str,
    ds_cfg: dict[str, Any],
    folds: list[int],
    epsilon: float,
) -> dict[str, Any] | None:
    nodes = [str(x) for x in ds_cfg.get("FIDELITY", [])]
    protected = [str(x) for x in ds_cfg.get("PROTECTED", [])]
    outcomes = [str(x) for x in ds_cfg.get("OUTCOME", [])]
    admissible = [str(x) for x in ds_cfg.get("ADMISSIBLE", [])]

    for fold in folds:
        metas = {
            method: read_method_meta(data_dir, dataset, fold, method, epsilon)
            for method in ["mst", "prefairg", "privcig"]
        }
        if any(value is None for value in metas.values()):
            continue

        assert metas["mst"] is not None
        assert metas["prefairg"] is not None
        assert metas["privcig"] is not None

        paths = {
            method: violating_paths(nodes, meta["edges"], protected, outcomes, admissible)
            for method, meta in metas.items()
            if meta is not None
        }

        if not paths["mst"] or paths["prefairg"] or paths["privcig"]:
            continue

        prefair_edges = {edge_key(edge) for edge in metas["prefairg"]["edges"]}
        privci_edges = {edge_key(edge) for edge in metas["privcig"]["edges"]}
        prefair_scores = edge_score_map(metas["prefairg"])
        privci_scores = edge_score_map(metas["privcig"])

        privci_only = privci_edges - prefair_edges
        prefair_only = prefair_edges - privci_edges

        return {
            "dataset": dataset,
            "fold": fold,
            "epsilon": epsilon,
            "protected": ", ".join(protected),
            "outcome": ", ".join(outcomes),
            "admissible": ", ".join(admissible),
            "mst_valid": False,
            "prefairg_valid": True,
            "privcig_valid": True,
            "mst_violating_path": format_path(paths["mst"][0]),
            "mst_mi_sum": metas["mst"]["mi_sum"],
            "prefairg_mi_sum": metas["prefairg"]["mi_sum"],
            "privcig_mi_sum": metas["privcig"]["mi_sum"],
            "mst_q_sum": metas["mst"]["q_sum"],
            "prefairg_q_sum": metas["prefairg"]["q_sum"],
            "privcig_q_sum": metas["privcig"]["q_sum"],
            "privcig_minus_prefairg_mi": metas["privcig"]["mi_sum"] - metas["prefairg"]["mi_sum"],
            "privcig_minus_prefairg_q": metas["privcig"]["q_sum"] - metas["prefairg"]["q_sum"],
            "privcig_only_edges": format_edge_list(privci_only, privci_scores),
            "prefairg_only_edges": format_edge_list(prefair_only, prefair_scores),
        }

    return None


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Tree Fairness Examples",
        "",
        "Fairness-path rule: every path from a protected attribute to an outcome must pass through at least one admissible attribute.",
        "The examples below are the first available fold, at the requested epsilon, where MST violates the rule and both PreFairG and PrivCIG satisfy it.",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['dataset']} (fold={row['fold']}, epsilon={row['epsilon']:g})",
                f"- Roles: protected={row['protected']}; outcome={row['outcome']}; admissible={row['admissible'] or '(none)'}",
                f"- MST violating path: {row['mst_violating_path']}",
                f"- MI sums: MST={row['mst_mi_sum']:.4f}; PreFairG={row['prefairg_mi_sum']:.4f}; PrivCIG={row['privcig_mi_sum']:.4f}; PrivCIG-PreFairG={row['privcig_minus_prefairg_mi']:+.4f}",
                f"- q sums: MST={row['mst_q_sum']:.1f}; PreFairG={row['prefairg_q_sum']:.1f}; PrivCIG={row['privcig_q_sum']:.1f}; PrivCIG-PreFairG={row['privcig_minus_prefairg_q']:+.1f}",
                f"- Edges only in PrivCIG: {row['privcig_only_edges'] or '(none)'}",
                f"- Edges only in PreFairG: {row['prefairg_only_edges'] or '(none)'}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config).get("datasets", {})
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset in args.datasets:
        if dataset not in cfg:
            raise ValueError(f"Dataset not found in config: {dataset}")
        row = summarize_dataset(args.data_dir, dataset, cfg[dataset], args.folds, args.epsilon)
        if row is None:
            print(f"No valid example found for {dataset}")
        else:
            rows.append(row)
            print(f"Selected {dataset}: fold={row['fold']}, MST path={row['mst_violating_path']}")

    if not rows:
        raise ValueError("No examples were found.")

    csv_path = args.output_dir / f"tree_fairness_examples_eps{eps_token(args.epsilon)}.csv"
    md_path = args.output_dir / f"tree_fairness_examples_eps{eps_token(args.epsilon)}.md"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    write_markdown(rows, md_path)
    print(f"Saved CSV: {csv_path}")
    print(f"Saved Markdown: {md_path}")


if __name__ == "__main__":
    main()
