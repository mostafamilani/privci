#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mutual_info_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Chow-Liu trees (maximum spanning tree with pairwise MI weights) "
            "for all datasets, and compare PreFairG vs PrivCIG trees on selected datasets."
        )
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data"),
        help="Directory that contains one subfolder per dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/plots_trees"),
        help="Output directory for generated figures and summaries",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to process (default: all subfolders in --data_dir)",
    )
    parser.add_argument(
        "--selected_datasets",
        nargs="+",
        default=["adult", "compas", "law"],
        help="Datasets for side-by-side PreFairG vs PrivCIG comparison",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=1,
        help="Fold index used to resolve generated files, e.g., <dataset>-<fold>-prefairg-e1.csv",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1.0,
        help="Epsilon used to resolve generated files",
    )
    parser.add_argument(
        "--format",
        choices=["pdf", "png", "svg"],
        default="pdf",
        help="Figure output format",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="DPI for raster formats",
    )
    return parser.parse_args()


def epsilon_token(epsilon: float) -> str:
    eps = f"{epsilon:g}"
    return eps.replace(".", "-")


def list_datasets(data_dir: Path, requested: Sequence[str] | None) -> List[str]:
    if requested:
        return list(requested)
    return sorted([p.name for p in data_dir.iterdir() if p.is_dir()])


def read_csv_checked(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def pick_original_path(data_dir: Path, dataset: str, fold: int) -> Path:
    candidates = [
        data_dir / dataset / f"{dataset}-{fold}-train.csv",
        data_dir / dataset / f"{dataset}_encoded.csv",
        data_dir / dataset / f"{dataset}.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"No source CSV found for dataset '{dataset}'")


def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Input dataframe is empty")
    x = df.copy()
    for col in x.columns:
        x[col] = x[col].astype(str)
    nunique = x.nunique(dropna=False)
    keep = nunique[nunique > 1].index.tolist()
    if len(keep) < 2:
        raise ValueError("Need at least two non-constant columns to build a tree")
    return x[keep]


def mi_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    n = len(cols)
    arr = np.zeros((n, n), dtype=float)
    for i in range(n):
        arr[i, i] = 0.0
        for j in range(i + 1, n):
            mi = mutual_info_score(df.iloc[:, i], df.iloc[:, j])
            arr[i, j] = mi
            arr[j, i] = mi
    return pd.DataFrame(arr, index=cols, columns=cols)


def chow_liu_tree(mi: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    cols = list(mi.columns)
    g.add_nodes_from(cols)
    for i, u in enumerate(cols):
        for j in range(i + 1, len(cols)):
            v = cols[j]
            g.add_edge(u, v, weight=float(mi.loc[u, v]))
    return nx.maximum_spanning_tree(g, weight="weight")


def edge_set(tree: nx.Graph) -> set[Tuple[str, str]]:
    return {tuple(sorted((u, v))) for u, v in tree.edges()}


def edge_weight_lookup(tree: nx.Graph) -> Dict[Tuple[str, str], float]:
    return {tuple(sorted((u, v))): float(w["weight"]) for u, v, w in tree.edges(data=True)}


def draw_tree(
    tree: nx.Graph,
    title: str,
    out_path: Path,
    pos: Dict[str, np.ndarray] | None = None,
    dpi: int = 220,
) -> Dict[str, np.ndarray]:
    if pos is None:
        pos = nx.spring_layout(tree, seed=42, k=1.2 / max(1, np.sqrt(tree.number_of_nodes())))

    weights = np.array([d["weight"] for _, _, d in tree.edges(data=True)], dtype=float)
    if len(weights) == 0:
        width = [1.5]
    else:
        w_min = float(weights.min())
        w_max = float(weights.max())
        if w_max > w_min:
            width = 1.5 + 4.5 * ((weights - w_min) / (w_max - w_min))
        else:
            width = np.full_like(weights, 2.8)

    fig, ax = plt.subplots(figsize=(9, 7))
    nx.draw_networkx_nodes(tree, pos, ax=ax, node_size=1650, node_color="#E9EEF9", edgecolors="#2D3E50", linewidths=1.0)
    edge_artist = nx.draw_networkx_edges(
        tree,
        pos,
        ax=ax,
        width=width,
        edge_color=weights if len(weights) else "#5B708B",
        edge_cmap=plt.cm.viridis,
        alpha=0.9,
    )
    nx.draw_networkx_labels(tree, pos, ax=ax, font_size=10)

    labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in tree.edges(data=True)}
    nx.draw_networkx_edge_labels(tree, pos, edge_labels=labels, ax=ax, font_size=8, rotate=False)

    if len(weights) and edge_artist is not None:
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(vmin=float(weights.min()), vmax=float(weights.max())))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label("Mutual Information (edge weight)")

    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi if out_path.suffix.lower() == ".png" else None)
    plt.close(fig)
    return pos


def draw_side_by_side(
    left_tree: nx.Graph,
    right_tree: nx.Graph,
    left_title: str,
    right_title: str,
    out_path: Path,
    dpi: int = 220,
) -> None:
    union_graph = nx.Graph()
    union_graph.add_nodes_from(left_tree.nodes())
    union_graph.add_nodes_from(right_tree.nodes())
    union_graph.add_edges_from(left_tree.edges())
    union_graph.add_edges_from(right_tree.edges())
    pos = nx.spring_layout(union_graph, seed=42, k=1.2 / max(1, np.sqrt(union_graph.number_of_nodes())))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, tree, title in zip(axes, [left_tree, right_tree], [left_title, right_title]):
        weights = np.array([d["weight"] for _, _, d in tree.edges(data=True)], dtype=float)
        if len(weights):
            w_min = float(weights.min())
            w_max = float(weights.max())
            if w_max > w_min:
                width = 1.5 + 4.0 * ((weights - w_min) / (w_max - w_min))
            else:
                width = np.full_like(weights, 2.8)
        else:
            width = [2.0]

        nx.draw_networkx_nodes(
            tree,
            pos,
            ax=ax,
            node_size=1400,
            node_color="#E9EEF9",
            edgecolors="#2D3E50",
            linewidths=1.0,
        )
        nx.draw_networkx_edges(
            tree,
            pos,
            ax=ax,
            width=width,
            edge_color=weights if len(weights) else "#5B708B",
            edge_cmap=plt.cm.viridis,
            alpha=0.9,
        )
        nx.draw_networkx_labels(tree, pos, ax=ax, font_size=9)
        labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in tree.edges(data=True)}
        nx.draw_networkx_edge_labels(tree, pos, edge_labels=labels, ax=ax, font_size=7, rotate=False)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi if out_path.suffix.lower() == ".png" else None)
    plt.close(fig)


def tree_stats(
    dataset: str,
    method: str,
    tree: nx.Graph,
    original_mi: pd.DataFrame,
    original_edges: set[Tuple[str, str]],
) -> Dict[str, float | str]:
    method_edges = edge_set(tree)
    overlap = len(method_edges & original_edges)
    overlap_ratio = overlap / max(1, len(original_edges))

    sum_method_mi = sum(float(d["weight"]) for _, _, d in tree.edges(data=True))
    sum_on_original = 0.0
    for u, v in method_edges:
        if u in original_mi.columns and v in original_mi.columns:
            sum_on_original += float(original_mi.loc[u, v])

    return {
        "dataset": dataset,
        "method": method,
        "edge_count": float(len(method_edges)),
        "sum_mi_on_own_data": float(sum_method_mi),
        "sum_mi_on_original_data": float(sum_on_original),
        "edge_overlap_with_original": float(overlap),
        "edge_overlap_ratio_with_original": float(overlap_ratio),
    }


def reason_best(group: pd.DataFrame, atol: float = 1e-9) -> Tuple[str, str]:
    ordered = group.sort_values(
        ["edge_overlap_ratio_with_original", "sum_mi_on_original_data"],
        ascending=[False, False],
    ).reset_index(drop=True)

    if len(ordered) < 2:
        best = str(ordered.loc[0, "method"])
        return best, f"Only one method was available; selected {best}."

    top = ordered.loc[0]
    runner = ordered.loc[1]

    overlap_diff = float(top["edge_overlap_ratio_with_original"] - runner["edge_overlap_ratio_with_original"])
    support_diff = float(top["sum_mi_on_original_data"] - runner["sum_mi_on_original_data"])

    if abs(overlap_diff) <= atol and abs(support_diff) <= atol:
        best = "Tie"
        text = (
            "PreFairG and PrivCIG are tied on structure fidelity for this dataset: "
            "same overlap with the original tree and same MI support on original data."
        )
        return best, text

    best = str(top["method"])
    text = (
        f"{best} is better on this dataset by structure fidelity: higher overlap "
        f"with the original tree and/or stronger MI support on original data."
    )
    return best, text


def main() -> None:
    args = parse_args()
    sns.set_theme(style="whitegrid")

    datasets = list_datasets(args.data_dir, args.datasets)
    eps_tok = epsilon_token(args.epsilon)

    out_orig = args.output_dir / "all_datasets"
    out_cmp = args.output_dir / "comparisons"
    out_orig.mkdir(parents=True, exist_ok=True)
    out_cmp.mkdir(parents=True, exist_ok=True)

    original_tree_info: Dict[str, Tuple[nx.Graph, pd.DataFrame]] = {}

    for ds in datasets:
        src = pick_original_path(args.data_dir, ds, args.fold)
        df = sanitize_df(read_csv_checked(src))
        mi = mi_matrix(df)
        tree = chow_liu_tree(mi)
        fig_path = out_orig / f"{ds}_chow_liu_original_fold{args.fold}.{args.format}"
        draw_tree(tree, f"{ds}: Chow-Liu Tree (Original, fold={args.fold})", fig_path, dpi=args.dpi)
        original_tree_info[ds] = (tree, mi)
        print(f"Saved original tree: {fig_path}")

    rows: List[Dict[str, float | str]] = []
    reasoning_rows: List[Dict[str, str]] = []

    for ds in args.selected_datasets:
        if ds not in original_tree_info:
            print(f"Skip selected dataset '{ds}': not present in processed datasets")
            continue

        prefair_path = args.data_dir / ds / f"{ds}-{args.fold}-prefairg-e{eps_tok}.csv"
        privcig_path = args.data_dir / ds / f"{ds}-{args.fold}-privcig-e{eps_tok}.csv"

        if not prefair_path.exists() or not privcig_path.exists():
            print(f"Skip comparison for {ds}: missing {prefair_path.name} or {privcig_path.name}")
            continue

        prefair_df = sanitize_df(read_csv_checked(prefair_path))
        privcig_df = sanitize_df(read_csv_checked(privcig_path))

        prefair_tree = chow_liu_tree(mi_matrix(prefair_df))
        privcig_tree = chow_liu_tree(mi_matrix(privcig_df))

        cmp_path = out_cmp / f"{ds}_prefairg_vs_privcig_fold{args.fold}_eps{eps_tok}.{args.format}"
        draw_side_by_side(
            prefair_tree,
            privcig_tree,
            f"{ds}: PreFairG (fold={args.fold}, eps={args.epsilon:g})",
            f"{ds}: PrivCIG (fold={args.fold}, eps={args.epsilon:g})",
            cmp_path,
            dpi=args.dpi,
        )
        print(f"Saved comparison plot: {cmp_path}")

        orig_tree, orig_mi = original_tree_info[ds]
        orig_edges = edge_set(orig_tree)
        rows.append(tree_stats(ds, "PreFairG", prefair_tree, orig_mi, orig_edges))
        rows.append(tree_stats(ds, "PrivCIG", privcig_tree, orig_mi, orig_edges))

    if rows:
        summary_df = pd.DataFrame(rows)
        summary_path = args.output_dir / f"prefairg_vs_privcig_summary_fold{args.fold}_eps{eps_tok}.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved summary table: {summary_path}")

        for ds, g in summary_df.groupby("dataset", sort=True):
            best, text = reason_best(g)
            reasoning_rows.append({"dataset": ds, "best_method": best, "reason": text})

        reasoning_df = pd.DataFrame(reasoning_rows)
        reasoning_path = args.output_dir / f"prefairg_vs_privcig_reasoning_fold{args.fold}_eps{eps_tok}.md"
        with reasoning_path.open("w", encoding="utf-8") as f:
            f.write("# PreFairG vs PrivCIG: Tree-Structure Reasoning\n\n")
            f.write(
                "Selection rule: prioritize higher edge overlap with original Chow-Liu tree, "
                "break ties using larger sum of edge MI evaluated on original data.\n\n"
            )
            for _, row in reasoning_df.iterrows():
                f.write(f"## {row['dataset']}\n")
                f.write(f"- Best method: **{row['best_method']}**\n")
                f.write(f"- Why: {row['reason']}\n\n")
        print(f"Saved reasoning note: {reasoning_path}")
    else:
        print("No comparison rows were generated. Check selected datasets / fold / epsilon.")


if __name__ == "__main__":
    main()
