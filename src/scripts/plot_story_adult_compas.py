#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.metrics import mutual_info_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create story-driven Chow-Liu figures for adult/compas showing fairness-path "
            "violations and PreFairG vs PrivCIG structural choices."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/story_trees"))
    parser.add_argument("--datasets", nargs="+", default=["adult", "compas"])
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--format", choices=["pdf", "png", "svg"], default="pdf")
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def eps_token(epsilon: float) -> str:
    return f"{epsilon:g}".replace(".", "-")


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].astype(str)
    nun = out.nunique(dropna=False)
    keep = nun[nun > 1].index.tolist()
    return out[keep]


def mi_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    n = len(cols)
    arr = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            v = mutual_info_score(df.iloc[:, i], df.iloc[:, j])
            arr[i, j] = v
            arr[j, i] = v
    return pd.DataFrame(arr, index=cols, columns=cols)


def chow_liu_tree(mi: pd.DataFrame) -> List[Tuple[str, str]]:
    g = nx.Graph()
    cols = list(mi.columns)
    g.add_nodes_from(cols)
    for i, u in enumerate(cols):
        for v in cols[i + 1 :]:
            g.add_edge(u, v, weight=float(mi.loc[u, v]))
    t = nx.maximum_spanning_tree(g, weight="weight")
    return [tuple(sorted((u, v))) for u, v in t.edges()]


def read_method_edges(meta_path: Path) -> List[Tuple[str, str]]:
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    edges = payload.get("edges", [])
    return [tuple(sorted((a, b))) for a, b in edges]


def fairness_violations(
    nodes: Sequence[str],
    edges: Sequence[Tuple[str, str]],
    protected: Sequence[str],
    outcome: str | None,
    admissible: Sequence[str],
) -> Tuple[bool, List[List[str]]]:
    if not outcome or not protected:
        return True, []

    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)

    viol_paths: List[List[str]] = []
    adm = set(admissible)
    for p in protected:
        if not g.has_node(p) or not g.has_node(outcome):
            continue
        if not nx.has_path(g, p, outcome):
            continue
        path = nx.shortest_path(g, p, outcome)
        middle = path[1:-1]
        if not any(v in adm for v in middle):
            viol_paths.append(path)
    return len(viol_paths) == 0, viol_paths


def edge_mi_sum(edges: Sequence[Tuple[str, str]], mi: pd.DataFrame) -> float:
    s = 0.0
    for u, v in edges:
        if u in mi.columns and v in mi.columns:
            s += float(mi.loc[u, v])
    return s


def to_graph(nodes: Sequence[str], edges: Sequence[Tuple[str, str]], mi: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(nodes)
    for u, v in edges:
        w = float(mi.loc[u, v]) if (u in mi.columns and v in mi.columns) else 0.0
        g.add_edge(u, v, weight=w)
    return g


def role_colors(nodes: Sequence[str], protected: Sequence[str], outcome: str | None, admissible: Sequence[str]) -> List[str]:
    p = set(protected)
    a = set(admissible)
    colors = []
    for n in nodes:
        if n in p:
            colors.append("#D7263D")
        elif outcome is not None and n == outcome:
            colors.append("#F4C542")
        elif n in a:
            colors.append("#3FA34D")
        else:
            colors.append("#9AA5B1")
    return colors


def draw_panel(
    ax,
    title: str,
    nodes: Sequence[str],
    edges: Sequence[Tuple[str, str]],
    mi: pd.DataFrame,
    pos: Dict[str, np.ndarray],
    protected: Sequence[str],
    outcome: str | None,
    admissible: Sequence[str],
) -> Dict[str, object]:
    g = to_graph(nodes, edges, mi)
    valid, viol_paths = fairness_violations(nodes, edges, protected, outcome, admissible)
    is_tree = (g.number_of_edges() == max(0, g.number_of_nodes() - 1)) and nx.is_connected(g)

    viol_edge_set = set()
    for path in viol_paths:
        for i in range(len(path) - 1):
            viol_edge_set.add(tuple(sorted((path[i], path[i + 1]))))

    edge_colors = []
    widths = []
    edge_labels = {}
    strong_pair = tuple(sorted(("is_recid", "priors_count")))
    for u, v, d in g.edges(data=True):
        e = tuple(sorted((u, v)))
        w = float(d.get("weight", 0.0))
        widths.append(1.8 + 5.0 * w)
        if e in viol_edge_set:
            edge_colors.append("#D7263D")
        elif e == strong_pair:
            edge_colors.append("#6A0DAD")
        else:
            edge_colors.append("#4C78A8")
        edge_labels[(u, v)] = f"{w:.2f}"

    nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax,
        node_size=1450,
        node_color=role_colors(nodes, protected, outcome, admissible),
        edgecolors="#1F2933",
        linewidths=1.0,
    )
    nx.draw_networkx_edges(g, pos, ax=ax, width=widths, edge_color=edge_colors, alpha=0.95)
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=9)
    nx.draw_networkx_edge_labels(g, pos, ax=ax, edge_labels=edge_labels, font_size=7, rotate=False)

    validity = "Valid" if valid else "Invalid"
    structure = "Tree" if is_tree else "Forest / disconnected"
    ax.set_title(f"{title}\n{structure}; {validity} fairness-path structure")
    ax.axis("off")

    return {
        "valid": valid,
        "is_tree": is_tree,
        "violating_paths": [" -> ".join(p) for p in viol_paths],
        "mi_sum": edge_mi_sum(edges, mi),
        "edges": [list(e) for e in edges],
    }


def read_reference_split(data_dir: Path, dataset: str, fold: int) -> dict | None:
    p = data_dir / dataset / "mst_meta" / f"{dataset}-reference_trees.json"
    if not p.exists():
        return None
    payload = json.loads(p.read_text(encoding="utf-8"))
    for s in payload.get("splits", []):
        if int(s.get("fold", -1)) == int(fold):
            return s
    return None


def pick_train_file(data_dir: Path, dataset: str, fold: int) -> Path:
    p = data_dir / dataset / f"{dataset}-{fold}-train.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing train split: {p}")
    return p


def run_for_dataset(
    dataset: str,
    ds_cfg: dict,
    data_dir: Path,
    out_dir: Path,
    fold: int,
    eps: float,
    fmt: str,
    dpi: int,
) -> Dict[str, object]:
    outcome_list = [str(x) for x in (ds_cfg.get("OUTCOME") or [])]
    protected = [str(x) for x in (ds_cfg.get("PROTECTED") or [])]
    admissible = [str(x) for x in (ds_cfg.get("ADMISSIBLE") or [])]
    outcome = outcome_list[0] if outcome_list else None

    train_path = pick_train_file(data_dir, dataset, fold)
    df = sanitize_df(pd.read_csv(train_path))
    mi = mi_matrix(df)
    nodes = list(mi.columns)

    cl_edges = chow_liu_tree(mi)

    e_tag = eps_token(eps)
    meta_dir = data_dir / dataset / "mst_meta"
    prefair_edges = read_method_edges(meta_dir / f"{dataset}-{fold}-prefairg-e{e_tag}.meta.json")
    privcig_edges = read_method_edges(meta_dir / f"{dataset}-{fold}-privcig-e{e_tag}.meta.json")
    ref_split = read_reference_split(data_dir, dataset, fold)
    fair_opt_edges = []
    if ref_split is not None:
        fair_opt_edges = [tuple(sorted((a, b))) for a, b in ref_split.get("opt_fair", {}).get("edges", [])]
    fair_feasible_full_tree = len(fair_opt_edges) == max(0, len(nodes) - 1)

    union_g = nx.Graph()
    union_g.add_nodes_from(nodes)
    union_g.add_edges_from(cl_edges)
    union_g.add_edges_from(prefair_edges)
    union_g.add_edges_from(privcig_edges)
    pos = nx.spring_layout(union_g, seed=42, k=1.1 / max(1, np.sqrt(len(nodes))))

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    r_cl = draw_panel(axes[0], "Chow-Liu (Train)", nodes, cl_edges, mi, pos, protected, outcome, admissible)
    r_pf = draw_panel(axes[1], "PreFairG (selected edges)", nodes, prefair_edges, mi, pos, protected, outcome, admissible)
    r_pc = draw_panel(axes[2], "PrivCIG (selected edges)", nodes, privcig_edges, mi, pos, protected, outcome, admissible)

    fig.suptitle(
        f"{dataset.upper()} — fold={fold}, eps={eps:g}.  Node colors: protected=red, outcome=yellow, admissible=green",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig_path = out_dir / f"{dataset}_story_fold{fold}_eps{e_tag}.{fmt}"
    fig.savefig(fig_path, dpi=dpi if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)

    strong_edge = tuple(sorted(("is_recid", "priors_count")))
    strong_edge_mi = float(mi.loc[strong_edge[0], strong_edge[1]]) if all(x in mi.columns for x in strong_edge) else np.nan

    return {
        "dataset": dataset,
        "figure": str(fig_path),
        "outcome": outcome,
        "protected": protected,
        "admissible": admissible,
        "chow_liu": r_cl,
        "prefairg": r_pf,
        "privcig": r_pc,
        "fair_feasible_full_tree": fair_feasible_full_tree,
        "fair_opt_edge_count": len(fair_opt_edges),
        "strong_edge": [strong_edge[0], strong_edge[1]],
        "strong_edge_mi": strong_edge_mi,
        "prefair_has_strong_edge": strong_edge in {tuple(e) for e in prefair_edges},
        "privcig_has_strong_edge": strong_edge in {tuple(e) for e in privcig_edges},
    }


def write_story_report(rows: List[Dict[str, object]], out_path: Path) -> None:
    lines: List[str] = []
    lines.append("# Story Support: Adult and Compas Tree Structures")
    lines.append("")
    lines.append("Fairness-path rule used here: a path from protected to outcome is invalid if it does not pass through at least one admissible node.")
    lines.append("")
    for row in rows:
        ds = str(row["dataset"])
        cl = row["chow_liu"]
        pf = row["prefairg"]
        pc = row["privcig"]
        lines.append(f"## {ds}")
        lines.append(f"- Figure: {row['figure']}")
        lines.append(f"- Chow-Liu validity: {'valid' if cl['valid'] else 'invalid'}")
        lines.append(f"- Chow-Liu structure type: {'tree' if cl['is_tree'] else 'forest/disconnected'}")
        if cl["violating_paths"]:
            for p in cl["violating_paths"]:
                lines.append(f"- Violating path in Chow-Liu: {p}")
        lines.append(
            f"- Feasible full fair tree exists (from exact reference): {row['fair_feasible_full_tree']} "
            f"(edge_count={row['fair_opt_edge_count']})"
        )
        lines.append(f"- PreFairG structure type: {'tree' if pf['is_tree'] else 'forest/disconnected'}")
        lines.append(f"- PrivCIG structure type: {'tree' if pc['is_tree'] else 'forest/disconnected'}")
        lines.append(f"- PreFairG MI sum on train tree edges: {pf['mi_sum']:.4f}")
        lines.append(f"- PrivCIG MI sum on train tree edges: {pc['mi_sum']:.4f}")
        if ds == "adult":
            same_edges = {tuple(e) for e in pf["edges"]} == {tuple(e) for e in pc["edges"]}
            lines.append(f"- PreFairG and PrivCIG identical structure: {same_edges}")
        if ds == "compas":
            lines.append(
                f"- Strong edge is_recid-priors_count MI on train: {row['strong_edge_mi']:.4f}; "
                f"in PreFairG: {row['prefair_has_strong_edge']}; in PrivCIG: {row['privcig_has_strong_edge']}"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    sns.set_theme(style="whitegrid")
    cfg = load_yaml(args.config)
    ds_cfg = cfg.get("datasets", {})

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for ds in args.datasets:
        if ds not in ds_cfg:
            raise ValueError(f"Dataset '{ds}' not found in config datasets")
        row = run_for_dataset(
            dataset=ds,
            ds_cfg=ds_cfg[ds],
            data_dir=args.data_dir,
            out_dir=out_dir,
            fold=args.fold,
            eps=args.epsilon,
            fmt=args.format,
            dpi=args.dpi,
        )
        rows.append(row)
        print(f"Saved figure: {row['figure']}")

    summary = pd.DataFrame(
        [
            {
                "dataset": r["dataset"],
                "chow_liu_valid": r["chow_liu"]["valid"],
                "chow_liu_is_tree": r["chow_liu"]["is_tree"],
                "prefairg_valid": r["prefairg"]["valid"],
                "prefairg_is_tree": r["prefairg"]["is_tree"],
                "privcig_valid": r["privcig"]["valid"],
                "privcig_is_tree": r["privcig"]["is_tree"],
                "fair_feasible_full_tree": r["fair_feasible_full_tree"],
                "prefairg_mi_sum": r["prefairg"]["mi_sum"],
                "privcig_mi_sum": r["privcig"]["mi_sum"],
                "strong_edge_mi": r["strong_edge_mi"],
                "prefair_has_strong_edge": r["prefair_has_strong_edge"],
                "privcig_has_strong_edge": r["privcig_has_strong_edge"],
            }
            for r in rows
        ]
    )
    summary_path = out_dir / f"story_summary_fold{args.fold}_eps{eps_token(args.epsilon)}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")

    report_path = out_dir / f"story_notes_fold{args.fold}_eps{eps_token(args.epsilon)}.md"
    write_story_report(rows, report_path)
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
