"""Side-by-side structure graph visualizations for MST and AIM families (Section 15.1)."""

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

_LABELS: dict[str, str] = {
    **_METHOD_LABELS,
    "chow_liu_ci": "ChowLiu-CI",
    "chow_liu": "ChowLiu",
    "privci_aim_planned": "PrivCI-AIM (planned)",
}


def _load_structures(structures_dir: Path) -> list[dict[str, Any]]:
    if not structures_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(structures_dir.glob("*.json")):
        with p.open("r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def _canon_edge(u: str, v: str) -> tuple[str, str]:
    us, vs = str(u), str(v)
    return (us, vs) if us <= vs else (vs, us)


def _edges_from_payload(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    edges = payload.get("edges") or []
    out = {_canon_edge(e[0], e[1]) for e in edges if len(e) == 2 and e[0] != e[1]}
    if out:
        return out
    for sc in payload.get("scopes") or ():
        if len(sc) >= 2:
            for i in range(len(sc)):
                for j in range(i + 1, len(sc)):
                    if sc[i] != sc[j]:
                        out.add(_canon_edge(sc[i], sc[j]))
    return out


def _collect_all_nodes(payloads: Sequence[Mapping[str, Any]]) -> list[str]:
    """Collect deterministic union of all node/attribute names across structure payloads."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(name: Any) -> None:
        s = str(name)
        if s and s not in seen:
            seen.add(s)
            ordered.append(s)

    for p in payloads:
        dom = p.get("domain")
        if isinstance(dom, Mapping):
            for k in dom.keys():
                _add(k)
        for key in ("attrs", "nodes"):
            seq = p.get(key)
            if isinstance(seq, (list, tuple)):
                for a in seq:
                    _add(a)
        for u, v in sorted(_edges_from_payload(p)):
            _add(u)
            _add(v)
        for key in ("scopes", "cliques"):
            seq = p.get(key)
            if isinstance(seq, (list, tuple)):
                for sc in seq:
                    if isinstance(sc, (list, tuple)):
                        for a in sc:
                            _add(a)
        side = p.get("side")
        if isinstance(side, Mapping):
            for k in side.keys():
                _add(k)
        for c in p.get("constraints") or ():
            if isinstance(c, Mapping):
                for role in ("X", "Y", "Z"):
                    for a in c.get(role) or ():
                        _add(a)
    return ordered


def compute_dataset_layout(
    payload: Mapping[str, Any],
    *,
    extra_nodes: Sequence[str] | None = None,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute a deterministic spring_layout once per dataset from Chow-Liu + union nodes."""
    nodes = _collect_all_nodes([payload])
    seen = set(nodes)
    if extra_nodes is not None:
        for n in extra_nodes:
            ns = str(n)
            if ns and ns not in seen:
                seen.add(ns)
                nodes.append(ns)

    g = nx.Graph()
    g.add_nodes_from(nodes)
    for u, v in sorted(_edges_from_payload(payload)):
        g.add_edge(u, v)
    if len(g.nodes) == 0:
        return {}
    k_opt = 1.6 / math.sqrt(max(1, len(g.nodes)))
    raw_pos = nx.spring_layout(g, k=k_opt, iterations=120, seed=int(seed))
    coords = {str(k): np.array([float(xy[0]), float(xy[1])], dtype=np.float64) for k, xy in raw_pos.items()}
    # Deterministic minimum-distance repulsion pass so nodes and labels never collide
    ordered_nodes = sorted(coords.keys())
    min_dist = 0.28
    for _ in range(25):
        moved = False
        for i in range(len(ordered_nodes)):
            u = ordered_nodes[i]
            for j in range(i + 1, len(ordered_nodes)):
                v = ordered_nodes[j]
                delta = coords[v] - coords[u]
                dist = float(np.linalg.norm(delta))
                if dist < min_dist:
                    direction = np.array([1.0, 0.0]) if dist < 1e-9 else (delta / dist)
                    shift = 0.5 * (min_dist - dist) * direction
                    coords[u] -= shift
                    coords[v] += shift
                    moved = True
        if not moved:
            break
    return {k: (float(v[0]), float(v[1])) for k, v in coords.items()}


def compute_separation_layout(
    attrs: Sequence[str],
    x_set: set[str],
    y_set: set[str],
    z_set: set[str],
    side_map: Mapping[str, str] | None = None,
) -> dict[str, tuple[float, float]]:
    """Deterministic 5-column separation layout: X (-2.8) | L (-1.4) | Z (0) | R (+1.4) | Y (+2.8)."""
    s_map = side_map or {}
    cols: dict[float, list[str]] = {-2.8: [], -1.4: [], 0.0: [], 1.4: [], 2.8: []}
    iso_nodes: list[str] = []
    for a in attrs:
        if a in x_set:
            cols[-2.8].append(a)
        elif a in y_set:
            cols[2.8].append(a)
        elif a in z_set:
            cols[0.0].append(a)
        else:
            s_val = str(s_map.get(a, "")).strip()
            if s_val == "L":
                cols[-1.4].append(a)
            elif s_val == "R":
                cols[1.4].append(a)
            else:
                iso_nodes.append(a)

    # Distribute unassigned/isolated free attributes cleanly in center band without colliding with Z
    cols[0.0].extend(iso_nodes)

    pos: dict[str, tuple[float, float]] = {}
    for x_coord, node_list in cols.items():
        if not node_list:
            continue
        k = len(node_list)
        if abs(x_coord) in (1.4,):
            y_vals = np.linspace(0.9, -0.9, k) if k > 1 else [0.22]
        else:
            y_vals = np.linspace(1.25, -1.25, k) if k > 1 else [0.0]
        for node, y_v in zip(node_list, y_vals):
            pos[node] = (float(x_coord), float(y_v))
    return pos


def _role_sets(payload: Mapping[str, Any]) -> tuple[set[str], set[str], set[str]]:
    x_set, y_set, z_set = set(), set(), set()
    for c in payload.get("constraints") or ():
        x_set.update(str(a) for a in (c.get("X") or ()))
        y_set.update(str(a) for a in (c.get("Y") or ()))
        z_set.update(str(a) for a in (c.get("Z") or ()))
    return x_set, y_set, z_set


def _load_real_edge_mi(
    config_path: str | Path | None,
    dataset: str,
    fold: int,
) -> dict[tuple[str, str], float] | None:
    """Optionally compute exact real-data pairwise MI edge weights when --config is supplied."""
    if config_path is None:
        return None
    try:
        from privci_j.benchmarks.real import load_real_fold
        from privci_j.constraints import load_journal_config
        from privci_j.experiments.common import resolve_config_path
        from privci_j.methods.references import pairwise_mi_matrix

        cfg_p, repo_root = resolve_config_path(config_path)
        cfg = load_journal_config(cfg_p)
        if dataset not in (cfg.get("datasets") or {}):
            return None
        fd = load_real_fold(cfg, dataset, max(1, int(fold)), n_frac=1.0, seed=0, repo_root=repo_root)
        mat = pairwise_mi_matrix(fd.train.df, fd.domain)
        attrs = list(fd.domain.attrs)
        out: dict[tuple[str, str], float] = {}
        for i in range(len(attrs)):
            for j in range(i + 1, len(attrs)):
                out[_canon_edge(attrs[i], attrs[j])] = float(mat[i, j])
        return out
    except Exception:
        return None


def _draw_panel(
    ax: plt.Axes,
    payload: Mapping[str, Any],
    *,
    pos: Mapping[str, tuple[float, float]],
    x_set: set[str],
    y_set: set[str],
    z_set: set[str],
    unc_edges: set[tuple[str, str]] | None,
    edge_mi: Mapping[tuple[str, str], float] | None,
) -> None:
    attrs = list(pos.keys())
    method = str(payload.get("method", "")).lower()
    edges = _edges_from_payload(payload)
    side_map = payload.get("side") or {}

    g = nx.Graph()
    g.add_nodes_from(attrs)
    g.add_edges_from(edges)

    # Subtle L | Z | R separation band shading
    ax.axvspan(-0.70, 0.70, facecolor="#edf7ed", alpha=0.45, zorder=0)
    ax.axvline(-0.70, color="#aaaaaa", linestyle=":", linewidth=0.9, alpha=0.7, zorder=0)
    ax.axvline(0.70, color="#aaaaaa", linestyle=":", linewidth=0.9, alpha=0.7, zorder=0)

    # Light background shading halo indicating each free attribute's side (L / R / isolated)
    halo_colors = []
    halo_nodes = []
    for a in attrs:
        if a in x_set or a in y_set or a in z_set:
            continue
        side = str(side_map.get(a, "")).strip()
        if side == "L":
            halo_nodes.append(a)
            halo_colors.append("#f8c8c8")
        elif side == "R":
            halo_nodes.append(a)
            halo_colors.append("#c8dcf4")
        elif side.lower() == "isolated":
            halo_nodes.append(a)
            halo_colors.append("#e5e5e5")

    if halo_nodes:
        h_col = nx.draw_networkx_nodes(
            g,
            pos,
            ax=ax,
            nodelist=halo_nodes,
            node_color=halo_colors,
            node_size=920,
            alpha=0.75,
        )
        if h_col is not None:
            h_col.set_zorder(1)

    # Draw removed unconstrained edges red dashed (slightly curved to avoid node occlusion)
    if unc_edges and method not in ("mst", "aim", "chow_liu"):
        removed = sorted(unc_edges - edges)
        if removed:
            nx.draw_networkx_edges(
                g,
                pos,
                ax=ax,
                edgelist=removed,
                edge_color="#d62728",
                style="dashed",
                width=1.25,
                alpha=0.78,
                arrows=True,
                arrowstyle="-",
                connectionstyle="arc3,rad=0.14",
                node_size=460,
            )

    # Draw active edges scaled by real MI if provided (slightly curved to avoid node occlusion)
    active = sorted(edges)
    if active:
        if edge_mi:
            max_mi = max(1e-9, max(edge_mi.get(e, 0.0) for e in active))
            widths = [0.8 + 3.4 * (edge_mi.get(e, 0.0) / max_mi) for e in active]
        else:
            widths = [1.8 for _ in active]
        nx.draw_networkx_edges(
            g,
            pos,
            ax=ax,
            edgelist=active,
            edge_color="#333333",
            width=widths,
            alpha=0.88,
            arrows=True,
            arrowstyle="-",
            connectionstyle="arc3,rad=0.10",
            node_size=460,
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
        linewidths=1.0,
        node_size=460,
    )
    if n_col is not None:
        n_col.set_zorder(4)
    lbl_dict = nx.draw_networkx_labels(
        g,
        pos,
        ax=ax,
        font_size=7.0,
        font_weight="bold",
        bbox={"facecolor": "white", "alpha": 0.68, "edgecolor": "none", "pad": 0.6},
    )
    for txt in lbl_dict.values():
        txt.set_zorder(5)
    n_rej = int(payload.get("n_rejected_total", 0))
    lbl = _LABELS.get(method, method)
    ax.set_title(f"{lbl}\n(|E|={len(edges)}, rej={n_rej})", fontsize=9.0)
    ax.margins(x=0.22, y=0.18)
    ax.axis("off")


def plot_structure_panels(
    structures: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    seed: int = 0,
    eps: float | None = None,
    fold: int | None = None,
    edge_mi: Mapping[tuple[str, str], float] | None = None,
    out_dir: Path,
) -> list[Path]:
    """Plot side-by-side tree (MST/PrivCI-MST/PreFair-G/ChowLiu-CI) and AIM scope panels."""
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

    if eps is None:
        eps_vals = sorted(
            {float(p["eps"]) for p in ds_fold if p.get("eps") is not None and math.isfinite(float(p["eps"]))}
        )
        chosen_eps = eps_vals[-1] if eps_vals else None
    else:
        chosen_eps = float(eps)

    by_method: dict[str, Mapping[str, Any]] = {}
    for p in ds_fold:
        m = str(p.get("method", "")).lower()
        p_eps = p.get("eps")
        p_seed = int(p.get("seed", 0) or 0)
        if m in ("chow_liu", "chow_liu_ci"):
            by_method.setdefault(m, p)
        elif p_seed == int(seed) and (
            chosen_eps is None
            or (p_eps is not None and math.isclose(float(p_eps), chosen_eps, abs_tol=1e-9))
        ):
            by_method.setdefault(m, p)

    tree_order = [m for m in ("mst", "privci_mst", "prefair_g", "chow_liu_ci") if m in by_method]
    aim_order = [m for m in ("aim", "privci_aim", "privci_aim_planned") if m in by_method]
    if not tree_order and not aim_order:
        return []

    ref_layout_payload = (
        by_method.get("chow_liu")
        or by_method.get("chow_liu_ci")
        or by_method.get("mst")
        or next(iter(by_method.values()))
    )
    all_nodes = _collect_all_nodes(list(by_method.values()))
    ref_constraints = next(
        (p for p in by_method.values() if p.get("constraints")),
        ref_layout_payload,
    )
    x_set, y_set, z_set = _role_sets(ref_constraints)
    ref_side_payload = (
        by_method.get("chow_liu_ci")
        or by_method.get("privci_mst")
        or by_method.get("privci_aim")
        or by_method.get("prefair_g")
        or ref_layout_payload
    )
    pos = compute_separation_layout(
        all_nodes,
        x_set,
        y_set,
        z_set,
        side_map=ref_side_payload.get("side") or {},
    )

    rows_spec: list[tuple[list[str], set[tuple[str, str]] | None]] = []
    if tree_order:
        unc_mst = _edges_from_payload(by_method["mst"]) if "mst" in by_method else None
        rows_spec.append((tree_order, unc_mst))
    if aim_order:
        unc_aim = _edges_from_payload(by_method["aim"]) if "aim" in by_method else None
        rows_spec.append((aim_order, unc_aim))

    n_rows = len(rows_spec)
    n_cols = max(len(r[0]) for r in rows_spec)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.2 * n_cols, 4.1 * n_rows), squeeze=False
    )

    for r_idx, (m_list, unc_edges) in enumerate(rows_spec):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(m_list):
                ax.axis("off")
                continue
            _draw_panel(
                ax,
                by_method[m_list[c_idx]],
                pos=pos,
                x_set=x_set,
                y_set=y_set,
                z_set=z_set,
                unc_edges=unc_edges,
                edge_mi=edge_mi,
            )

    has_isolated = any(
        str(s_val).strip().lower() == "isolated"
        for m_list, _ in rows_spec
        for m in m_list
        for s_val in (by_method[m].get("side") or {}).values()
    )
    legend_handles = [
        Patch(facecolor="#e45756", edgecolor="#222222", label="X (protected)"),
        Patch(facecolor="#4c78a8", edgecolor="#222222", label="Y (outcome)"),
        Patch(facecolor="#54a24b", edgecolor="#222222", label="Z (admissible)"),
        Patch(facecolor="#bab0ac", edgecolor="#222222", label="Free"),
        Patch(facecolor="#f8c8c8", edgecolor="#aaaaaa", label="Side L halo"),
        Patch(facecolor="#c8dcf4", edgecolor="#aaaaaa", label="Side R halo"),
    ]
    if has_isolated:
        legend_handles.append(
            Patch(facecolor="#e5e5e5", edgecolor="#aaaaaa", label="Isolated halo")
        )
    legend_handles.append(
        Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.3, label="Removed edge")
    )
    eps_lbl = f"{chosen_eps:g}" if chosen_eps is not None else "n/a"
    sup = maybe_suptitle(
        fig,
        f"Structure Graphs: {pretty_dataset_label(dataset)} (fold={chosen_fold}, $\\varepsilon$={eps_lbl}, seed={seed})",
        fontsize=11.5,
        y=0.99,
    )
    extra_st: list[Any] = [sup] if sup is not None else []
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(4, len(legend_handles)),
        fontsize=8.0,
        frameon=True,
    )
    extra_st.append(leg)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94 if sup is not None else 0.99))
    return list(_save_fig(fig, out_dir, f"structures_{ds_key}_s{int(seed)}", extra_artists=extra_st))


def generate_structure_plots(
    results_dir: str | Path = "results/journal",
    *,
    out_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    datasets: Sequence[str] | None = None,
    seed: int = 0,
    eps: float | None = None,
    fold: int | None = None,
    benchmark: str | None = "B1",
) -> list[Path]:
    """Read structures/*.json and generate side-by-side structure panels per dataset."""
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

    fig_dir = Path(out_dir) if out_dir is not None else (res_dir / "figures" / "structures")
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
        edge_mi = _load_real_edge_mi(config_path, ds, fold if fold is not None else 1)
        outputs.extend(
            plot_structure_panels(
                filtered,
                dataset=ds,
                seed=seed,
                eps=eps,
                fold=fold,
                edge_mi=edge_mi,
                out_dir=fig_dir,
            )
        )
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate side-by-side structure graph figures.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--fold", type=int, default=None)
    args = parser.parse_args(argv)

    datasets = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets
        else None
    )
    paths = generate_structure_plots(
        args.results_dir,
        out_dir=args.out_dir,
        config_path=args.config,
        datasets=datasets,
        seed=int(args.seed),
        eps=args.eps,
        fold=args.fold,
    )
    print(f"Generated {len(paths)} structure plot files.")


if __name__ == "__main__":
    main()
