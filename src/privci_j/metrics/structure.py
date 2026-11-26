"""Structure summary metrics: edge Jaccard overlap, tree MI sum, and side counts."""

from __future__ import annotations

import itertools
import math
from typing import Any, Iterable, Mapping, Sequence

from mbi import Dataset, Domain
import pandas as pd

from privci_j.models import _normalize_domain, cmi_from_joint, empirical_marginal


def _canon_edge(u: str, v: str) -> tuple[str, str]:
    us, vs = str(u), str(v)
    return (us, vs) if us <= vs else (vs, us)


def edges_from_structure(structure: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Extract canonical undirected edges from structure['edges'] or structure['scopes']."""
    raw_edges = structure.get("edges")
    edges: set[tuple[str, str]] = set()
    if raw_edges:
        for edge in raw_edges:
            if len(edge) != 2:
                continue
            u, v = str(edge[0]), str(edge[1])
            if u != v:
                edges.add(_canon_edge(u, v))
        return edges

    for scope in structure.get("scopes") or ():
        if len(scope) >= 2:
            for u, v in itertools.combinations((str(a) for a in scope), 2):
                if u != v:
                    edges.add(_canon_edge(u, v))
    return edges


def jaccard_edges(
    edges_a: Iterable[Sequence[str]],
    edges_b: Iterable[Sequence[str]],
) -> float:
    """Compute Jaccard similarity |E_a & E_b| / |E_a | E_b| (1.0 when both empty)."""
    set_a = {_canon_edge(str(e[0]), str(e[1])) for e in edges_a if len(e) == 2 and e[0] != e[1]}
    set_b = {_canon_edge(str(e[0]), str(e[1])) for e in edges_b if len(e) == 2 and e[0] != e[1]}
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return float(len(set_a & set_b)) / float(len(union))


def tree_mi_sum(
    real_df: pd.DataFrame | Dataset,
    domain: Domain | Mapping[str, int],
    edges: Sequence[Sequence[str]],
    *,
    base: float = math.e,
) -> float:
    """Sum exact unsmoothed empirical pairwise mutual information along deduplicated edges."""
    frame = real_df.df if isinstance(real_df, Dataset) else real_df
    if len(frame) == 0:
        raise ValueError("Cannot compute tree_mi_sum on an empty DataFrame.")
    dom = _normalize_domain(domain)

    canon = sorted(
        {_canon_edge(str(e[0]), str(e[1])) for e in edges if len(e) == 2 and e[0] != e[1]}
    )
    total = 0.0
    for u, v in canon:
        joint = empirical_marginal(frame, dom, (u, v))
        total += cmi_from_joint(joint, 1, 1, 0, base=base)
    return float(total)


def summarize_structure(
    structure: Mapping[str, Any],
    *,
    unconstrained_structure: Mapping[str, Any] | None = None,
    real_df: pd.DataFrame | Dataset | None = None,
    domain: Domain | Mapping[str, int] | None = None,
    base: float = math.e,
) -> dict[str, Any]:
    """Summarize structural properties (scopes, edges, rejections, sides, Jaccard, MI sum)."""
    scopes = structure.get("scopes") or []
    edges = edges_from_structure(structure)
    side_map = structure.get("side") or {}

    summary: dict[str, Any] = {
        "n_scopes": int(len(scopes)),
        "n_edges": int(len(edges)),
        "n_rejected_total": int(structure.get("n_rejected_total", 0)),
        "n_side_L": int(sum(1 for v in side_map.values() if v == "L")),
        "n_side_R": int(sum(1 for v in side_map.values() if v == "R")),
        "n_side_isolated": int(sum(1 for v in side_map.values() if v == "isolated")),
    }

    if unconstrained_structure is not None:
        unc_edges = edges_from_structure(unconstrained_structure)
        summary["jaccard_vs_unconstrained"] = jaccard_edges(edges, unc_edges)

    if real_df is not None and domain is not None and edges:
        summary["mi_sum"] = tree_mi_sum(real_df, domain, sorted(edges), base=base)

    return summary
