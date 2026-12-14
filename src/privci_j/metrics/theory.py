"""Non-private theory diagnostics: BestSplit price of structure and structural_cost."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from mbi import Dataset, Domain, LinearMeasurement, estimation
import numpy as np
import pandas as pd

from privci_j.constraints import CISpec
from privci_j.models import (
    PGMModel,
    ProbModel,
    _normalize_domain,
    cmi_from_joint,
    empirical_marginal,
    entropy_from_probs,
    kl_divergence,
)


def _sparse_entropy(
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    domain: Domain | None = None,
    base: float = math.e,
) -> float:
    """Compute exact unsmoothed empirical entropy H(cols) in O(n) memory via observed counts."""
    if len(cols) == 0:
        return 0.0

    col_list = list(cols)
    can_pack = True
    cards: list[int] = []
    prod = 1
    for c in col_list:
        ser = df[c]
        if not pd.api.types.is_integer_dtype(ser.dtype):
            can_pack = False
            break
        arr = ser.to_numpy(dtype=np.int64, copy=False)
        if arr.size > 0 and np.any(arr < 0):
            can_pack = False
            break
        if domain is not None and c in domain:
            card = int(domain[c])
            if arr.size > 0 and int(arr.max()) >= card:
                can_pack = False
                break
        else:
            card = int(arr.max()) + 1 if arr.size > 0 else 1
        card = max(1, card)
        if prod > (2**62 - 1) // card:
            can_pack = False
            break
        prod *= card
        cards.append(card)

    if can_pack:
        keys = np.zeros(len(df), dtype=np.int64)
        for c, card in zip(col_list, cards):
            keys = keys * card + df[c].to_numpy(dtype=np.int64, copy=False)
        _, counts = np.unique(keys, return_counts=True)
    else:
        counts = df.groupby(col_list, sort=False, dropna=False).size().to_numpy(dtype=np.float64)

    return entropy_from_probs(counts, base=base)


@dataclass(frozen=True)
class BestSplitResult:
    """Exact decomposition of structural price relative to optimal repair."""

    constraint_name: str
    X: tuple[str, ...]
    Y: tuple[str, ...]
    Z: tuple[str, ...]
    L: tuple[str, ...]
    R: tuple[str, ...]
    side: dict[str, str]
    repair_cost: float
    bestsplit_cost: float
    price: float
    per_attr_delta: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_name": self.constraint_name,
            "X": list(self.X),
            "Y": list(self.Y),
            "Z": list(self.Z),
            "L": list(self.L),
            "R": list(self.R),
            "side": dict(self.side),
            "repair_cost": float(self.repair_cost),
            "bestsplit_cost": float(self.bestsplit_cost),
            "price": float(self.price),
            "per_attr_delta": dict(self.per_attr_delta),
        }


def compute_best_split(
    data: Dataset | pd.DataFrame,
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
    *,
    max_free: int = 16,
    base: float = math.e,
) -> BestSplitResult:
    """Exhaustively find side assignment (L, R) of free attributes minimizing CMI(L; R | Z)."""
    dom = _normalize_domain(domain)
    df = data.df if isinstance(data, Dataset) else data
    if len(df) == 0:
        raise ValueError("Cannot compute BestSplit on an empty table.")
    constraint.validate(dom.attrs)

    free = constraint.free_attrs(dom.attrs)
    m = len(free)
    if m > max_free:
        raise ValueError(
            f"BestSplit exhaustive search supports at most max_free={max_free} free attributes, "
            f"got {m}."
        )

    h_all = _sparse_entropy(df, dom.attrs, domain=dom, base=base)
    h_z = _sparse_entropy(df, constraint.Z, domain=dom, base=base)
    h_xz = _sparse_entropy(df, constraint.X + constraint.Z, domain=dom, base=base)
    h_yz = _sparse_entropy(df, constraint.Y + constraint.Z, domain=dom, base=base)
    h_xyz = _sparse_entropy(df, constraint.all_attrs(), domain=dom, base=base)
    repair_cost = max(0.0, float(h_xz + h_yz - h_z - h_xyz))

    n_splits = 1 << m
    split_costs = np.empty(n_splits, dtype=np.float64)
    for mask in range(n_splits):
        left_free = tuple(free[i] for i in range(m) if not ((mask >> i) & 1))
        right_free = tuple(free[i] for i in range(m) if (mask >> i) & 1)
        l_cols = constraint.X + left_free
        r_cols = constraint.Y + right_free
        h_lz = _sparse_entropy(df, l_cols + constraint.Z, domain=dom, base=base)
        h_rz = _sparse_entropy(df, r_cols + constraint.Z, domain=dom, base=base)
        split_costs[mask] = max(0.0, float(h_lz + h_rz - h_z - h_all))

    best_mask = int(np.argmin(split_costs))
    bestsplit_cost = float(split_costs[best_mask])
    price = max(0.0, bestsplit_cost - repair_cost)

    best_left = tuple(free[i] for i in range(m) if not ((best_mask >> i) & 1))
    best_right = tuple(free[i] for i in range(m) if (best_mask >> i) & 1)
    side = {
        free[i]: ("R" if ((best_mask >> i) & 1) else "L")
        for i in range(m)
    }
    per_attr_delta = {
        free[i]: max(0.0, float(split_costs[best_mask ^ (1 << i)] - bestsplit_cost))
        for i in range(m)
    }

    return BestSplitResult(
        constraint_name=constraint.name,
        X=constraint.X,
        Y=constraint.Y,
        Z=constraint.Z,
        L=constraint.X + best_left,
        R=constraint.Y + best_right,
        side=side,
        repair_cost=repair_cost,
        bestsplit_cost=bestsplit_cost,
        price=price,
        per_attr_delta=per_attr_delta,
    )


class BestSplit:
    """Non-private exact split optimizer computing BestSplit price & per-proxy breakdown."""

    def __init__(self, *, max_free: int = 16, base: float = math.e) -> None:
        if max_free < 0:
            raise ValueError(f"max_free must be >= 0, got {max_free!r}.")
        self.max_free = int(max_free)
        self.base = float(base)

    def fit(
        self,
        data: Dataset | pd.DataFrame,
        domain: Domain | Mapping[str, int],
        constraint: CISpec,
    ) -> BestSplitResult:
        return compute_best_split(
            data,
            domain,
            constraint,
            max_free=self.max_free,
            base=self.base,
        )

    def __call__(
        self,
        data: Dataset | pd.DataFrame,
        domain: Domain | Mapping[str, int],
        constraint: CISpec,
    ) -> BestSplitResult:
        return self.fit(data, domain, constraint)


def bestsplit_waterfall(
    data: Dataset | pd.DataFrame,
    domain: Domain | Mapping[str, int],
    bs: BestSplitResult,
    *,
    base: float = math.e,
) -> dict[str, float]:
    """Decompose BestSplit price into non-negative chain-rule CMI increments per free attr.

    Returns an ordered mapping ``{attr: delta}`` sorted by decreasing solo marginal
    increment (tie-broken lexicographically by attribute name) such that
    ``bs.repair_cost + sum(deltas.values()) == bs.bestsplit_cost``.
    """
    dom = _normalize_domain(domain)
    df = data.df if isinstance(data, Dataset) else data
    if len(df) == 0:
        raise ValueError("Cannot compute bestsplit_waterfall on an empty table.")

    free = tuple(bs.side.keys())
    if not free:
        return {}

    c = CISpec(name=bs.constraint_name, X=bs.X, Y=bs.Y, Z=bs.Z)
    c.validate(dom.attrs)
    expected_free = set(c.free_attrs(dom.attrs))
    if set(free) != expected_free:
        raise ValueError(
            f"BestSplitResult free attributes {sorted(free)} do not match "
            f"domain free attributes {sorted(expected_free)}."
        )

    h_z = _sparse_entropy(df, bs.Z, domain=dom, base=base)

    def _cmi(l_cols: Sequence[str], r_cols: Sequence[str]) -> float:
        h_lz = _sparse_entropy(df, tuple(l_cols) + bs.Z, domain=dom, base=base)
        h_rz = _sparse_entropy(df, tuple(r_cols) + bs.Z, domain=dom, base=base)
        h_lrz = _sparse_entropy(df, tuple(l_cols) + tuple(r_cols) + bs.Z, domain=dom, base=base)
        return max(0.0, float(h_lz + h_rz - h_z - h_lrz))

    solo: dict[str, float] = {}
    for w in free:
        side = bs.side[w]
        if side == "L":
            cmi_w = _cmi(bs.X + (w,), bs.Y)
        elif side == "R":
            cmi_w = _cmi(bs.X, bs.Y + (w,))
        else:
            raise ValueError(f"Invalid side {side!r} for attribute {w!r}; expected 'L' or 'R'.")
        inc = max(0.0, float(cmi_w - bs.repair_cost))
        solo[w] = 0.0 if inc <= 1e-12 else inc

    ordered = sorted(free, key=lambda w: (-solo[w], w))

    cur_l = list(bs.X)
    cur_r = list(bs.Y)
    cur_cmi = float(bs.repair_cost)
    deltas: dict[str, float] = {}
    for w in ordered:
        if bs.side[w] == "L":
            cur_l.append(w)
        else:
            cur_r.append(w)
        new_cmi = _cmi(cur_l, cur_r)
        delta = max(0.0, float(new_cmi - cur_cmi))
        deltas[w] = delta
        if new_cmi > cur_cmi:
            cur_cmi = new_cmi

    return deltas


def _pack_cols_entropy(
    arr: np.ndarray,
    cards: Sequence[int],
    *,
    base: float = math.e,
) -> float:
    """Compute exact unsmoothed empirical entropy H(cols) from an integer matrix (N, C)."""
    if arr.shape[1] == 0:
        return 0.0
    if arr.shape[0] == 0:
        return 0.0
    prod = 1
    can_pack = True
    for card in cards:
        c_int = max(1, int(card))
        if prod > (2**62 - 1) // c_int:
            can_pack = False
            break
        prod *= c_int
    if can_pack:
        keys = np.zeros(arr.shape[0], dtype=np.int64)
        for j, card in enumerate(cards):
            keys = keys * max(1, int(card)) + arr[:, j]
        _, counts = np.unique(keys, return_counts=True)
    else:
        df_tmp = pd.DataFrame(arr)
        counts = df_tmp.groupby(list(range(arr.shape[1])), sort=False).size().to_numpy(dtype=np.float64)
    return entropy_from_probs(counts, base=base)


def bestsplit_permutation_null(
    data: Dataset | pd.DataFrame,
    domain: Domain | Mapping[str, int],
    bs: BestSplitResult,
    *,
    n_perms: int = 30,
    seed: int = 0,
    base: float = math.e,
) -> dict[str, float]:
    """Estimate finite-sample plug-in bias of BestSplit and Repair CMI via within-Z permutations.

    Permuting R (which contains Y) independently within each Z stratum leaves H(Z), H(L,Z),
    H(R,Z), H(X,Z), and H(Y,Z) identically invariant, isolating pure finite-sample bias.
    """
    if n_perms < 1:
        raise ValueError(f"n_perms must be >= 1, got {n_perms!r}.")
    dom = _normalize_domain(domain)
    df = data.df if isinstance(data, Dataset) else data
    if len(df) == 0:
        raise ValueError("Cannot compute permutation null on an empty table.")

    rng = np.random.default_rng(int(seed))
    n = len(df)

    h_z = _sparse_entropy(df, bs.Z, domain=dom, base=base)
    h_lz = _sparse_entropy(df, bs.L + bs.Z, domain=dom, base=base)
    h_rz = _sparse_entropy(df, bs.R + bs.Z, domain=dom, base=base)
    h_xz = _sparse_entropy(df, bs.X + bs.Z, domain=dom, base=base)
    h_yz = _sparse_entropy(df, bs.Y + bs.Z, domain=dom, base=base)

    # Precompute within-Z stratum row index arrays (>1 row only)
    if len(bs.Z) == 0:
        strata: list[np.ndarray] = [np.arange(n, dtype=np.int64)] if n > 1 else []
    else:
        z_tuples = pd.MultiIndex.from_frame(df.loc[:, list(bs.Z)])
        z_codes, _ = pd.factorize(z_tuples, sort=False)
        order = np.argsort(z_codes, kind="mergesort")
        z_sorted = z_codes[order]
        splits = np.flatnonzero(np.diff(z_sorted)) + 1
        strata = [s for s in np.split(order, splits) if s.size > 1]

    # Build integer matrices for (L, Z) + (R) and (X, Z) + (Y)
    all_cols = list(bs.L) + list(bs.Z) + list(bs.R)
    all_cards = [int(dom[c]) for c in all_cols]
    n_lz = len(bs.L) + len(bs.Z)
    mat_all = df.loc[:, all_cols].to_numpy(dtype=np.int64, copy=True)

    r_cols = list(bs.R)
    y_in_r_idx = [r_cols.index(y) for y in bs.Y]
    xz_cols = list(bs.X) + list(bs.Z)
    xyz_cards = [int(dom[c]) for c in xz_cols] + [int(dom[c]) for c in bs.Y]
    mat_xz = df.loc[:, xz_cols].to_numpy(dtype=np.int64, copy=False)
    r_mat = mat_all[:, n_lz:].copy()

    null_bs = np.empty(int(n_perms), dtype=np.float64)
    null_rep = np.empty(int(n_perms), dtype=np.float64)

    for p_idx in range(int(n_perms)):
        perm_idx = np.arange(n, dtype=np.int64)
        for s_idx in strata:
            perm_idx[s_idx] = rng.permutation(s_idx)

        r_perm = r_mat[perm_idx]
        mat_all[:, n_lz:] = r_perm
        h_all_p = _pack_cols_entropy(mat_all, all_cards, base=base)
        null_bs[p_idx] = max(0.0, float(h_lz + h_rz - h_z - h_all_p))

        y_perm = r_perm[:, y_in_r_idx]
        mat_xyz = np.hstack([mat_xz, y_perm])
        h_xyz_p = _pack_cols_entropy(mat_xyz, xyz_cards, base=base)
        null_rep[p_idx] = max(0.0, float(h_xz + h_yz - h_z - h_xyz_p))

    bs_null_mean = float(np.mean(null_bs))
    bs_null_p95 = float(np.percentile(null_bs, 95))
    rep_null_mean = float(np.mean(null_rep))
    bs_deb = max(0.0, float(bs.bestsplit_cost) - bs_null_mean)
    rep_deb = max(0.0, float(bs.repair_cost) - rep_null_mean)
    price_deb = max(0.0, bs_deb - rep_deb)

    return {
        "bestsplit_null_mean": bs_null_mean,
        "bestsplit_null_p95": bs_null_p95,
        "repair_null_mean": rep_null_mean,
        "bestsplit_debiased": bs_deb,
        "repair_debiased": rep_deb,
        "price_debiased": price_deb,
    }


def _canonical_forest_edges(
    attrs: Sequence[str],
    edges: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Validate and canonicalize undirected forest edges, raising ValueError on cycles."""
    attr_index = {a: i for i, a in enumerate(attrs)}
    parent = {a: a for a in attrs}
    rank = {a: 0 for a in attrs}

    def find(v: str) -> str:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    seen: set[tuple[str, str]] = set()
    canon_edges: list[tuple[str, str]] = []
    for u, v in edges:
        us, vs = str(u), str(v)
        if us not in attr_index or vs not in attr_index:
            raise ValueError(f"Unknown attribute in edge ({us!r}, {vs!r}).")
        if us == vs:
            raise ValueError(f"Self-loop edge ({us!r}, {vs!r}) is not allowed.")
        key = (us, vs) if attr_index[us] < attr_index[vs] else (vs, us)
        if key in seen:
            continue
        seen.add(key)
        ru, rv = find(key[0]), find(key[1])
        if ru == rv:
            raise ValueError(f"Edges form a cycle involving ({key[0]!r}, {key[1]!r}).")
        if rank[ru] < rank[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        if rank[ru] == rank[rv]:
            rank[ru] += 1
        canon_edges.append(key)
    return canon_edges


def tree_structural_cost(
    data: Dataset | pd.DataFrame,
    domain: Domain | Mapping[str, int],
    edges: Sequence[tuple[str, str]],
    *,
    base: float = math.e,
) -> float:
    """Compute exact KL(P_real || P_T) in O(n) memory for any forest edge set E."""
    dom = _normalize_domain(domain)
    df = data.df if isinstance(data, Dataset) else data
    if len(df) == 0:
        raise ValueError("Cannot compute tree_structural_cost on an empty table.")

    attrs = list(dom.attrs)
    canon_edges = _canonical_forest_edges(attrs, edges)

    sum_unary_h = sum(
        _sparse_entropy(df, (a,), domain=dom, base=base) for a in attrs
    )
    sum_edge_mi = 0.0
    for u, v in canon_edges:
        joint = empirical_marginal(df, dom, (u, v))
        sum_edge_mi += cmi_from_joint(joint, 1, 1, 0, base=base)
    h_all = _sparse_entropy(df, attrs, domain=dom, base=base)

    kl = float(sum_unary_h - sum_edge_mi - h_all)
    if -1e-9 <= kl < 0.0:
        return 0.0
    if kl < -1e-9:
        raise ValueError(f"Computed negative tree_structural_cost={kl:.12g} (< -1e-9).")
    return kl


def _extract_forest_edges_if_acyclic(
    attrs: Sequence[str],
    cliques: Sequence[tuple[str, ...]],
) -> list[tuple[str, str]] | None:
    """Return forest edges if maximal cliques have size <= 2 and are acyclic, else None."""
    clique_sets = [set(cl) for cl in cliques]
    maximal = [
        cl
        for i, cl in enumerate(cliques)
        if not any(i != j and clique_sets[i] < clique_sets[j] for j in range(len(cliques)))
    ]
    if any(len(cl) > 2 for cl in maximal):
        return None
    two_way = [(cl[0], cl[1]) for cl in maximal if len(cl) == 2]
    try:
        return _canonical_forest_edges(attrs, two_way)
    except ValueError:
        return None


def structural_cost(
    data: Dataset | pd.DataFrame,
    domain: Domain | Mapping[str, int],
    scopes: Sequence[Sequence[str]],
    *,
    iters: int = 1000,
    base: float = math.e,
    max_cells: int = 1_000_000,
) -> float:
    """Compute exact KL(P_real || best model with scopes S)."""
    dom = _normalize_domain(domain)
    df = data.df if isinstance(data, Dataset) else data
    if len(df) == 0:
        raise ValueError("Cannot compute structural_cost on an empty table.")

    attr_index = {a: i for i, a in enumerate(dom.attrs)}
    seen: set[tuple[str, ...]] = set()
    cliques: list[tuple[str, ...]] = []
    for cl in [(a,) for a in dom.attrs] + [tuple(s) for s in scopes]:
        if len(cl) == 0:
            continue
        unknown = [a for a in cl if a not in attr_index]
        if unknown:
            raise ValueError(f"Unknown attribute(s) {unknown} in scope {cl}.")
        canon = tuple(sorted(set(cl), key=attr_index.__getitem__))
        if canon not in seen:
            seen.add(canon)
            cliques.append(canon)

    forest_edges = _extract_forest_edges_if_acyclic(dom.attrs, cliques)
    if forest_edges is not None:
        return tree_structural_cost(df, dom, forest_edges, base=base)

    if dom.size() > max_cells:
        raise ValueError(
            f"Domain size {dom.size()} exceeds max_cells={max_cells} for exact structural_cost."
        )
    ds = data if isinstance(data, Dataset) and data.domain == dom else Dataset(df, dom)

    measurements = [
        LinearMeasurement(
            np.asarray(ds.project(cl).datavector(), dtype=np.float64),
            cl,
            stddev=1.0,
        )
        for cl in cliques
    ]
    est = estimation.mirror_descent(
        dom,
        measurements,
        known_total=float(len(df)),
        iters=int(iters),
        callback_fn=lambda *_: None,
    )
    p_real = empirical_marginal(df, dom, dom.attrs)
    p_model = PGMModel(est, original_domain=dom).marginal(dom.attrs)
    return kl_divergence(p_real, p_model, base=base)


def _model_subset_entropy(
    p_all: np.ndarray,
    attr_index: Mapping[str, int],
    cols: Sequence[str],
    *,
    base: float = math.e,
) -> float:
    """Compute exact Shannon entropy H(cols) from a full joint tensor p_all."""
    if len(cols) == 0:
        return 0.0
    keep = {attr_index[str(c)] for c in cols}
    sum_axes = tuple(i for i in range(p_all.ndim) if i not in keep)
    marg = p_all.sum(axis=sum_axes) if sum_axes else p_all
    return entropy_from_probs(marg, base=base)


def compute_best_split_model(
    model: ProbModel,
    constraint: CISpec,
    *,
    max_free: int = 16,
    base: float = math.e,
    max_cells: int = 1_000_000,
) -> BestSplitResult:
    """Exact population BestSplit decomposition over a ProbModel."""
    dom = _normalize_domain(model.domain)
    if dom.size() > int(max_cells):
        raise ValueError(
            f"Model domain size {dom.size()} exceeds max_cells={max_cells} for exact BestSplit."
        )
    constraint.validate(dom.attrs)
    free = constraint.free_attrs(dom.attrs)
    m = len(free)
    if m > max_free:
        raise ValueError(
            f"BestSplit exhaustive search supports at most max_free={max_free} free attributes, "
            f"got {m}."
        )

    p_all = np.asarray(model.marginal(dom.attrs), dtype=np.float64)
    p_all = p_all / float(p_all.sum())
    attr_index = {a: i for i, a in enumerate(dom.attrs)}

    h_all = entropy_from_probs(p_all, base=base)
    h_z = _model_subset_entropy(p_all, attr_index, constraint.Z, base=base)
    h_xz = _model_subset_entropy(p_all, attr_index, constraint.X + constraint.Z, base=base)
    h_yz = _model_subset_entropy(p_all, attr_index, constraint.Y + constraint.Z, base=base)
    h_xyz = _model_subset_entropy(p_all, attr_index, constraint.all_attrs(), base=base)
    repair_cost = max(0.0, float(h_xz + h_yz - h_z - h_xyz))

    n_splits = 1 << m
    split_costs = np.empty(n_splits, dtype=np.float64)
    for mask in range(n_splits):
        left_free = tuple(free[i] for i in range(m) if not ((mask >> i) & 1))
        right_free = tuple(free[i] for i in range(m) if (mask >> i) & 1)
        l_cols = constraint.X + left_free
        r_cols = constraint.Y + right_free
        h_lz = _model_subset_entropy(p_all, attr_index, l_cols + constraint.Z, base=base)
        h_rz = _model_subset_entropy(p_all, attr_index, r_cols + constraint.Z, base=base)
        split_costs[mask] = max(0.0, float(h_lz + h_rz - h_z - h_all))

    best_mask = int(np.argmin(split_costs))
    bestsplit_cost = float(split_costs[best_mask])
    price = max(0.0, bestsplit_cost - repair_cost)

    best_left = tuple(free[i] for i in range(m) if not ((best_mask >> i) & 1))
    best_right = tuple(free[i] for i in range(m) if (best_mask >> i) & 1)
    side = {
        free[i]: ("R" if ((best_mask >> i) & 1) else "L")
        for i in range(m)
    }
    per_attr_delta = {
        free[i]: max(0.0, float(split_costs[best_mask ^ (1 << i)] - bestsplit_cost))
        for i in range(m)
    }

    return BestSplitResult(
        constraint_name=constraint.name,
        X=constraint.X,
        Y=constraint.Y,
        Z=constraint.Z,
        L=constraint.X + best_left,
        R=constraint.Y + best_right,
        side=side,
        repair_cost=repair_cost,
        bestsplit_cost=bestsplit_cost,
        price=price,
        per_attr_delta=per_attr_delta,
    )


def bestsplit_waterfall_model(
    model: ProbModel,
    bs: BestSplitResult,
    *,
    base: float = math.e,
    max_cells: int = 1_000_000,
) -> dict[str, float]:
    """Exact population chain-rule CMI waterfall decomposition over a ProbModel."""
    dom = _normalize_domain(model.domain)
    if dom.size() > int(max_cells):
        raise ValueError(
            f"Model domain size {dom.size()} exceeds max_cells={max_cells} for exact waterfall."
        )

    free = tuple(bs.side.keys())
    if not free:
        return {}

    c = CISpec(name=bs.constraint_name, X=bs.X, Y=bs.Y, Z=bs.Z)
    c.validate(dom.attrs)
    expected_free = set(c.free_attrs(dom.attrs))
    if set(free) != expected_free:
        raise ValueError(
            f"BestSplitResult free attributes {sorted(free)} do not match "
            f"domain free attributes {sorted(expected_free)}."
        )

    p_all = np.asarray(model.marginal(dom.attrs), dtype=np.float64)
    p_all = p_all / float(p_all.sum())
    attr_index = {a: i for i, a in enumerate(dom.attrs)}
    h_z = _model_subset_entropy(p_all, attr_index, bs.Z, base=base)

    def _cmi(l_cols: Sequence[str], r_cols: Sequence[str]) -> float:
        h_lz = _model_subset_entropy(p_all, attr_index, tuple(l_cols) + bs.Z, base=base)
        h_rz = _model_subset_entropy(p_all, attr_index, tuple(r_cols) + bs.Z, base=base)
        h_lrz = _model_subset_entropy(
            p_all, attr_index, tuple(l_cols) + tuple(r_cols) + bs.Z, base=base
        )
        return max(0.0, float(h_lz + h_rz - h_z - h_lrz))

    solo: dict[str, float] = {}
    for w in free:
        side = bs.side[w]
        if side == "L":
            cmi_w = _cmi(bs.X + (w,), bs.Y)
        elif side == "R":
            cmi_w = _cmi(bs.X, bs.Y + (w,))
        else:
            raise ValueError(f"Invalid side {side!r} for attribute {w!r}; expected 'L' or 'R'.")
        inc = max(0.0, float(cmi_w - bs.repair_cost))
        solo[w] = 0.0 if inc <= 1e-12 else inc

    ordered = sorted(free, key=lambda w: (-solo[w], w))

    cur_l = list(bs.X)
    cur_r = list(bs.Y)
    cur_cmi = float(bs.repair_cost)
    deltas: dict[str, float] = {}
    for w in ordered:
        if bs.side[w] == "L":
            cur_l.append(w)
        else:
            cur_r.append(w)
        new_cmi = _cmi(cur_l, cur_r)
        delta = max(0.0, float(new_cmi - cur_cmi))
        deltas[w] = delta
        if new_cmi > cur_cmi:
            cur_cmi = new_cmi

    return deltas
