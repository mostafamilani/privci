"""Non-private reference tree baselines: ChowLiu, ChowLiuCI, and exact TreeModel."""

from __future__ import annotations

from collections import deque
import itertools
import math
import time
from typing import Any, Mapping, Sequence

from mbi import Dataset, Domain
import numpy as np
import pandas as pd

from privci_j.admission import MultiSepIndex
from privci_j.constraints import CISpec, validate_constraints
from privci_j.ledger import PrivacyLedger
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.models import (
    _normalize_attrs,
    _normalize_domain,
    cmi_from_joint,
    empirical_marginal,
)
from privci_j.seeding import set_global_seed


def pairwise_mi_matrix(
    df: pd.DataFrame,
    domain: Domain | Mapping[str, int],
    *,
    base: float = math.e,
) -> np.ndarray:
    """Compute exact unsmoothed empirical pairwise mutual information matrix I(Xi; Xj)."""
    if len(df) == 0:
        raise ValueError("Cannot compute pairwise MI matrix on an empty table.")
    dom = _normalize_domain(domain)
    attrs = list(dom.attrs)
    d = len(attrs)
    mat = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1, d):
            joint = empirical_marginal(df, dom, (attrs[i], attrs[j]))
            mi = cmi_from_joint(joint, 1, 1, 0, base=base)
            mat[i, j] = mi
            mat[j, i] = mi
    return mat


def _multiply_factors(
    factors: list[tuple[tuple[str, ...], np.ndarray]],
    target_scope: tuple[str, ...] | None = None,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Multiply discrete factors over their union scope using broadcasting."""
    if not factors:
        return (), np.array(1.0, dtype=np.float64)

    if target_scope is None:
        ordered: list[str] = []
        seen: set[str] = set()
        for scope, _ in factors:
            for attr in scope:
                if attr not in seen:
                    seen.add(attr)
                    ordered.append(attr)
        out_scope = tuple(ordered)
    else:
        out_scope = target_scope

    if len(out_scope) == 0:
        prod = 1.0
        for _, arr in factors:
            prod *= float(arr)
        return (), np.array(prod, dtype=np.float64)

    pos = {attr: i for i, attr in enumerate(out_scope)}
    result: np.ndarray | None = None
    ndim = len(out_scope)

    for scope, arr in factors:
        if len(scope) == 0:
            val = float(arr)
            result = np.array(val, dtype=np.float64) if result is None else result * val
            continue
        perm = sorted(range(len(scope)), key=lambda k: pos[scope[k]])
        arr_t = np.transpose(arr, perm) if perm != list(range(len(scope))) else arr
        sorted_scope = [scope[k] for k in perm]
        shape = [1] * ndim
        for attr, size in zip(sorted_scope, arr_t.shape):
            shape[pos[attr]] = size
        reshaped = arr_t.reshape(shape)
        result = reshaped.copy() if result is None else result * reshaped

    assert result is not None
    return out_scope, result


class TreeModel:
    """Exact closed-form forest graphical model implementing ProbModel."""

    def __init__(
        self,
        domain: Domain | Mapping[str, int],
        edges: Sequence[tuple[str, str]],
        root_probs: Mapping[str, np.ndarray],
        cond_probs: Mapping[str, np.ndarray],
    ) -> None:
        self._domain = _normalize_domain(domain)
        attrs = list(self._domain.attrs)
        attr_index = {a: i for i, a in enumerate(attrs)}

        adj: dict[str, list[str]] = {a: [] for a in attrs}
        norm_edges: list[tuple[str, str]] = []
        seen_edges: set[tuple[str, str]] = set()
        for u, v in edges:
            u_s, v_s = str(u), str(v)
            if u_s not in attr_index or v_s not in attr_index:
                raise ValueError(f"Edge ({u_s!r}, {v_s!r}) references unknown attribute.")
            if u_s == v_s:
                raise ValueError(f"Self-loop edge ({u_s!r}, {v_s!r}) is not allowed.")
            key = (u_s, v_s) if attr_index[u_s] < attr_index[v_s] else (v_s, u_s)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            norm_edges.append(key)
            adj[u_s].append(v_s)
            adj[v_s].append(u_s)

        for a in attrs:
            adj[a].sort(key=attr_index.__getitem__)

        self._edges = tuple(norm_edges)
        self._parent: dict[str, str | None] = {}
        self._children: dict[str, list[str]] = {a: [] for a in attrs}
        self._components: list[tuple[str, tuple[str, ...]]] = []

        visited: set[str] = set()
        for start in attrs:
            if start in visited:
                continue
            order: list[str] = []
            queue: deque[str] = deque([start])
            visited.add(start)
            self._parent[start] = None
            while queue:
                u = queue.popleft()
                order.append(u)
                for v in adj[u]:
                    if v == self._parent[u]:
                        continue
                    if v in visited:
                        raise ValueError(f"Edges form a cycle involving {u!r} and {v!r}.")
                    visited.add(v)
                    self._parent[v] = u
                    self._children[u].append(v)
                    queue.append(v)
            self._components.append((start, tuple(order)))

        self._root_probs: dict[str, np.ndarray] = {}
        self._cond_probs: dict[str, np.ndarray] = {}
        for root, order in self._components:
            if root not in root_probs:
                raise ValueError(f"Missing root marginal for '{root}'.")
            rp = np.asarray(root_probs[root], dtype=np.float64)
            if rp.shape != (self._domain[root],):
                raise ValueError(f"Root marginal shape mismatch for '{root}'.")
            self._root_probs[root] = rp / float(rp.sum())

            for node in order[1:]:
                p = self._parent[node]
                assert p is not None
                if node not in cond_probs:
                    raise ValueError(f"Missing conditional P({node} | {p}).")
                cp = np.asarray(cond_probs[node], dtype=np.float64)
                expected = (self._domain[p], self._domain[node])
                if cp.shape != expected:
                    raise ValueError(
                        f"Conditional shape {cp.shape} != {expected} for '{node}'."
                    )
                self._cond_probs[node] = cp

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        domain: Domain | Mapping[str, int],
        edges: Sequence[tuple[str, str]],
    ) -> "TreeModel":
        """Fit exact closed-form 1-way and 2-way conditionals from an integer DataFrame."""
        if len(df) == 0:
            raise ValueError("Cannot build TreeModel from an empty DataFrame.")
        dom = _normalize_domain(domain)
        attrs = list(dom.attrs)
        attr_index = {a: i for i, a in enumerate(attrs)}

        adj: dict[str, list[str]] = {a: [] for a in attrs}
        for u, v in edges:
            u_s, v_s = str(u), str(v)
            adj[u_s].append(v_s)
            adj[v_s].append(u_s)
        for a in attrs:
            adj[a].sort(key=attr_index.__getitem__)

        root_probs: dict[str, np.ndarray] = {}
        cond_probs: dict[str, np.ndarray] = {}
        visited: set[str] = set()
        for start in attrs:
            if start in visited:
                continue
            root_probs[start] = empirical_marginal(df, dom, (start,))
            queue: deque[tuple[str, str | None]] = deque([(start, None)])
            visited.add(start)
            while queue:
                u, p = queue.popleft()
                for v in adj[u]:
                    if v == p:
                        continue
                    if v in visited:
                        raise ValueError(f"Edges form a cycle involving {u!r} and {v!r}.")
                    visited.add(v)
                    joint = empirical_marginal(df, dom, (u, v))
                    row_sums = joint.sum(axis=1, keepdims=True)
                    uniform = np.full(joint.shape, 1.0 / float(dom[v]), dtype=np.float64)
                    cond = np.where(
                        row_sums > 0.0,
                        joint / np.where(row_sums > 0.0, row_sums, 1.0),
                        uniform,
                    )
                    cond_probs[v] = cond
                    queue.append((v, u))

        return cls(dom, edges, root_probs, cond_probs)

    @property
    def domain(self) -> Domain:
        return self._domain

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        return self._edges

    def marginal(self, attrs: Sequence[str]) -> np.ndarray:
        """Compute exact normalized marginal over attrs via tree leaf pruning + elimination."""
        attrs_t = _normalize_attrs(attrs, self._domain)
        if len(attrs_t) == 0:
            return np.array(1.0, dtype=np.float64)

        query_set = set(attrs_t)
        comp_marginals: list[tuple[tuple[str, ...], np.ndarray]] = []

        for root, order in self._components:
            comp_query = [a for a in order if a in query_set]
            if not comp_query:
                continue

            # Prune non-query leaves iteratively (their conditionals sum to 1).
            active = set(order)
            child_count = {u: len(self._children[u]) for u in order}
            prune_q: deque[str] = deque(
                u for u in order if child_count[u] == 0 and u not in query_set
            )
            while prune_q:
                leaf = prune_q.popleft()
                active.remove(leaf)
                p = self._parent[leaf]
                if p is not None and p in active:
                    child_count[p] -= 1
                    if child_count[p] == 0 and p not in query_set:
                        prune_q.append(p)

            active_order = [u for u in order if u in active]
            factors: list[tuple[tuple[str, ...], np.ndarray]] = [
                ((root,), self._root_probs[root])
            ]
            for node in active_order[1:]:
                p = self._parent[node]
                assert p is not None
                factors.append(((p, node), self._cond_probs[node]))

            # Eliminate non-query nodes in reverse BFS order.
            for elim in reversed(active_order):
                if elim in query_set:
                    continue
                touching = [f for f in factors if elim in f[0]]
                other = [f for f in factors if elim not in f[0]]
                if touching:
                    merged_scope, merged_arr = _multiply_factors(touching)
                    axis = merged_scope.index(elim)
                    reduced_arr = merged_arr.sum(axis=axis)
                    reduced_scope = tuple(a for a in merged_scope if a != elim)
                    if reduced_scope:
                        other.append((reduced_scope, reduced_arr))
                factors = other

            comp_scope, comp_arr = _multiply_factors(factors, tuple(comp_query))
            comp_marginals.append((comp_scope, comp_arr))

        full_scope, full_arr = _multiply_factors(comp_marginals, attrs_t)
        assert full_scope == attrs_t
        total = float(full_arr.sum())
        return full_arr / total

    def sample(self, n: int, *, rng: np.random.Generator | None = None) -> pd.DataFrame:
        """Draw n exact ancestral samples from the forest model."""
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        gen = rng if rng is not None else np.random.default_rng()
        cols: dict[str, np.ndarray] = {}

        for root, order in self._components:
            rp = self._root_probs[root]
            cols[root] = gen.choice(rp.size, size=int(n), replace=True, p=rp)
            for node in order[1:]:
                p = self._parent[node]
                assert p is not None
                cp = self._cond_probs[node]
                p_vals = cols[p]
                out = np.empty(int(n), dtype=np.int64)
                k_node = cp.shape[1]
                for p_state in range(cp.shape[0]):
                    mask = p_vals == p_state
                    cnt = int(np.sum(mask))
                    if cnt > 0:
                        probs = cp[p_state]
                        probs = probs / float(probs.sum())
                        out[mask] = gen.choice(k_node, size=cnt, replace=True, p=probs)
                cols[node] = out

        return pd.DataFrame({attr: cols[attr] for attr in self._domain.attrs})


def _kruskal_max_spanning_forest(
    attrs: Sequence[str],
    sorted_edges: Sequence[tuple[float, int, int]],
    *,
    forbidden_fn: Any = None,
    max_edges: int | None = None,
) -> tuple[list[tuple[str, str]], float]:
    """Deterministic Kruskal max-weight forest over sorted (-mi, i, j) tuples."""
    d = len(attrs)
    parent = list(range(d))
    rank = [0] * d

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chosen: list[tuple[str, str]] = []
    mi_sum = 0.0
    limit = (d - 1) if max_edges is None else max_edges

    for mi, i, j in sorted_edges:
        if forbidden_fn is not None and forbidden_fn(i, j):
            continue
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        if rank[ri] < rank[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        if rank[ri] == rank[rj]:
            rank[ri] += 1
        chosen.append((attrs[i], attrs[j]))
        mi_sum += mi
        if len(chosen) >= limit:
            break

    return chosen, float(mi_sum)


class ChowLiu(Synthesizer):
    """Non-private exact Chow-Liu maximum mutual-information spanning tree baseline."""

    name: str = "chow_liu"

    def __init__(self, *, base: float = math.e) -> None:
        self.base = float(base)

    def _select_edges(
        self,
        attrs: list[str],
        mi_mat: np.ndarray,
        constraints: Sequence[CISpec],
    ) -> tuple[list[tuple[str, str]], float, str, dict[str, dict[str, str]]]:
        d = len(attrs)
        sorted_edges = sorted(
            ((float(mi_mat[i, j]), i, j) for i in range(d) for j in range(i + 1, d)),
            key=lambda item: (-item[0], item[1], item[2]),
        )
        edges, mi_sum = _kruskal_max_spanning_forest(attrs, sorted_edges)
        return edges, mi_sum, "exact", {}

    def fit(
        self,
        data: Dataset,
        domain: Domain,
        constraints: Sequence[CISpec],
        rho: float,
        seed: int,
    ) -> FitResult:
        t_start = time.perf_counter()
        dom = _normalize_domain(domain)
        df = data.df if isinstance(data, Dataset) else data
        if len(df) == 0:
            raise ValueError("Cannot fit ChowLiu on an empty DataFrame.")

        attrs = list(dom.attrs)
        validate_constraints(constraints, attrs)
        seed_state = set_global_seed(seed)

        ledger = PrivacyLedger(0.0)
        ledger.record_post_processing(f"{self.name}_non_private")

        t_mi = time.perf_counter()
        mi_mat = pairwise_mi_matrix(df, dom, base=self.base)
        mi_time = time.perf_counter() - t_mi

        t_sel = time.perf_counter()
        edges, mi_sum, solver_mode, side_assignments = self._select_edges(
            attrs, mi_mat, constraints
        )
        sel_time = time.perf_counter() - t_sel

        t_fit = time.perf_counter()
        model = TreeModel.from_dataframe(df, dom, edges)
        fit_time = time.perf_counter() - t_fit

        sample_rng = np.random.default_rng(int(seed_state.np_rng.integers(0, 2**63 - 1)))

        def _sample(n: int) -> pd.DataFrame:
            return model.sample(n, rng=sample_rng)

        scopes = [(a,) for a in attrs] + list(edges)
        first_side = next(iter(side_assignments.values()), {})
        timings = {
            "mi": float(mi_time),
            "select": float(sel_time),
            "fit": float(fit_time),
            "total": float(time.perf_counter() - t_start),
        }
        structure: dict[str, Any] = {
            "edges": [list(e) for e in edges],
            "scopes": [list(cl) for cl in scopes],
            "mi_sum": float(mi_sum),
            "solver_mode": solver_mode,
            "side": first_side,
            "side_assignments": side_assignments,
        }

        return FitResult(
            model=model,
            sample_fn=_sample,
            structure=structure,
            ledger=ledger,
            timings=timings,
        )


class ChowLiuCI(ChowLiu):
    """Non-private exact (single-CI, |W|<=16) or greedy (multi-CI) CI-constrained Chow-Liu forest."""

    name: str = "chow_liu_ci"

    def __init__(self, *, max_exact_free: int = 16, base: float = math.e) -> None:
        if max_exact_free < 0:
            raise ValueError(f"max_exact_free must be >= 0, got {max_exact_free!r}.")
        super().__init__(base=base)
        self.max_exact_free = int(max_exact_free)

    def _select_edges(
        self,
        attrs: list[str],
        mi_mat: np.ndarray,
        constraints: Sequence[CISpec],
    ) -> tuple[list[tuple[str, str]], float, str, dict[str, dict[str, str]]]:
        if not constraints:
            return super()._select_edges(attrs, mi_mat, constraints)

        d = len(attrs)
        sorted_edges = sorted(
            ((float(mi_mat[i, j]), i, j) for i in range(d) for j in range(i + 1, d)),
            key=lambda item: (-item[0], item[1], item[2]),
        )

        if len(constraints) == 1:
            c = constraints[0]
            free = c.free_attrs(attrs)
            if len(free) <= self.max_exact_free:
                attr_idx = {a: i for i, a in enumerate(attrs)}
                # side_arr[idx]: 0 = L (X side), 1 = R (Y side), -1 = Z (separator)
                base_side = [-1] * d
                for x in c.X:
                    base_side[attr_idx[x]] = 0
                for y in c.Y:
                    base_side[attr_idx[y]] = 1
                free_idx = [attr_idx[w] for w in free]
                m = len(free_idx)
                max_edges = (d - 2) if len(c.Z) == 0 else (d - 1)

                best_edges: list[tuple[str, str]] = []
                best_mi = -1.0

                for mask in range(1 << m):
                    side_arr = base_side.copy()
                    for bit, idx in enumerate(free_idx):
                        side_arr[idx] = (mask >> bit) & 1

                    def _crosses(i: int, j: int, s: list[int] = side_arr) -> bool:
                        si, sj = s[i], s[j]
                        return si != -1 and sj != -1 and si != sj

                    edges, mi_sum = _kruskal_max_spanning_forest(
                        attrs,
                        sorted_edges,
                        forbidden_fn=_crosses,
                        max_edges=max_edges,
                    )
                    if mi_sum > best_mi:
                        best_mi = mi_sum
                        best_edges = edges

                sep = MultiSepIndex(attrs, constraints)
                for a in attrs:
                    sep.commit((a,))
                for u, v in best_edges:
                    sep.commit((u, v))
                return best_edges, float(best_mi), "exact_split_mst", sep.side_assignments()

        # Greedy fallback for multiple constraints or |W| > max_exact_free
        sep = MultiSepIndex(attrs, constraints)
        for a in attrs:
            sep.commit((a,))

        parent = list(range(d))
        rank = [0] * d

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        chosen: list[tuple[str, str]] = []
        mi_sum = 0.0
        for mi, i, j in sorted_edges:
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            edge = (attrs[i], attrs[j])
            if not sep.admits(edge):
                continue
            sep.commit(edge)
            if rank[ri] < rank[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            if rank[ri] == rank[rj]:
                rank[ri] += 1
            chosen.append(edge)
            mi_sum += mi
            if len(chosen) >= d - 1:
                break

        return chosen, float(mi_sum), "greedy", sep.side_assignments()
