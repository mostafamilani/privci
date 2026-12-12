"""Model wrappers and exact/empirical probability & CMI helpers (in nats by default)."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from mbi import Dataset, Domain, junction_tree
import numpy as np
import pandas as pd

from privci_j.constraints import CISpec


@runtime_checkable
class ProbModel(Protocol):
    """Protocol for probabilistic models exposing exact normalized marginals."""

    @property
    def domain(self) -> Domain: ...

    def marginal(self, attrs: Sequence[str]) -> np.ndarray: ...


def _normalize_domain(dom: Any) -> Domain:
    """Coerce an mbi/vendored Domain or {attr: size} mapping into an mbi.Domain."""
    if isinstance(dom, Domain):
        return dom
    if isinstance(dom, Mapping):
        return Domain(list(dom.keys()), [int(v) for v in dom.values()])
    if hasattr(dom, "attrs") and hasattr(dom, "shape"):
        return Domain(list(dom.attrs), [int(v) for v in dom.shape])
    raise TypeError(f"Cannot convert {type(dom)!r} to mbi.Domain.")


def _normalize_attrs(attrs: str | Sequence[str], domain: Domain) -> tuple[str, ...]:
    if isinstance(attrs, str):
        attrs_t = (attrs,)
    else:
        attrs_t = tuple(str(a) for a in attrs)
    if len(attrs_t) != len(set(attrs_t)):
        raise ValueError(f"Duplicate attributes in query {attrs_t}.")
    missing = [a for a in attrs_t if a not in domain]
    if missing:
        raise ValueError(f"Unknown attribute(s) {missing} not in domain {domain.attrs}.")
    return attrs_t


class PGMModel:
    """ProbModel wrapper for mbi 1.0.0 MarkovRandomField and vendored GraphicalModel."""

    def __init__(
        self,
        est: Any,
        original_domain: Domain | Mapping[str, int] | None = None,
        supports: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        if not hasattr(est, "project") or not hasattr(est, "domain"):
            raise TypeError(f"est must expose .project() and .domain, got {type(est)!r}.")
        self.est = est
        self._domain = _normalize_domain(
            original_domain if original_domain is not None else est.domain
        )
        if supports is not None:
            self._supports: dict[str, np.ndarray] | None = {
                str(k): np.asarray(v, dtype=bool) for k, v in supports.items()
            }
            for col, sup in self._supports.items():
                if col not in self._domain:
                    raise ValueError(f"Support column {col!r} not in domain.")
                if sup.ndim != 1 or sup.size != self._domain[col]:
                    raise ValueError(
                        f"Support mask for {col!r} has length {sup.size}, "
                        f"expected {self._domain[col]}."
                    )
        else:
            self._supports = None

    @property
    def domain(self) -> Domain:
        return self._domain

    def _decompress_marginal(self, arr: np.ndarray, attrs: tuple[str, ...]) -> np.ndarray:
        if self._supports is None:
            return arr
        out = arr
        for ax, col in enumerate(attrs):
            sup = self._supports.get(col)
            if sup is None or sup.all():
                continue
            kept_idx = np.where(sup)[0]
            tail_idx = np.where(~sup)[0]
            size_kept = int(kept_idx.size)
            expected_comp_size = size_kept + 1
            if out.shape[ax] != expected_comp_size:
                raise ValueError(
                    f"Compressed marginal axis {ax} ('{col}') has size {out.shape[ax]}, "
                    f"expected {expected_comp_size}."
                )
            new_shape = list(out.shape)
            new_shape[ax] = int(sup.size)
            expanded = np.zeros(new_shape, dtype=np.float64)

            if size_kept > 0:
                dst_kept = [slice(None)] * out.ndim
                src_kept = [slice(None)] * out.ndim
                dst_kept[ax] = kept_idx
                src_kept[ax] = slice(0, size_kept)
                expanded[tuple(dst_kept)] = out[tuple(src_kept)]

            if tail_idx.size > 0:
                src_other = [slice(None)] * out.ndim
                src_other[ax] = slice(size_kept, size_kept + 1)
                other_mass = out[tuple(src_other)] / float(tail_idx.size)
                dst_tail = [slice(None)] * out.ndim
                dst_tail[ax] = tail_idx
                expanded[tuple(dst_tail)] = other_mass

            out = expanded
        return out

    def marginal(self, attrs: Sequence[str]) -> np.ndarray:
        attrs_t = _normalize_attrs(attrs, self._domain)
        if len(attrs_t) == 0:
            return np.array(1.0, dtype=np.float64)

        # Always pass a tuple so both mbi 1.0.0 and vendored GraphicalModel accept it.
        factor = self.est.project(attrs_t)
        arr = np.asarray(factor.datavector(flatten=False), dtype=np.float64)
        arr = np.clip(arr, 0.0, None)
        total = float(arr.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"Model marginal over {attrs_t} has non-positive sum {total!r}.")
        arr = arr / total
        arr = self._decompress_marginal(arr, attrs_t)

        expected_shape = tuple(self._domain[a] for a in attrs_t)
        if arr.shape != expected_shape:
            raise ValueError(
                f"Marginal shape {arr.shape} does not match expected {expected_shape}."
            )
        arr = arr / float(arr.sum())
        return arr

    def sample(
        self,
        n: int,
        *,
        method: str = "sample",
        undo_compress_fn: Callable[[Any], Any] | None = None,
        rng: np.random.Generator | None = None,
    ) -> pd.DataFrame:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        if method != "sample":
            raise ValueError(
                f"PGMModel.sample only supports exact multinomial method='sample', got {method!r}."
            )

        est_dom = _normalize_domain(self.est.domain)
        raw_cliques = getattr(self.est, "cliques", None)
        est_cliques = (
            [tuple(str(a) for a in cl) for cl in raw_cliques]
            if raw_cliques is not None
            else [tuple(est_dom.attrs)]
        )

        jtree, elimination_order = junction_tree.make_junction_tree(est_dom, est_cliques)
        jt_cliques = [set(cl) for cl in junction_tree.maximal_cliques(jtree)]
        order = list(elimination_order[::-1])

        n_int = int(n)
        used: set[str] = set()
        cols_data: dict[str, np.ndarray] = {}
        max_u = float(np.nextafter(1.0, 0.0))
        max_chunk_elems = 4_000_000

        for col in order:
            proj = tuple(
                sorted(used.intersection(set().union(*(cl for cl in jt_cliques if col in cl))))
            )
            used.add(col)
            k_col = int(est_dom[col])
            marg = np.asarray(
                self.est.project(proj + (col,)).datavector(flatten=False),
                dtype=np.float64,
            )
            u = rng.random(n_int) if rng is not None else np.random.random(n_int)
            u = np.minimum(u, max_u)

            if len(proj) == 0:
                p = np.where(np.isfinite(marg), np.clip(marg, 0.0, None), 0.0).reshape(k_col)
                s = float(p.sum())
                probs = (
                    np.full(k_col, 1.0 / float(k_col), dtype=np.float64)
                    if s <= 0.0
                    else (p / s)
                )
                cdf = np.cumsum(probs, dtype=np.float64)
                cdf /= cdf[-1]
                if n_int * k_col <= max_chunk_elems:
                    cols_data[col] = np.argmax(u[:, None] < cdf[None, :], axis=1).astype(np.int64)
                else:
                    chunk = max(1, max_chunk_elems // max(1, k_col))
                    out_col = np.empty(n_int, dtype=np.int64)
                    for start in range(0, n_int, chunk):
                        end = min(n_int, start + chunk)
                        out_col[start:end] = np.argmax(
                            u[start:end, None] < cdf[None, :], axis=1
                        )
                    cols_data[col] = out_col
            else:
                proj_dims = tuple(int(est_dom[p]) for p in proj)
                marg_2d = marg.reshape(-1, k_col)
                flat_proj = np.ravel_multi_index([cols_data[p] for p in proj], dims=proj_dims)
                uniq_flat, inv = np.unique(flat_proj, return_inverse=True)

                sub = marg_2d[uniq_flat]
                sub = np.where(np.isfinite(sub), np.clip(sub, 0.0, None), 0.0)
                row_sums = sub.sum(axis=1, keepdims=True)
                bad = row_sums <= 0.0
                probs = np.where(
                    bad,
                    1.0 / float(k_col),
                    sub / np.where(bad, 1.0, row_sums),
                )
                cdf = np.cumsum(probs, axis=1, dtype=np.float64)
                cdf /= cdf[:, [-1]]

                if n_int * k_col <= max_chunk_elems:
                    cols_data[col] = np.argmax(u[:, None] < cdf[inv], axis=1).astype(np.int64)
                else:
                    chunk = max(1, max_chunk_elems // max(1, k_col))
                    out_col = np.empty(n_int, dtype=np.int64)
                    for start in range(0, n_int, chunk):
                        end = min(n_int, start + chunk)
                        out_col[start:end] = np.argmax(
                            u[start:end, None] < cdf[inv[start:end]], axis=1
                        )
                    cols_data[col] = out_col

        df = pd.DataFrame({c: cols_data[c] for c in est_dom.attrs})

        if undo_compress_fn is not None:
            synth = undo_compress_fn(Dataset(df, est_dom))
            df = synth.df.copy()
        elif self._supports is not None:
            for col, sup in self._supports.items():
                if col not in df.columns or sup.all():
                    continue
                kept_idx = np.where(sup)[0]
                tail_idx = np.where(~sup)[0]
                other_code = int(kept_idx.size)
                vals = df[col].to_numpy(dtype=np.int64, copy=True)
                mask_other = vals == other_code
                if mask_other.any() and tail_idx.size > 0:
                    if rng is not None:
                        vals[mask_other] = rng.choice(tail_idx, size=int(mask_other.sum()))
                    else:
                        vals[mask_other] = np.random.choice(tail_idx, size=int(mask_other.sum()))
                vals[~mask_other] = kept_idx[vals[~mask_other]]
                df[col] = vals

        return df.loc[:, list(self._domain.attrs)].reset_index(drop=True)


class ArrayModel:
    """Exact discrete joint distribution backed by an explicit probability tensor."""

    def __init__(self, domain: Domain | Mapping[str, int], probs: np.ndarray) -> None:
        self._domain = _normalize_domain(domain)
        arr = np.asarray(probs, dtype=np.float64)
        if arr.shape != self._domain.shape:
            raise ValueError(f"probs shape {arr.shape} != domain shape {self._domain.shape}.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("probs must be finite and non-negative.")
        total = float(arr.sum())
        if total <= 0.0:
            raise ValueError("probs must have positive sum.")
        self._probs: np.ndarray = arr / total

    @property
    def domain(self) -> Domain:
        return self._domain

    def marginal(self, attrs: Sequence[str]) -> np.ndarray:
        attrs_t = _normalize_attrs(attrs, self._domain)
        if len(attrs_t) == 0:
            return np.array(1.0, dtype=np.float64)
        keep_set = set(attrs_t)
        sum_axes = tuple(i for i, a in enumerate(self._domain.attrs) if a not in keep_set)
        reduced = self._probs.sum(axis=sum_axes) if sum_axes else self._probs
        remaining = [a for a in self._domain.attrs if a in keep_set]
        perm = [remaining.index(a) for a in attrs_t]
        out = np.transpose(reduced, perm).copy()
        return out / float(out.sum())

    def sample(self, n: int, *, rng: np.random.Generator | None = None) -> pd.DataFrame:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        flat = self._probs.ravel()
        flat = flat / flat.sum()
        if rng is not None:
            idx = rng.choice(flat.size, size=int(n), replace=True, p=flat)
        else:
            idx = np.random.choice(flat.size, size=int(n), replace=True, p=flat)
        coords = np.unravel_index(idx, self._domain.shape)
        data = {attr: coords[i] for i, attr in enumerate(self._domain.attrs)}
        return pd.DataFrame(data)


def _multiply_factors_np(
    factors: Sequence[tuple[tuple[str, ...], np.ndarray]],
    target_scope: tuple[str, ...] | None = None,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Multiply discrete numpy factors over their union (or target) scope."""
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
        out_scope = tuple(target_scope)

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


class BNModel:
    """Exact discrete Bayesian-network ProbModel with variable-elimination marginals and ancestral sampling."""

    def __init__(
        self,
        domain: Domain | Mapping[str, int],
        parents: Mapping[str, Sequence[str]],
        cpts: Mapping[str, np.ndarray],
        *,
        order: Sequence[str] | None = None,
    ) -> None:
        self._domain = _normalize_domain(domain)
        attrs = tuple(self._domain.attrs)
        attr_set = set(attrs)
        attr_index = {a: i for i, a in enumerate(attrs)}

        extra_p = [k for k in parents if str(k) not in attr_set]
        if extra_p:
            raise ValueError(f"Unknown attribute(s) in parents: {extra_p}.")
        extra_c = [k for k in cpts if str(k) not in attr_set]
        if extra_c:
            raise ValueError(f"Unknown attribute(s) in cpts: {extra_c}.")
        missing_p = [a for a in attrs if a not in parents]
        if missing_p:
            raise ValueError(f"Missing parent entry for attribute(s): {missing_p}.")
        missing_c = [a for a in attrs if a not in cpts]
        if missing_c:
            raise ValueError(f"Missing CPT entry for attribute(s): {missing_c}.")

        norm_parents: dict[str, tuple[str, ...]] = {}
        children: dict[str, list[str]] = {a: [] for a in attrs}
        indeg: dict[str, int] = {}
        for a in attrs:
            raw_pa = parents[a]
            if isinstance(raw_pa, (str, bytes)):
                raise TypeError(f"parents[{a!r}] must be a sequence of attribute names.")
            pa_t = tuple(str(p) for p in raw_pa)
            if len(pa_t) != len(set(pa_t)):
                raise ValueError(f"Duplicate parents for '{a}': {pa_t}.")
            if a in pa_t:
                raise ValueError(f"Self-loop parent on '{a}' is not allowed.")
            unknown_pa = [p for p in pa_t if p not in attr_set]
            if unknown_pa:
                raise ValueError(f"Unknown parent(s) {unknown_pa} for '{a}'.")
            norm_parents[a] = pa_t
            indeg[a] = len(pa_t)
            for p in pa_t:
                children[p].append(a)

        # Verify DAG acyclicity and resolve deterministic topological order
        if order is not None:
            order_t = tuple(str(a) for a in order)
            if len(order_t) != len(attrs) or set(order_t) != attr_set:
                raise ValueError(
                    f"order must be a permutation of domain attrs {attrs}, got {order_t}."
                )
            pos = {a: i for i, a in enumerate(order_t)}
            for a in attrs:
                for p in norm_parents[a]:
                    if pos[p] >= pos[a]:
                        raise ValueError(
                            f"Invalid topological order: parent '{p}' does not precede '{a}'."
                        )
            topo_order = order_t
        else:
            indeg_work = dict(indeg)
            ready = sorted([a for a in attrs if indeg_work[a] == 0], key=attr_index.__getitem__)
            q = deque(ready)
            topo_list: list[str] = []
            while q:
                u = q.popleft()
                topo_list.append(u)
                newly_ready: list[str] = []
                for v in children[u]:
                    indeg_work[v] -= 1
                    if indeg_work[v] == 0:
                        newly_ready.append(v)
                if newly_ready:
                    merged = sorted(list(q) + newly_ready, key=attr_index.__getitem__)
                    q = deque(merged)
            if len(topo_list) != len(attrs):
                raise ValueError("Parent graph contains a cycle and is not a DAG.")
            topo_order = tuple(topo_list)

        norm_cpts: dict[str, np.ndarray] = {}
        for a in attrs:
            pa = norm_parents[a]
            expected_shape = tuple(int(self._domain[p]) for p in pa) + (int(self._domain[a]),)
            arr = np.asarray(cpts[a], dtype=np.float64)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"CPT for '{a}' has shape {arr.shape}, expected {expected_shape}."
                )
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                raise ValueError(f"CPT for '{a}' must be finite and non-negative.")
            row_sums = arr.sum(axis=-1, keepdims=True)
            if np.any(row_sums <= 0.0):
                raise ValueError(f"CPT for '{a}' has parent slice with non-positive probability sum.")
            norm_cpts[a] = (arr / row_sums).copy()

        self._parents: dict[str, tuple[str, ...]] = norm_parents
        self._order: tuple[str, ...] = topo_order
        self._cpts: dict[str, np.ndarray] = norm_cpts

    @property
    def domain(self) -> Domain:
        return self._domain

    @property
    def order(self) -> tuple[str, ...]:
        return self._order

    @property
    def parents(self) -> dict[str, tuple[str, ...]]:
        return dict(self._parents)

    def cpt(self, attr: str) -> np.ndarray:
        """Return a copy of the normalized CPT P(attr | parents[attr])."""
        return self._cpts[str(attr)].copy()

    def marginal(self, attrs: Sequence[str]) -> np.ndarray:
        """Compute exact normalized marginal over attrs via barren pruning and variable elimination."""
        attrs_t = _normalize_attrs(attrs, self._domain)
        if len(attrs_t) == 0:
            return np.array(1.0, dtype=np.float64)

        query_set = set(attrs_t)
        # Prune barren nodes: retain only ancestors of queried attributes.
        ancestors: set[str] = set(attrs_t)
        bfs: deque[str] = deque(attrs_t)
        while bfs:
            node = bfs.popleft()
            for p in self._parents[node]:
                if p not in ancestors:
                    ancestors.add(p)
                    bfs.append(p)

        all_factors: list[tuple[tuple[str, ...], np.ndarray]] = [
            (self._parents[v] + (v,), self._cpts[v])
            for v in self._order
            if v in ancestors
        ]

        # Partition factors into connected components over shared attributes.
        adj_vars: dict[str, set[str]] = {v: set() for v in ancestors}
        for scope, _ in all_factors:
            for i, u in enumerate(scope):
                for v in scope[i + 1 :]:
                    adj_vars[u].add(v)
                    adj_vars[v].add(u)

        visited: set[str] = set()
        attr_index = {a: i for i, a in enumerate(self._domain.attrs)}
        comp_marginals: list[tuple[tuple[str, ...], np.ndarray]] = []

        for q_start in attrs_t:
            if q_start in visited:
                continue
            comp_vars: set[str] = set()
            comp_q: deque[str] = deque([q_start])
            visited.add(q_start)
            while comp_q:
                u = comp_q.popleft()
                comp_vars.add(u)
                for v in adj_vars[u]:
                    if v not in visited:
                        visited.add(v)
                        comp_q.append(v)

            comp_query = tuple(a for a in attrs_t if a in comp_vars)
            factors = [f for f in all_factors if f[0][0] in comp_vars]
            to_elim = set(comp_vars) - query_set

            while to_elim:
                # Greedy min-induced-factor-size elimination order.
                best_var: str | None = None
                best_key: tuple[int, int] | None = None
                for cand in to_elim:
                    union_vars: set[str] = set()
                    for scope, _ in factors:
                        if cand in scope:
                            union_vars.update(scope)
                    induced_size = 1
                    for u in union_vars:
                        if u != cand:
                            induced_size *= int(self._domain[u])
                    key = (induced_size, attr_index[cand])
                    if best_key is None or key < best_key:
                        best_key = key
                        best_var = cand

                assert best_var is not None
                to_elim.remove(best_var)
                touching = [f for f in factors if best_var in f[0]]
                other = [f for f in factors if best_var not in f[0]]
                if touching:
                    merged_scope, merged_arr = _multiply_factors_np(touching)
                    axis = merged_scope.index(best_var)
                    reduced_arr = merged_arr.sum(axis=axis)
                    reduced_scope = tuple(a for a in merged_scope if a != best_var)
                    if reduced_scope:
                        other.append((reduced_scope, reduced_arr))
                factors = other

            comp_scope, comp_arr = _multiply_factors_np(factors, comp_query)
            comp_marginals.append((comp_scope, comp_arr))

        full_scope, full_arr = _multiply_factors_np(comp_marginals, attrs_t)
        assert full_scope == attrs_t
        out = np.clip(full_arr, 0.0, None)
        total = float(out.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"BNModel marginal over {attrs_t} has non-positive sum {total!r}.")
        out = out / total
        expected_shape = tuple(int(self._domain[a]) for a in attrs_t)
        if out.shape != expected_shape:
            raise ValueError(
                f"Marginal shape {out.shape} does not match expected {expected_shape}."
            )
        return out

    def sample(self, n: int, *, rng: np.random.Generator | None = None) -> pd.DataFrame:
        """Draw n exact ancestral samples in deterministic topological order."""
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        gen = rng if rng is not None else np.random.default_rng()
        n_int = int(n)
        cols: dict[str, np.ndarray] = {}

        for v in self._order:
            pa = self._parents[v]
            cpt = self._cpts[v]
            k_v = int(self._domain[v])
            u = gen.random(n_int)

            if not pa:
                cdf = np.cumsum(cpt, dtype=np.float64)
                cdf[-1] = 1.0 + 1e-15
                cols[v] = np.argmax(u[:, None] < cdf[None, :], axis=1).astype(np.int64)
            else:
                pa_dims = tuple(int(self._domain[p]) for p in pa)
                pa_arrays = [cols[p] for p in pa]
                flat_pa = np.ravel_multi_index(pa_arrays, dims=pa_dims)
                cpt_2d = cpt.reshape((-1, k_v))
                cdf = np.cumsum(cpt_2d, axis=1, dtype=np.float64)
                cdf[:, -1] = 1.0 + 1e-15
                cols[v] = np.argmax(u[:, None] < cdf[flat_pa], axis=1).astype(np.int64)

        return pd.DataFrame({attr: cols[attr] for attr in self._domain.attrs})


def _log_base(vals: np.ndarray, base: float) -> np.ndarray:
    if base <= 0.0 or base == 1.0 or not math.isfinite(base):
        raise ValueError(f"Logarithm base must be finite, > 0, and != 1, got {base!r}.")
    if base == math.e:
        return np.log(vals)
    return np.log(vals) / math.log(base)


def entropy_from_probs(probs: np.ndarray, *, base: float = math.e) -> float:
    """Compute discrete Shannon entropy H(P) in the specified log base (nats by default)."""
    arr = np.asarray(probs, dtype=np.float64).ravel()
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities must be finite and non-negative.")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Probability array must have positive sum.")
    p = arr / total
    mask = p > 0.0
    pm = p[mask]
    return float(-np.sum(pm * _log_base(pm, base)))


def cmi_from_joint(
    joint_xyz: np.ndarray,
    n_x: int,
    n_y: int,
    n_z: int,
    *,
    base: float = math.e,
) -> float:
    """Compute exact CMI(X; Y | Z) from a joint tensor ordered (*X, *Y, *Z)."""
    if n_x < 1 or n_y < 1 or n_z < 0:
        raise ValueError(f"Expected n_x >= 1, n_y >= 1, n_z >= 0; got {(n_x, n_y, n_z)}.")
    p_xyz = np.asarray(joint_xyz, dtype=np.float64)
    if p_xyz.ndim != n_x + n_y + n_z:
        raise ValueError(
            f"joint_xyz.ndim ({p_xyz.ndim}) != n_x + n_y + n_z ({n_x + n_y + n_z})."
        )
    if np.any(p_xyz < 0.0) or not np.all(np.isfinite(p_xyz)):
        raise ValueError("joint_xyz must be finite and non-negative.")
    total = float(p_xyz.sum())
    if total <= 0.0:
        raise ValueError("joint_xyz must have positive sum.")
    p_xyz = p_xyz / total

    x_axes = tuple(range(0, n_x))
    y_axes = tuple(range(n_x, n_x + n_y))

    if n_z == 0:
        p_x = p_xyz.sum(axis=y_axes)
        p_y = p_xyz.sum(axis=x_axes)
        cmi = (
            entropy_from_probs(p_x, base=base)
            + entropy_from_probs(p_y, base=base)
            - entropy_from_probs(p_xyz, base=base)
        )
    else:
        p_xz = p_xyz.sum(axis=y_axes)
        p_yz = p_xyz.sum(axis=x_axes)
        p_z = p_xyz.sum(axis=x_axes + y_axes)
        cmi = (
            entropy_from_probs(p_xz, base=base)
            + entropy_from_probs(p_yz, base=base)
            - entropy_from_probs(p_xyz, base=base)
            - entropy_from_probs(p_z, base=base)
        )

    return max(0.0, float(cmi))


def exact_model_cmi(
    model: ProbModel,
    constraint: CISpec,
    *,
    base: float = math.e,
) -> float:
    """Compute exact model-level CMI(X; Y | Z) via model.marginal(X + Y + Z)."""
    constraint.validate(model.domain.attrs)
    joint = model.marginal(constraint.all_attrs())
    return cmi_from_joint(
        joint,
        len(constraint.X),
        len(constraint.Y),
        len(constraint.Z),
        base=base,
    )


def empirical_marginal(
    df: pd.DataFrame,
    domain: Domain | Mapping[str, int],
    attrs: Sequence[str],
) -> np.ndarray:
    """Compute exact normalized empirical marginal tensor from integer-coded DataFrame."""
    if len(df) == 0:
        raise ValueError("Cannot compute empirical marginal from an empty DataFrame.")
    dom = _normalize_domain(domain)
    attrs_t = _normalize_attrs(attrs, dom)
    if len(attrs_t) == 0:
        return np.array(1.0, dtype=np.float64)

    shape = tuple(dom[a] for a in attrs_t)
    cols = []
    for a, card in zip(attrs_t, shape):
        arr = df[a].to_numpy(dtype=np.int64, copy=False)
        if np.any(arr < 0) or np.any(arr >= card):
            raise ValueError(
                f"Column '{a}' contains out-of-domain values outside [0, {card - 1}]."
            )
        cols.append(arr)

    flat_idx = np.ravel_multi_index(cols, dims=shape)
    counts = np.bincount(flat_idx, minlength=int(np.prod(shape))).astype(np.float64)
    return (counts / float(len(df))).reshape(shape)


def _empirical_probs_for_cols(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Compute empirical probability vector over unique rows of df[cols] without smoothing."""
    if len(cols) == 0:
        return np.array([1.0], dtype=np.float64)
    counts = df.groupby(list(cols), sort=False, dropna=False).size().to_numpy(dtype=np.float64)
    return counts / float(len(df))


def empirical_cmi(
    df: pd.DataFrame,
    constraint: CISpec,
    domain: Domain | Mapping[str, int] | None = None,
    *,
    base: float = math.e,
) -> float:
    """Compute exact unsmoothed empirical CMI(X; Y | Z) from a DataFrame."""
    if len(df) == 0:
        raise ValueError("Cannot compute empirical CMI from an empty DataFrame.")
    constraint.validate(df.columns)

    if domain is not None:
        dom = _normalize_domain(domain)
        constraint.validate(dom.attrs)
        if dom.size(constraint.all_attrs()) <= 1_000_000:
            joint = empirical_marginal(df, dom, constraint.all_attrs())
            return cmi_from_joint(
                joint,
                len(constraint.X),
                len(constraint.Y),
                len(constraint.Z),
                base=base,
            )

    p_xyz = _empirical_probs_for_cols(df, constraint.all_attrs())
    if len(constraint.Z) == 0:
        p_x = _empirical_probs_for_cols(df, constraint.X)
        p_y = _empirical_probs_for_cols(df, constraint.Y)
        cmi = (
            entropy_from_probs(p_x, base=base)
            + entropy_from_probs(p_y, base=base)
            - entropy_from_probs(p_xyz, base=base)
        )
    else:
        p_xz = _empirical_probs_for_cols(df, constraint.X + constraint.Z)
        p_yz = _empirical_probs_for_cols(df, constraint.Y + constraint.Z)
        p_z = _empirical_probs_for_cols(df, constraint.Z)
        cmi = (
            entropy_from_probs(p_xz, base=base)
            + entropy_from_probs(p_yz, base=base)
            - entropy_from_probs(p_xyz, base=base)
            - entropy_from_probs(p_z, base=base)
        )
    return max(0.0, float(cmi))


def kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    *,
    base: float = math.e,
) -> float:
    """Compute exact KL(p || q) without smoothing; returns inf if p > 0 where q == 0."""
    p_arr = np.asarray(p, dtype=np.float64).ravel()
    q_arr = np.asarray(q, dtype=np.float64).ravel()
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: {p_arr.shape} vs {q_arr.shape}.")
    if np.any(p_arr < 0.0) or np.any(q_arr < 0.0):
        raise ValueError("Distributions must be non-negative.")
    ps, qs = float(p_arr.sum()), float(q_arr.sum())
    if ps <= 0.0 or qs <= 0.0:
        raise ValueError("Distributions must have positive sum.")

    p_norm = p_arr / ps
    q_norm = q_arr / qs
    pos = p_norm > 0.0
    if np.any(q_norm[pos] == 0.0):
        return float("inf")
    ratio = p_norm[pos] / q_norm[pos]
    kl = float(np.sum(p_norm[pos] * _log_base(ratio, base)))
    return max(0.0, kl)


def cmi_sampling_floor(
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
    n: int,
    *,
    base: float = math.e,
) -> float:
    """Return asymptotic expected empirical CMI under CI: (|X|-1)(|Y|-1)|Z| / (2n) in base units."""
    if n <= 0:
        raise ValueError(f"Sample size n must be > 0, got {n}.")
    if base <= 0.0 or base == 1.0 or not math.isfinite(base):
        raise ValueError(f"Logarithm base must be finite, > 0, and != 1, got {base!r}.")
    dom = _normalize_domain(domain)
    constraint.validate(dom.attrs)
    card_x = dom.size(constraint.X)
    card_y = dom.size(constraint.Y)
    card_z = dom.size(constraint.Z) if len(constraint.Z) > 0 else 1
    floor_nats = float((card_x - 1) * (card_y - 1) * card_z) / (2.0 * float(n))
    return floor_nats if base == math.e else floor_nats / math.log(base)
