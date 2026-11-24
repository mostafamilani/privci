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
    _normalize_domain,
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


def structural_cost(
    data: Dataset | pd.DataFrame,
    domain: Domain | Mapping[str, int],
    scopes: Sequence[Sequence[str]],
    *,
    iters: int = 1000,
    base: float = math.e,
    max_cells: int = 1_000_000,
) -> float:
    """Compute exact KL(P_real || best model with scopes S) via noise-free Private-PGM."""
    dom = _normalize_domain(domain)
    if dom.size() > max_cells:
        raise ValueError(
            f"Domain size {dom.size()} exceeds max_cells={max_cells} for exact structural_cost."
        )
    df = data.df if isinstance(data, Dataset) else data
    if len(df) == 0:
        raise ValueError("Cannot compute structural_cost on an empty table.")
    ds = data if isinstance(data, Dataset) and data.domain == dom else Dataset(df, dom)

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
