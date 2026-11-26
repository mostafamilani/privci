"""Fidelity metrics: k-way TVD, AIM workload error, exact KL, tvd_to_opt, and tvd_to_clean."""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

from mbi import Dataset, Domain
import numpy as np
import pandas as pd

from privci_j.constraints import CISpec
from privci_j.models import (
    ProbModel,
    _normalize_domain,
    empirical_marginal,
    kl_divergence,
)
from privci_j.repair import optimal_repair_model, optimal_repair_table


def _marginal_from_source(
    source: pd.DataFrame | Dataset | ProbModel,
    domain: Domain,
    attrs: Sequence[str],
) -> np.ndarray:
    if isinstance(source, ProbModel):
        return np.asarray(source.marginal(attrs), dtype=np.float64)
    frame = source.df if isinstance(source, Dataset) else source
    return empirical_marginal(frame, domain, attrs)


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Total Variation Distance 0.5 * ||p - q||_1 between two distributions."""
    p_arr = np.asarray(p, dtype=np.float64).ravel()
    q_arr = np.asarray(q, dtype=np.float64).ravel()
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: {p_arr.shape} vs {q_arr.shape}.")
    if np.any(p_arr < 0.0) or np.any(q_arr < 0.0):
        raise ValueError("Distributions must be non-negative.")
    if not np.all(np.isfinite(p_arr)) or not np.all(np.isfinite(q_arr)):
        raise ValueError("Distributions must be finite.")
    ps, qs = float(p_arr.sum()), float(q_arr.sum())
    if ps <= 0.0 or qs <= 0.0:
        raise ValueError("Distributions must have positive sum.")
    return float(0.5 * np.sum(np.abs(p_arr / ps - q_arr / qs)))


def sample_kway_scopes(
    attrs: Sequence[str],
    k: int,
    *,
    max_scopes: int = 200,
    seed: int = 0,
) -> list[tuple[str, ...]]:
    """Return all k-way scopes or a deterministic sample of up to max_scopes."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}.")
    if isinstance(max_scopes, bool) or not isinstance(max_scopes, (int, np.integer)) or int(max_scopes) < 1:
        raise ValueError(f"max_scopes must be an integer >= 1, got {max_scopes!r}.")

    attr_list = [str(a) for a in attrs]
    k_int = int(k)
    d = len(attr_list)
    if k_int > d:
        return []

    total = math.comb(d, k_int)
    if total <= int(max_scopes):
        return list(itertools.combinations(attr_list, k_int))

    rng = np.random.default_rng(int(seed))
    if total <= 50_000:
        all_scopes = list(itertools.combinations(attr_list, k_int))
        chosen_idx = np.sort(rng.choice(total, size=int(max_scopes), replace=False))
        return [all_scopes[int(i)] for i in chosen_idx]

    seen: set[tuple[int, ...]] = set()
    scopes: list[tuple[str, ...]] = []
    while len(scopes) < int(max_scopes):
        comb = tuple(sorted(int(i) for i in rng.choice(d, size=k_int, replace=False)))
        if comb not in seen:
            seen.add(comb)
            scopes.append(tuple(attr_list[i] for i in comb))
    return sorted(scopes)


def tvd_k(
    ref: pd.DataFrame | Dataset | ProbModel,
    target: pd.DataFrame | Dataset | ProbModel,
    domain: Domain | Mapping[str, int],
    k: int,
    *,
    max_scopes: int = 200,
    seed: int = 0,
) -> float:
    """Average TVD over all (or up to max_scopes sampled) k-way marginals."""
    dom = _normalize_domain(domain)
    scopes = sample_kway_scopes(dom.attrs, k, max_scopes=max_scopes, seed=seed)
    if not scopes:
        raise ValueError(
            f"Cannot compute tvd_k for k={k} on domain with {len(dom.attrs)} attributes."
        )
    vals = [
        tvd(_marginal_from_source(ref, dom, sc), _marginal_from_source(target, dom, sc))
        for sc in scopes
    ]
    return float(np.mean(vals))


def workload_error(
    ref: pd.DataFrame | Dataset | ProbModel,
    target: pd.DataFrame | Dataset | ProbModel,
    domain: Domain | Mapping[str, int],
    workload: Sequence[Any],
) -> float:
    """Weighted average TVD between ref and target across a marginal workload."""
    if not workload:
        raise ValueError("workload must be non-empty.")
    dom = _normalize_domain(domain)

    weighted_sum = 0.0
    total_weight = 0.0
    for item in workload:
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and not isinstance(item[0], (str, bytes))
            and isinstance(item[1], (int, float, np.number))
            and not isinstance(item[1], bool)
        ):
            cl = tuple(str(a) for a in item[0])
            wt = float(item[1])
        else:
            cl = tuple(str(a) for a in item)
            wt = 1.0
        if not math.isfinite(wt) or wt < 0.0:
            raise ValueError(f"Workload weight must be finite and >= 0, got {wt!r}.")
        if wt == 0.0:
            continue
        err = tvd(_marginal_from_source(ref, dom, cl), _marginal_from_source(target, dom, cl))
        weighted_sum += wt * err
        total_weight += wt

    if total_weight <= 0.0:
        raise ValueError("Workload must have positive total weight.")
    return float(weighted_sum / total_weight)


def kl_exact(
    ref: pd.DataFrame | Dataset | ProbModel,
    model: ProbModel | None,
    domain: Domain | Mapping[str, int],
    *,
    max_cells: int = 1_000_000,
    base: float = math.e,
) -> float | None:
    """Compute forward KL(P_ref || P_model) in nats when model exists and domain <= max_cells."""
    if model is None:
        return None
    dom = _normalize_domain(domain)
    if dom.size() > int(max_cells):
        return None
    p_ref = _marginal_from_source(ref, dom, dom.attrs)
    p_mod = np.asarray(model.marginal(dom.attrs), dtype=np.float64)
    return float(kl_divergence(p_ref, p_mod, base=base))


def build_opt_repair_reference(
    real_df: pd.DataFrame | Dataset,
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
    *,
    exact_model: ProbModel | None = None,
    n_multiplier: int = 10,
    seed: int = 0,
    max_exact_cells: int = 1_000_000,
) -> ProbModel | pd.DataFrame:
    """Return exact population Q*(exact_model) if tractable, else 10*N OptRepair(real_df)."""
    dom = _normalize_domain(domain)
    constraint.validate(dom.attrs)
    if exact_model is not None and dom.size() <= int(max_exact_cells):
        return optimal_repair_model(exact_model, constraint, max_cells=max_exact_cells)
    frame = real_df.df if isinstance(real_df, Dataset) else real_df
    if len(frame) == 0:
        raise ValueError("Cannot build OptRepair reference from an empty DataFrame.")
    rep_df, _ = optimal_repair_table(
        frame,
        constraint,
        n=int(n_multiplier) * len(frame),
        seed=int(seed),
    )
    return rep_df


def tvd_to_opt(
    opt_ref: ProbModel | pd.DataFrame | Dataset,
    synth_df: pd.DataFrame | Dataset | ProbModel,
    domain: Domain | Mapping[str, int],
    k: int,
    *,
    max_scopes: int = 200,
    seed: int = 0,
) -> float:
    """Average k-way TVD from synthetic output to OptRepair reference distribution."""
    return tvd_k(opt_ref, synth_df, domain, k, max_scopes=max_scopes, seed=seed)


def tvd_to_clean(
    clean_df: pd.DataFrame | Dataset | ProbModel,
    synth_df: pd.DataFrame | Dataset | ProbModel,
    domain: Domain | Mapping[str, int],
    k: int,
    *,
    max_scopes: int = 200,
    seed: int = 0,
) -> float:
    """Average k-way TVD from synthetic output to clean reference data (B3)."""
    return tvd_k(clean_df, synth_df, domain, k, max_scopes=max_scopes, seed=seed)
