"""Conditional independence satisfaction metrics: model CMI, table CMI, floors, and CI tests."""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Sequence

from mbi import Dataset, Domain
import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency

from privci_j.constraints import CISpec
from privci_j.models import (
    ProbModel,
    _normalize_domain,
    cmi_sampling_floor,
    empirical_cmi,
    exact_model_cmi,
)
from privci_j.repair import optimal_repair_model, optimal_repair_table


def model_cmi(
    model: ProbModel | None,
    constraint: CISpec,
    *,
    base: float = math.e,
) -> float | None:
    """Return exact model-level CMI(X; Y | Z) in nats, or None when model is None."""
    if model is None:
        return None
    return float(exact_model_cmi(model, constraint, base=base))


def table_cmi(
    df: pd.DataFrame | Dataset,
    constraint: CISpec,
    domain: Domain | Mapping[str, int] | None = None,
    *,
    base: float = math.e,
) -> float:
    """Return unsmoothed empirical table-level CMI(X; Y | Z) in nats."""
    frame = df.df if isinstance(df, Dataset) else df
    return float(empirical_cmi(frame, constraint, domain=domain, base=base))


def cmi_floor_asymptotic(
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
    n: int,
    *,
    base: float = math.e,
) -> float:
    """Asymptotic expected empirical CMI under CI: (|X|-1)(|Y|-1)|Z| / (2n) in base units."""
    return float(cmi_sampling_floor(domain, constraint, n, base=base))


def cmi_floor_simulated_stats(
    reference: pd.DataFrame | Dataset | ProbModel,
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
    n: int,
    *,
    n_sims: int = 100,
    seed: int = 0,
    base: float = math.e,
    max_exact_cells: int = 1_000_000,
) -> dict[str, float]:
    """Estimate finite-sample CMI floor (mean, p05, p95) by Monte Carlo sampling from Q*(reference)."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n!r}.")
    if n_sims < 1:
        raise ValueError(f"n_sims must be >= 1, got {n_sims!r}.")
    dom = _normalize_domain(domain)
    constraint.validate(dom.attrs)
    rng = np.random.default_rng(int(seed))

    vals: list[float] = []
    if isinstance(reference, ProbModel):
        if dom.size() <= max_exact_cells:
            q_star = optimal_repair_model(reference, constraint, max_cells=max_exact_cells)
            for _ in range(int(n_sims)):
                sim_df = q_star.sample(int(n), rng=rng)
                vals.append(table_cmi(sim_df, constraint, domain=dom, base=base))
        else:
            for _ in range(int(n_sims)):
                if hasattr(reference, "sample"):
                    raw_df = reference.sample(int(n), rng=rng)  # type: ignore[call-arg]
                else:
                    raise TypeError("ProbModel larger than max_exact_cells must implement .sample(n, rng=...).")
                rep_df, _ = optimal_repair_table(raw_df, constraint, n=int(n), rng=rng)
                vals.append(table_cmi(rep_df, constraint, domain=dom, base=base))
    else:
        ref_df = reference.df if isinstance(reference, Dataset) else reference
        if len(ref_df) == 0:
            raise ValueError("Cannot simulate CMI floor from an empty DataFrame.")
        for _ in range(int(n_sims)):
            rep_df, _ = optimal_repair_table(ref_df, constraint, n=int(n), rng=rng)
            vals.append(table_cmi(rep_df, constraint, domain=dom, base=base))

    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def cmi_floor_simulated(
    reference: pd.DataFrame | Dataset | ProbModel,
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
    n: int,
    *,
    n_sims: int = 100,
    seed: int = 0,
    base: float = math.e,
    max_exact_cells: int = 1_000_000,
) -> float:
    """Estimate finite-sample CMI floor by Monte Carlo sampling from Q*(reference)."""
    return float(
        cmi_floor_simulated_stats(
            reference,
            domain,
            constraint,
            n,
            n_sims=n_sims,
            seed=seed,
            base=base,
            max_exact_cells=max_exact_cells,
        )["mean"]
    )


def _encode_tuple_series(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Encode one or more columns into dense integer group codes 0..K-1."""
    if len(cols) == 1:
        codes, _ = pd.factorize(df[cols[0]], sort=False)
        return np.asarray(codes, dtype=np.int64)
    tuples = pd.MultiIndex.from_frame(df.loc[:, list(cols)])
    codes, _ = pd.factorize(tuples, sort=False)
    return np.asarray(codes, dtype=np.int64)


def ci_test_pvalue(
    df: pd.DataFrame | Dataset,
    constraint: CISpec,
    *,
    method: Literal["g_test", "chi2"] = "g_test",
) -> tuple[float, int, float]:
    """Stratified G-test (default) or Pearson chi2 test for X _|_ Y | Z -> (stat, dof, pvalue)."""
    if method not in ("g_test", "chi2"):
        raise ValueError(f"method must be 'g_test' or 'chi2', got {method!r}.")
    frame = df.df if isinstance(df, Dataset) else df
    if len(frame) == 0:
        raise ValueError("Cannot run CI test on an empty DataFrame.")
    constraint.validate(frame.columns)

    x_codes = _encode_tuple_series(frame, constraint.X)
    y_codes = _encode_tuple_series(frame, constraint.Y)
    lam = "log-likelihood" if method == "g_test" else None

    if len(constraint.Z) == 0:
        stratum_indices: list[np.ndarray] = [np.arange(len(frame), dtype=np.int64)]
    else:
        z_codes = _encode_tuple_series(frame, constraint.Z)
        order = np.argsort(z_codes, kind="mergesort")
        z_sorted = z_codes[order]
        split_pts = np.flatnonzero(np.diff(z_sorted)) + 1
        stratum_indices = np.split(order, split_pts)

    total_stat = 0.0
    total_dof = 0
    for idx in stratum_indices:
        if idx.size < 2:
            continue
        xs = x_codes[idx]
        ys = y_codes[idx]
        _, xs_local = np.unique(xs, return_inverse=True)
        _, ys_local = np.unique(ys, return_inverse=True)
        nx = int(xs_local.max()) + 1
        ny = int(ys_local.max()) + 1
        if nx < 2 or ny < 2:
            continue

        flat = xs_local * ny + ys_local
        table = np.bincount(flat, minlength=nx * ny).reshape((nx, ny))
        stat, _, dof, _ = chi2_contingency(table, correction=False, lambda_=lam)
        total_stat += float(stat)
        total_dof += int(dof)

    if total_dof <= 0:
        return 0.0, 0, 1.0
    pvalue = float(chi2.sf(total_stat, total_dof))
    return float(total_stat), int(total_dof), pvalue


def evaluate_constraints(
    constraints: Sequence[CISpec],
    *,
    synth_df: pd.DataFrame | Dataset,
    domain: Domain | Mapping[str, int],
    model: ProbModel | None = None,
    reference_for_floor: pd.DataFrame | Dataset | ProbModel | None = None,
    n_floor_sims: int = 0,
    seed: int = 0,
    base: float = math.e,
) -> dict[str, Any]:
    """Compute per-constraint and aggregate CI metrics for a fitted run."""
    dom = _normalize_domain(domain)
    frame = synth_df.df if isinstance(synth_df, Dataset) else synth_df
    n_rows = len(frame)

    per_constraint: dict[str, dict[str, Any]] = {}
    table_cmis: list[float] = []
    model_cmis: list[float] = []

    for idx, c in enumerate(constraints):
        c_model = model_cmi(model, c, base=base)
        c_table = table_cmi(frame, c, domain=dom, base=base)
        c_floor = cmi_floor_asymptotic(dom, c, n_rows, base=base)
        stat, dof, pval = ci_test_pvalue(frame, c, method="g_test")

        entry: dict[str, Any] = {
            "table_cmi": float(c_table),
            "cmi_floor": float(c_floor),
            "ci_stat": float(stat),
            "ci_dof": int(dof),
            "ci_pvalue": float(pval),
        }
        if c_model is not None:
            entry["model_cmi"] = float(c_model)
            model_cmis.append(float(c_model))

        if n_floor_sims > 0 and reference_for_floor is not None:
            entry["cmi_floor_sim"] = cmi_floor_simulated(
                reference_for_floor,
                dom,
                c,
                n_rows,
                n_sims=n_floor_sims,
                seed=int(seed) + idx,
                base=base,
            )

        per_constraint[c.name] = entry
        table_cmis.append(float(c_table))

    out: dict[str, Any] = {
        "per_constraint": per_constraint,
        "max_table_cmi": max(table_cmis) if table_cmis else 0.0,
    }
    if model is not None and model_cmis:
        out["max_model_cmi"] = max(model_cmis)
    return out
