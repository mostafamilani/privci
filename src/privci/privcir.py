#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import itertools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import networkx as nx
from scipy.cluster.hierarchy import DisjointSet
from scipy.special import logsumexp

# Local MBI (repo src-layout)
from .ppgm.src.mbi import estimation, Dataset, Domain, LinearMeasurement
from .ppgm.mechanisms.cdp2adp import cdp_rho
from .ppgm.mechanisms import mst as vanilla_mst

"""
PrivCIR — CI-regularized MST-style mechanism.

Generalization of the winning mechanism from the
2018 NIST DP Synthetic Data Competition, adapted to:
- Work with any discrete dataset (MBI Dataset/Domain)
- Avoid reliance on public provisional data for measurement selection
- Support CI-regularized proximal mirror descent (PMD)

Return shape (UPDATED):
    MST(data, epsilon, delta, cmi_value, degree, proc_attr, constraint, lambda_max) -> {
        "est": <estimator on compressed domain>,
        "undo_fn": <function mapping compressed synthetic -> original domain>,
        "edges": [ (attr_i, attr_j), ... ],   # final selected tree edges
        "logs":  <logs object from optimizer, if any>,
    }

Key knobs:
    - cmi_value   : target ratio for how far to drive the CI regularizer below its peak
    - degree      : controls how quickly the regularization weight ramps up
    - lambda_max  : maximum strength of the CI regularizer (fairness–fidelity knob)
"""


# ----------------------------- Public API ----------------------------- #

def MST(
    data: Dataset,
    epsilon: float,
    delta: float,
    cmi_value: float,
    degree: int,
    proc_attr: Optional[str],
    constraint: Optional[Dict[str, Any]] = None,
    lambda_max: float = 1.0,
) -> Dict[str, Any]:
    """
    Train PrivCIR with CI regularization and return a dict matching the driver contract.

    Step 1: Use the vanilla DP MST mechanism to pick a tree (on the compressed domain).
    Step 2: Take unary+pairwise measurements on that tree.
    Step 3: Run CI-regularized PMD with the given constraint and degree.

    Args:
        data:       MBI Dataset
        epsilon:    DP epsilon
        delta:      DP delta
        cmi_value:  CI regularization ratio passed to proximal_mirror_descent (cmi_ratio);
                    used as reg_min_ratio for the adaptive stopping rule.
        degree:     marginal degree for the workload used in reconstruction;
                    also controls how quickly λ_reg ramps up.
        proc_attr:  (kept for backward compatibility; not used in MST tree construction
                    anymore, fairness is enforced via CI constraint in reconstruction)
        constraint: CI-constraint dict for the regularizer, e.g.
                    {
                        "target": "<label_attr>",
                        "protected": "<proc_attr>",
                        "admissibles": ["Z1", "Z2", ...]
                    }
                    If None or malformed, the CI regularizer becomes a no-op.
        lambda_max: Maximum strength of the CI regularizer; higher values push harder
                    toward the CI constraint (more fairness, less fidelity), and lower
                    values prioritize fidelity over CI enforcement.
    """
    # Convert (epsilon, delta) to rho for Gaussian measurements
    rho = cdp_rho(epsilon, delta)
    sigma = np.sqrt(3.0 / (2.0 * rho))

    # Unary measurements on original domain
    cliques1 = [(col,) for col in data.domain]
    log1 = measure(data, cliques1, sigma)

    # Unary compression + re-expression
    data_c, log1_c, undo_compress_fn = compress_domain(data, log1)

    # ------------------------------------------------------------------
    # Use vanilla MST mechanism to select the tree on compressed data
    # ------------------------------------------------------------------
    mst_ret = vanilla_mst.MST(data_c, epsilon, delta)

    # Extract edges from vanilla MST result
    edges_raw = None
    if isinstance(mst_ret, dict):
        edges_raw = mst_ret.get("edges")
    else:
        edges_raw = getattr(mst_ret, "edges", None)

    if edges_raw is None:
        # Fallback to the old DP selection strategy if for some reason
        # vanilla MST does not expose edges.
        edges_raw = select(
            data_c,
            rho / 3.0,
            log1_c,
            proc_attr=proc_attr,
            cliques=[],
        )

    # Normalize edges to a clean list of 2-tuples
    edges: List[Tuple[str, str]] = []
    for e in edges_raw:
        if len(e) != 2:
            continue
        u, v = e
        edges.append((str(u), str(v)))

    # Pairwise measurements on compressed domain (using MST edges)
    log2 = measure(data_c, edges, sigma)

    # Final reconstruction with CI-regularized PMD
    est, logs = estimation.proximal_mirror_descent(
        data_c.domain,
        log1_c + log2,
        iters=30000,
        cmi_ratio=cmi_value,
        degree=degree,
        lambda_max=lambda_max,   # <-- new fairness–fidelity knob
        constraint=constraint,   # <-- CI constraint actually used here
        reg_method="CMI",        # keep using CMI-based regularizer
    )

    # Return structured payload
    proxy_mi_mat = mst_ret.get("proxy_mi_mat") if isinstance(mst_ret, dict) else None

    return {
        "est": est,
        "undo_fn": undo_compress_fn,
        "edges": list(edges),
        "logs": logs,
        "proxy_mi_mat": proxy_mi_mat,
    }


# ----------------------------- Measurements ----------------------------- #

def custom_weights(cliques, attr, low_weight=0.1, high_weight=1.0):
    raw = []
    for clique in cliques:
        if attr in clique:
            raw.append(low_weight)
        else:
            raw.append(high_weight)
    raw = np.array(raw, dtype=float)
    norm = np.linalg.norm(raw)
    return raw / (norm if norm > 0 else 1.0)


def measure(data: Dataset, cliques, sigma, weights=None, o_w=None):
    """
    Gaussian measurements over given cliques.
    Keeps original behavior (fourth arg in LinearMeasurement) as in your code.
    """
    if cliques is None or len(cliques) == 0:
        return []

    if weights is None:
        weights = np.ones(len(cliques), dtype=float)

    if o_w is None:
        o_w = np.ones(len(cliques), dtype=float)

    weights = np.asarray(weights, dtype=float)
    wn = np.linalg.norm(weights)
    weights = weights / (wn if wn > 0 else 1.0)

    measurements = []
    for proj, wgt in zip(cliques, weights):
        x = data.project(proj).datavector()
        y = x + np.random.normal(loc=0.0, scale=sigma / max(wgt, 1e-12), size=x.size)
        # Preserve your API where the 4th parameter is an optional operator/weight.
        measurements.append(
            LinearMeasurement(
                y,
                proj,
                sigma / max(wgt, 1e-12),
                o_w[cliques.index(proj)],
            )
        )
    return measurements


# ----------------------------- Unary compression ----------------------------- #

def compress_domain(data: Dataset, measurements):
    """
    Compress each unary domain by grouping low-support categories into a single 'other' bucket.
    Re-express measurements on the compressed domain via a simple identity scaling.
    """
    supports = {}
    new_measurements = []

    for M in measurements:
        col = M.clique[0]
        y = M.noisy_measurement
        sup = (y >= 3.0 * M.stddev)
        supports[col] = sup

        if sup.all():
            new_measurements.append(M)
        else:
            y2 = np.append(y[sup], y[~sup].sum())
            I2 = np.ones(y2.size)
            I2[-1] = 1.0 / np.sqrt(y.size - y2.size + 1.0)
            y2[-1] /= np.sqrt(y.size - y2.size + 1.0)
            # Keep the "temporary hack" style from your code path:
            query = (lambda I2: lambda mu: mu * I2)(I2)
            new_measurements.append(
                LinearMeasurement(y2, M.clique, M.stddev, query=query)
            )

    undo_compress_fn = lambda d: reverse_data(d, supports)
    data_c = transform_data(data, supports)
    return data_c, new_measurements, undo_compress_fn


def transform_data(data: Dataset, supports):
    df = data.df.copy()
    newdom = {}
    for col in data.domain:
        support = supports[col]
        size = int(support.sum())
        newdom[col] = size if size == support.size else (size + 1)
        mapping = {}
        idx = 0
        for i in range(support.size):
            if support[i]:
                mapping[i] = idx
                idx += 1
            else:
                mapping[i] = size  # collapse to 'other'
        df[col] = df[col].map(mapping)
    newdom = Domain.fromdict(newdom)
    return Dataset(df, newdom)


def reverse_data(data: Dataset, supports):
    df = data.df.copy()
    newdom = {}
    for col in data.domain:
        support = supports[col]
        mx = int(support.sum())
        newdom[col] = int(support.size)
        kept_idx = np.where(support)[0]
        extra_idx = np.where(~support)[0]

        mask_other = (df[col] == mx)
        if extra_idx.size > 0 and mask_other.any():
            df.loc[mask_other, col] = np.random.choice(extra_idx, mask_other.sum())
        df.loc[~mask_other, col] = kept_idx[df.loc[~mask_other, col]]
    newdom = Domain.fromdict(newdom)
    return Dataset(df, newdom)


# ----------------------------- Edge selection (tree) ----------------------------- #
# (kept as a fallback / alternative, but not used in the main MST() path now)

def exponential_mechanism(q, eps, sensitivity, prng=np.random, monotonic=False):
    """
    Exponential mechanism. If monotonic=False (default), we treat q as losses (lower is better)
    by using a negative sign. If monotonic=True, higher is better.
    """
    if q.size == 0:
        raise ValueError("exponential_mechanism received empty score vector")
    q = np.asarray(q, dtype=float)
    if monotonic:
        scores = (eps / max(sensitivity, 1e-12)) * q
    else:
        scores = -(eps / max(sensitivity, 1e-12)) * q  # prefer smaller q
    probas = np.exp(scores - logsumexp(scores))
    return prng.choice(q.size, p=probas)


def select(
    data: Dataset,
    rho,
    measurement_log,
    proc_attr: Optional[str],
    cliques: List[Tuple[str, str]] = [],
):
    """
    Select a maximum spanning tree in a DP-aware fashion with a simple fairness proxy:
    down-weight edges touching 'proc_attr' so they are less likely to be selected.

    Returns a list of selected pairwise cliques (edges).
    """
    # Fit a quick model to estimate pairwise discrepancies (losses)
    est = estimation.mirror_descent(data.domain, measurement_log, iters=2500)

    # Candidate edges + losses
    weights: Dict[Tuple[str, str], float] = {}
    candidates = list(itertools.combinations(data.domain.attrs, 2))
    for a, b in candidates:
        coeff = 1.0 if (proc_attr is None or proc_attr not in (a, b)) else 0.1
        xhat = est.project([a, b]).datavector()
        x = data.project([a, b]).datavector()
        weights[a, b] = float(np.linalg.norm(x - xhat, 1) * coeff)

    # Kruskal-style construction
    T = nx.Graph()
    T.add_nodes_from(data.domain.attrs)
    ds = DisjointSet(data.domain.attrs)

    for e in cliques:
        if len(e) == 2:
            T.add_edge(*e)
            ds.merge(*e)

    r = len(list(nx.connected_components(T)))
    # Split privacy across (r-1) merges; guard against r==1
    epsilon = np.sqrt(8.0 * rho / (r - 1)) if (r - 1) != 0 else np.sqrt(8.0 * rho)

    for _ in range(max(0, r - 1)):
        # non-cycle candidates
        avail = [e for e in candidates if not ds.connected(*e)]
        if not avail:
            break
        wgts = np.array([weights[e] for e in avail], dtype=float)
        idx = exponential_mechanism(wgts, epsilon, sensitivity=1.0, monotonic=True)
        e = avail[idx]
        T.add_edge(*e)
        ds.merge(*e)

    return list(T.edges)


# ----------------------------- CLI ----------------------------- #

def default_params():
    params: Dict[str, Any] = {}
    params["dataset"] = "../data/adult.csv"
    params["domain"] = "../data/adult-domain.json"
    params["epsilon"] = 1.0
    params["delta"] = 1e-9
    params["degree"] = 2
    params["cmi"] = 0.0
    params["lambda_max"] = 1.0
    params["proc_attr"] = None
    params["target"] = None
    params["admissibles"] = []
    params["num_marginals"] = None
    params["max_cells"] = 10000
    return params


if __name__ == "__main__":
    description = "PrivCIR — CI-regularized private synthetic generator (local MBI)."
    formatter = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(description=description, formatter_class=formatter)

    parser.add_argument("--dataset", help="dataset CSV path")
    parser.add_argument("--domain", help="domain JSON path")
    parser.add_argument("--epsilon", type=float, help="privacy parameter ε")
    parser.add_argument("--delta", type=float, help="privacy parameter δ")

    parser.add_argument("--degree", type=int, help="degree of marginals in workload")
    parser.add_argument("--cmi", type=float, help="CI regularization ratio (cmi_ratio)")
    parser.add_argument(
        "--lambda_max",
        type=float,
        help="maximum CI regularizer weight (fairness–fidelity knob)",
        default=1.0,
    )
    parser.add_argument(
        "--proc_attr",
        type=str,
        help="protected attribute to down-weight in edge selection",
        default=None,
    )

    # NEW: CI constraint wiring for standalone CLI use
    parser.add_argument(
        "--target",
        type=str,
        help="target/label attribute for CI constraint (Y)",
        default=None,
    )
    parser.add_argument(
        "--admissibles",
        nargs="*",
        help="admissible attributes Z for CI constraint",
        default=[],
    )

    parser.add_argument("--num_marginals", type=int, help="number of marginals in workload")
    parser.add_argument("--max_cells", type=int, help="maximum number of cells for marginals in workload")

    parser.add_argument("--save", type=str, help="path to save synthetic data")

    parser.set_defaults(**default_params())
    args = parser.parse_args()

    data = Dataset.load(args.dataset, args.domain)

    # Optional evaluation workload for reporting (not used by training)
    workload = list(itertools.combinations(data.domain, args.degree))
    workload = [cl for cl in workload if data.domain.size(cl) <= args.max_cells]
    if args.num_marginals is not None and len(workload) > 0:
        prng = np.random.RandomState(None)
        workload = [
            workload[i]
            for i in prng.choice(len(workload), args.num_marginals, replace=False)
        ]

    # Build constraint dict for the CI-regularizer (if possible)
    constraint: Optional[Dict[str, Any]] = None
    if args.proc_attr is not None and args.target is not None:
        constraint = {
            "target": args.target,
            "protected": args.proc_attr,
            "admissibles": list(args.admissibles or []),
        }

    ret = MST(
        data,
        args.epsilon,
        args.delta,
        cmi_value=args.cmi,
        degree=args.degree,
        proc_attr=args.proc_attr,
        constraint=constraint,
        lambda_max=args.lambda_max,
    )

    if not isinstance(ret, dict):
        raise RuntimeError("MST() should return a dict with keys {'est','undo_fn','edges','logs'}.")

    est = ret["est"]
    undo_fn = ret["undo_fn"]
    edges = ret.get("edges", [])

    synth = est.synthetic_data()
    synth = undo_fn(synth)

    if args.save is not None:
        synth.df.to_csv(args.save, index=False)

    # Simple report
    if workload:
        errors = []
        for proj in workload:
            X = data.project(proj).datavector()
            Y = synth.project(proj).datavector()
            e = 0.5 * np.linalg.norm(X / X.sum() - Y / Y.sum(), 1)
            errors.append(e)
        print("Average Error: ", np.mean(errors))
    if edges:
        print("Edges used by PrivCIR:", edges)
