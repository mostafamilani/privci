#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import itertools
from typing import Any, Dict, List, Optional, Tuple, Iterable

import numpy as np
import networkx as nx
from scipy.special import logsumexp
from scipy.cluster.hierarchy import DisjointSet

# Local MBI (repo src-layout)
from .ppgm.src.mbi import estimation, Dataset, Domain, LinearMeasurement
from .ppgm.mechanisms.cdp2adp import cdp_rho
from .ppgm.mechanisms import mst as vanilla_mst

"""
PrivCIG: MST-style private synthesis with a fairness guard that forbids any
P→Y path whose INTERIOR contains no admissible node.

Return:
    {
        "est": <estimator on compressed domain>,
        "decode_fn": <compressed->original mapper>,
        "edges": [ (attr_i, attr_j), ... ]
    }
"""

# ----------------------------- Helpers ----------------------------- #

def _to_str_list(x: Any) -> List[str]:
    """Normalize None/str/iterable->list[str] (never split a single str into chars)."""
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [str(k) for k in x.keys()]
    try:
        return [str(v) for v in list(x)]
    except Exception:
        return [str(x)]

def _assert_attrs_exist(where: str, domain: Domain, names: Iterable[str]) -> None:
    attrs = set(getattr(domain, "attrs", []))
    missing = [n for n in names if n not in attrs]
    if missing:
        raise ValueError(f"{where}: unknown attribute(s) {missing}. Domain attrs = {sorted(attrs)}")

# ----------------------------- Public API ----------------------------- #

def MST(
    data: Dataset,
    epsilon: float,
    delta: float,
    protected=None,
    outcome=None,
    admissible=None,
    inadmissible=None,   # kept for API symmetry; not used directly
    *,
    md_iters_first: int = 2500,  # retained for API compat
    md_iters_final: int = 10000,
) -> Dict[str, Any]:
    """
    Train PrivCIG and return {"est","decode_fn","edges"}.
    Assumes caller passes lists (generate.py already normalizes).
    """
    # Robust normalization (harmless if already lists)
    protected  = _to_str_list(protected)
    outcome    = _to_str_list(outcome)
    admissible = _to_str_list(admissible)

    # Validate names exist (fail fast on typos)
    _assert_attrs_exist("PrivCIG.protected",  data.domain, protected)
    _assert_attrs_exist("PrivCIG.outcome",    data.domain, outcome)
    _assert_attrs_exist("PrivCIG.admissible", data.domain, admissible)

    rho = cdp_rho(epsilon, delta)
    rho = max(rho, 1e-12)
    sigma = np.sqrt(3.0 / (2.0 * rho))

    # Step 1: unary measurements (same as MST)
    cliques = [(col,) for col in data.domain]
    log1 = vanilla_mst.measure(data, cliques, sigma)

    # Step 2: compress domain & remap unaries (same as MST)
    data_c, log1_c, undo_compress_fn = vanilla_mst.compress_domain(data, log1)

    # Step 3: select MST edges with fairness filter
    edges, proxy_mi_mat = select_edges_mst(
        data_c,
        rho / 3.0,
        log1_c,
        proc_attrs=protected,
        target_attrs=outcome,        # list OK
        admissible=admissible,       # list OK
    )

    # Step 4: pairwise measurements on chosen edges (same as MST)
    log2 = vanilla_mst.measure(data_c, edges, sigma)

    # Step 5: reconstruction (same as MST)
    est = estimation.mirror_descent(
        data_c.domain,
        log1_c + log2,
        iters=md_iters_final,
    )

    return {
        "est": est,
        "decode_fn": undo_compress_fn,
        "edges": list(edges),
        "proxy_mi_mat": proxy_mi_mat,
    }

# ----------------------------- Measurements ----------------------------- #

def measure_unary(data: Dataset, cliques, sigma: float, weights=None):
    if weights is None:
        weights = np.ones(len(cliques), dtype=float)
    weights = np.asarray(weights, dtype=float)
    wn = np.linalg.norm(weights)
    weights = weights / (wn if wn > 0 else 1.0)

    measurements = []
    for proj, wgt in zip(cliques, weights):
        x = data.project(proj).datavector()
        y = x + np.random.normal(loc=0.0, scale=sigma / max(wgt, 1e-12), size=x.size)
        query = lambda mu: mu  # identity over arrays
        measurements.append(LinearMeasurement(y, proj, sigma / max(wgt, 1e-12), query=query))
    return measurements

def measure_pairs(data: Dataset, cliques, sigma: float, weights=None):
    if not cliques:
        return []
    if weights is None:
        weights = np.ones(len(cliques), dtype=float)
    weights = np.asarray(weights, dtype=float)
    wn = np.linalg.norm(weights)
    weights = weights / (wn if wn > 0 else 1.0)

    measurements = []
    for proj, wgt in zip(cliques, weights):
        x = data.project(proj).datavector()
        y = x + np.random.normal(loc=0.0, scale=sigma / max(wgt, 1e-12), size=x.size)
        query = lambda mu: mu
        measurements.append(LinearMeasurement(y, proj, sigma / max(wgt, 1e-12), query=query))
    return measurements

# ----------------------------- Domain Compression (Unary) ----------------------------- #

def compress_domain_unary(data: Dataset, measurements):
    supports = {}
    new_measurements = []
    for M in measurements:
        col = M.clique[0]
        y = M.noisy_measurement
        sup = (y >= 3.0 * M.stddev)  # keep >= 3σ
        supports[col] = sup
        if sup.all():
            new_measurements.append(M)
        else:
            kept = y[sup]
            other_sum = y[~sup].sum()
            y2 = np.append(kept, other_sum)
            query = lambda mu: mu
            new_measurements.append(LinearMeasurement(y2, M.clique, M.stddev, query=query))
    undo_compress_fn = lambda d: reverse_data_unary(d, supports)
    data_c = transform_data_unary(data, supports)
    return data_c, new_measurements, undo_compress_fn

def transform_data_unary(data: Dataset, supports):
    df = data.df.copy()
    newdom = {}
    for col in data.domain:
        support = supports[col]
        size_kept = int(support.sum())
        new_size = size_kept if size_kept == support.size else (size_kept + 1)
        newdom[col] = new_size
        mapping = {}
        idx = 0
        for i in range(support.size):
            if support[i]:
                mapping[i] = idx
                idx += 1
            else:
                mapping[i] = size_kept  # 'other'
        df[col] = df[col].map(mapping)
    newdom = Domain.fromdict(newdom)
    return Dataset(df, newdom)

def reverse_data_unary(data: Dataset, supports):
    df = data.df.copy()
    newdom = {}
    for col in data.domain:
        support = supports[col]
        original_size = int(support.size)
        newdom[col] = original_size
        kept_idx = np.where(support)[0]
        tail_idx = np.where(~support)[0]
        size_kept = int(support.sum())
        other_code = size_kept
        if tail_idx.size == 0:
            df[col] = kept_idx[df[col]]
        else:
            mask_other = (df[col] == other_code)
            if mask_other.any():
                df.loc[mask_other, col] = np.random.choice(tail_idx, mask_other.sum())
            mask_kept = ~mask_other
            df.loc[mask_kept, col] = kept_idx[df.loc[mask_kept, col]]
    newdom = Domain.fromdict({col: int(supports[col].size) for col in data.domain})
    return Dataset(df, newdom)

# ----------------------------- Edge Selection (MST + Fairness) ----------------------------- #

def exponential_mechanism(q, eps, sensitivity, prng=np.random, monotonic=False):
    if q.size == 0:
        raise ValueError("exponential_mechanism received empty score vector")
    q = np.asarray(q, dtype=float)
    sens = max(sensitivity, 1e-12)
    scores = (eps / sens) * (q if monotonic else -q)
    probas = np.exp(scores - logsumexp(scores))
    return prng.choice(q.size, p=probas)

def select_edges_mst(
    data: Dataset,
    rho: float,
    measurement_log,
    *,
    proc_attrs=None,
    target_attrs=None,
    admissible=None,
    cliques=None,
    md_iters: int = 2500,
) -> Tuple[List[Tuple[str, str]], np.ndarray]:
    proc_attrs = _to_str_list(proc_attrs)
    target_attrs = _to_str_list(target_attrs)
    admissible_set = set(_to_str_list(admissible))
    cliques = list(cliques or [])  # keep as list of pairs if provided

    # Validate names exist in domain
    _assert_attrs_exist("PrivCIG.select.proc_attrs",   data.domain, proc_attrs)
    _assert_attrs_exist("PrivCIG.select.target_attrs", data.domain, target_attrs)
    _assert_attrs_exist("PrivCIG.select.admissible",   data.domain, admissible_set)

    # Fit a quick model to estimate pairwise errors (gap = ||x - xhat||_1)
    est = estimation.mirror_descent(data.domain, measurement_log, iters=md_iters)

    weights: Dict[Tuple[str, str], float] = {}
    candidates = list(itertools.combinations(data.domain.attrs, 2))
    for a, b in candidates:
        xhat = est.project([a, b]).datavector()
        x    = data.project([a, b]).datavector()
        weights[a, b] = float(np.linalg.norm(x - xhat, ord=1))

    attrs = list(data.domain.attrs)
    A = len(attrs)
    proxy_mi_mat = np.zeros((A, A), dtype=float)
    idx = {a: i for i, a in enumerate(attrs)}
    for (a, b), w in weights.items():
        i, j = idx[a], idx[b]
        proxy_mi_mat[i, j] = w
        proxy_mi_mat[j, i] = w

    T = nx.Graph()
    T.add_nodes_from(data.domain.attrs)
    ds = DisjointSet(data.domain.attrs)

    # Seed edges, if any
    for e in cliques:
        if isinstance(e, (list, tuple)) and len(e) == 2:
            T.add_edge(*e)
            ds.merge(*e)

    # Privacy "temperature"
    r = len(list(nx.connected_components(T)))
    epsilon = np.sqrt(8.0 * rho / max(1, (r - 1))) if (r - 1) != 0 else np.sqrt(8.0 * rho)

    def violates_fairness(graph, proc, target, admissible_nodes):
        # no path => no violation yet
        if not nx.has_path(graph, proc, target):
            return False
        # violation if there exists a path with no admissible interior node
        for path in nx.all_simple_paths(graph, source=proc, target=target):
            interior = path[1:-1]
            if not any(v in admissible_nodes for v in interior):
                return True
        return False

    need_fairness = bool(proc_attrs) and bool(target_attrs)

    # Kruskal with DP exponential mechanism over feasible edges
    for _ in range(len(data.domain.attrs) - 1):
        # Non-cycle candidates
        candidates = [e for e in candidates if not ds.connected(*e)]
        if not candidates:
            break

        # Fairness filter (simulate-add like cycle filtering)
        feasible: List[Tuple[str, str]] = []
        for a, b in candidates:
            T.add_edge(a, b)
            ok = True
            if need_fairness:
                for p in proc_attrs:
                    if p not in T:
                        continue
                    for t in target_attrs:
                        if t not in T:
                            continue
                        if violates_fairness(T, p, t, admissible_set):
                            ok = False
                            break
                    if not ok:
                        break
            T.remove_edge(a, b)
            if ok:
                feasible.append((a, b))

        if not feasible:
            break

        wgts = np.array([weights[e] for e in feasible], dtype=float)
        # Prefer larger weights (stronger dependencies)
        idx = exponential_mechanism(wgts, epsilon, sensitivity=1.0, monotonic=True)
        e = feasible[idx]

        T.add_edge(*e)
        ds.merge(*e)

        if len(list(nx.connected_components(T))) == 1:
            break

    print("[INFO] Final edges in the tree:", list(T.edges()))
    return list(T.edges()), proxy_mi_mat

# ----------------------------- CLI (optional) ----------------------------- #

def default_params():
    return {
        "dataset": "data/adult.csv",
        "domain": "data/adult-domain.json",
        "epsilon": 1.0,
        "delta": 1e-9,
        "protected": [],
        "outcome": [],
        "admissible": [],
        "inadmissible": [],
    }

def _parse_list(s):
    if s is None or s == "":
        return []
    parts = [p.strip() for p in s.replace(",", " ").split()]
    return [p for p in parts if p]

if __name__ == "__main__":
    description = "MST-based private synthetic generator (local MBI)."
    formatter = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(description=description, formatter_class=formatter)
    parser.add_argument("--dataset", type=str, help="CSV path for dataset")
    parser.add_argument("--domain", type=str, help="JSON path for domain")
    parser.add_argument("--epsilon", type=float, help="privacy parameter ε")
    parser.add_argument("--delta", type=float, help="privacy parameter δ")
    parser.add_argument("--protected", type=str, help="protected attrs, e.g. 'sex,race'", default="")
    parser.add_argument("--outcome", type=str, help="target attrs, e.g. 'income'", default="")
    parser.add_argument("--admissible", type=str, help="admissible attrs, e.g. 'education,age'", default="")
    parser.add_argument("--inadmissible", type=str, help="inadmissible attrs (unused placeholder)", default="")
    parser.add_argument("--save", type=str, help="path to save synthetic data (CSV)")

    parser.set_defaults(**default_params())
    args = parser.parse_args()

    data = Dataset.load(args.dataset, args.domain)

    ret = MST(
        data,
        args.epsilon,
        args.delta,
        protected=_to_str_list(_parse_list(args.protected)),
        outcome=_to_str_list(_parse_list(args.outcome)),
        admissible=_to_str_list(_parse_list(args.admissible)),
        inadmissible=_to_str_list(_parse_list(args.inadmissible)),
    )

    if not isinstance(ret, dict):
        raise RuntimeError("MST() is expected to return a dict with keys {'est','decode_fn','edges'}.")

    est = ret["est"]
    decode_fn = ret["decode_fn"]
    edges = ret.get("edges", [])

    synth = est.synthetic_data()
    synth = decode_fn(synth)

    if args.save:
        synth.df.to_csv(args.save, index=False)

    errors = []
    for proj in itertools.combinations(data.domain, 2):
        X = data.project(proj).datavector()
        Y = synth.project(proj).datavector()
        Xs = X / max(X.sum(), 1e-12)
        Ys = Y / max(Y.sum(), 1e-12)
        e = 0.5 * np.linalg.norm(Xs - Ys, 1)
        errors.append(e)
    print("Average Error (pairwise):", np.mean(errors))
    if edges:
        print("Edges used by PrivCIG:", edges)
