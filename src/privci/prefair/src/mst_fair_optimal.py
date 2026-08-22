import numpy as np
from .prefair_mbi import FactoredInference, Dataset, Domain
from scipy import sparse
from disjoint_set import DisjointSet
import networkx as nx
import itertools
from ..mechanisms.cdp2adp import cdp_rho
from scipy.special import logsumexp
import argparse
import math
import heapq
import copy
from typing import Any, Dict, List, Optional, Tuple
from ...ppgm.mechanisms import mst as vanilla_mst

"""
PreFair (optimal) — fair MST selection via best-first search (heap).

UPDATED:
- MST(...) returns a dict: {"est", "undo_fn", "edges"}
- CLI accepts --outcome, --admissible, --protected
- Minor safety guards, and a small bug fix in the duplicate-state check
"""


# ----------------------------- Public API ----------------------------- #

def MST(
    data: Dataset,
    epsilon: float,
    delta: float,
    outcome: List[str],
    admissible: List[str],
    protected: List[str],
) -> Dict[str, Any]:
    """
    Args:
        data:        MBI-like Dataset
        epsilon, delta: DP parameters
        outcome:     list[str] of target attributes
        admissible:  list[str] of attributes allowed on any protected→outcome path
        protected:   list[str] of protected attributes

    Returns:
        {
          "est":     estimator (FactoredInference output on the compressed domain),
          "undo_fn": function to map compressed synthetic -> original domain,
          "edges":   list[(u, v)] final fair MST edges
        }
    """
    outcome = list(outcome or [])
    admissible = list(admissible or [])
    protected = list(protected or [])

    rho = cdp_rho(epsilon, delta)
    sigma = np.sqrt(3.0 / (2.0 * max(rho, 1e-12)))

    # unary cliques & measurements
    cliques = [(col,) for col in data.domain]
    log1 = measure(data, cliques, sigma)

    # compress domain & re-express unary measurements
    data_c, log1_c, undo_compress_fn = compress_domain(data, log1)

    # optimal fair edge selection on compressed domain
    edges, proxy_mi_mat = select(
        data_c,
        rho / 3.0,
        log1_c,
        outcome=outcome,
        admissible=admissible,
        protected=protected,
    )

    # Step 4/5 (shared with MST/PrivCIG):
    # Re-fit distribution using the exact MST-style measurement + reconstruction path.
    common_cliques = [(col,) for col in data.domain]
    common_log1 = vanilla_mst.measure(data, common_cliques, sigma)
    data_common_c, common_log1_c, undo_common_fn = vanilla_mst.compress_domain(data, common_log1)
    common_log2 = vanilla_mst.measure(data_common_c, edges, sigma)
    est = vanilla_mst.estimation.mirror_descent(
        data_common_c.domain,
        common_log1_c + common_log2,
        iters=10000,
    )

    return {
        "est": est,
        "undo_fn": undo_common_fn,
        "edges": list(edges),
        "proxy_mi_mat": proxy_mi_mat,
    }


# ----------------------------- Measurements ----------------------------- #

def measure(data: Dataset, cliques, sigma, weights=None):
    if cliques is None or len(cliques) == 0:
        return []
    if weights is None:
        weights = np.ones(len(cliques))
    weights = np.array(weights, dtype=float)
    wn = np.linalg.norm(weights)
    weights = weights / (wn if wn > 0 else 1.0)

    measurements = []
    for proj, wgt in zip(cliques, weights):
        x = data.project(proj).datavector()
        scale = sigma / max(wgt, 1e-12)
        y = x + np.random.normal(loc=0.0, scale=scale, size=x.size)
        Q = sparse.eye(x.size)
        measurements.append((Q, y, scale, proj))
    return measurements


# ----------------------------- Compression ----------------------------- #

def compress_domain(data, measurements):
    supports = {}
    new_measurements = []
    for Q, y, sigma, proj in measurements:
        col = proj[0]
        sup = (y >= 3.0 * sigma)
        supports[col] = sup
        if sup.sum() == y.size:
            new_measurements.append((Q, y, sigma, proj))
        else:  # need to re-express measurement over the new domain
            y2 = np.append(y[sup], y[~sup].sum())
            I2 = np.ones(y2.size)
            denom = np.sqrt(max(y.size - y2.size + 1.0, 1.0))
            I2[-1] = 1.0 / denom
            y2[-1] /= denom
            I2 = sparse.diags(I2)
            new_measurements.append((I2, y2, sigma, proj))
    undo_compress_fn = lambda d: reverse_data(d, supports)
    return transform_data(data, supports), new_measurements, undo_compress_fn


# ----------------------------- Optimal fair selection ----------------------------- #

def exponential_mechanism(q, eps, sensitivity, prng=np.random, monotonic=False):
    """
    (Kept for parity; not used in optimal search.)
    If used, with monotonic=False treat q as losses (smaller is better).
    """
    q = np.asarray(q, dtype=float)
    if q.size == 0:
        raise ValueError("exponential_mechanism received empty score vector")
    sens = max(sensitivity, 1e-12)
    if monotonic:
        scores = (eps / sens) * q
    else:
        scores = -(eps / sens) * q
    probas = np.exp(scores - logsumexp(scores))
    return prng.choice(q.size, p=probas)


def select(
    data: Dataset,
    rho: float,
    measurement_log,
    outcome: List[str],
    admissible: List[str],
    protected: List[str],
    cliques: List[Tuple[str, str]] = [],
) -> Tuple[List[Tuple[str, str]], np.ndarray]:
    """
    Best-first (A*-like) search over MST constructions with a fairness constraint:
    For any protected p and outcome t, every p→t path must include at least one admissible node.

    Returns:
        (edges, proxy_mi_mat)
    """
    engine = FactoredInference(data.domain, iters=1000)
    est = engine.estimate(measurement_log)

    # DP noise scale for edge weights (following your original derivation)
    r = len(data.domain.attrs)
    m = (r * r - r) / 2.0  # number of possible edges
    sigma = math.sqrt(max(rho, 1e-12) / (2.0 * max(m, 1.0)))

    candidates = list(itertools.combinations(data.domain.attrs, 2))

    # Edge "losses": L1 discrepancy + Gaussian noise, clipped at 0
    weights: Dict[Tuple[str, str], float] = {}
    for a, b in candidates:
        xhat = est.project([a, b]).datavector()
        x = data.project([a, b]).datavector()
        w = float(np.linalg.norm(x - xhat, 1) + np.random.normal(0.0, sigma))
        weights[a, b] = max(w, 0.0)

    attrs = list(data.domain.attrs)
    A = len(attrs)
    proxy_mi_mat = np.zeros((A, A), dtype=float)
    idx = {a: i for i, a in enumerate(attrs)}
    for (a, b), w in weights.items():
        i, j = idx[a], idx[b]
        proxy_mi_mat[i, j] = w
        proxy_mi_mat[j, i] = w

    # State: (priority, id(T), T, ds)
    # priority is negative of cumulative weight to use Python's min-heap as max-heap
    T0 = nx.Graph()
    T0.add_nodes_from(data.domain.attrs)
    ds0 = DisjointSet()
    for e in cliques:
        if len(e) == 2:
            T0.add_edge(*e)
            ds0.union(*e)

    heap: List[Tuple[float, int, nx.Graph, DisjointSet]] = []
    heapq.heappush(heap, (0.0, id(T0), T0, ds0))

    def violates_fairness(G: nx.Graph) -> bool:
        adm_set = set(admissible)
        for p in protected:
            if p not in G:
                continue
            for t in outcome:
                if t not in G:
                    continue
                if nx.has_path(G, p, t):
                    path = nx.shortest_path(G, p, t)
                    if not any(node in adm_set for node in path):
                        return True
        return False

    visited_signatures = set()

    while heap:
        negW, _, T, ds = heapq.heappop(heap)
        # goal: spanning tree
        if T.number_of_edges() == T.number_of_nodes() - 1:
            # Ensure fairness
            if not violates_fairness(T):
                return list(T.edges), proxy_mi_mat

        # expand
        avail = [e for e in candidates if not ds.connected(*e)]
        for e in avail:
            W_current = (-negW) + weights[e]  # cumulative positive weight
            T_current = copy.deepcopy(T)
            T_current.add_edge(*e)
            ds_current = copy.deepcopy(ds)
            ds_current.union(*e)

            if violates_fairness(T_current):
                continue

            # avoid pushing duplicate graphs (fix: compare against T_current, not T)
            sig = tuple(sorted(T_current.edges()))
            if sig in visited_signatures:
                continue
            visited_signatures.add(sig)

            heapq.heappush(heap, (-W_current, id(T_current), T_current, ds_current))

    # If no fair tree found, fall back to empty (caller can handle)
    return [], proxy_mi_mat


# ----------------------------- Data transforms ----------------------------- #

def transform_data(data, supports):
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
                mapping[i] = size
        df[col] = df[col].map(mapping)
    newdom = Domain.fromdict(newdom)
    return Dataset(df, newdom)


def reverse_data(data, supports):
    df = data.df.copy()
    newdom = {}
    for col in data.domain:
        support = supports[col]
        mx = int(support.sum())
        newdom[col] = int(support.size)
        idx, extra = np.where(support)[0], np.where(~support)[0]
        mask = (df[col] == mx)
        if extra.size > 0 and mask.any():
            df.loc[mask, col] = np.random.choice(extra, mask.sum())
        df.loc[~mask, col] = idx[df.loc[~mask, col]]
    newdom = Domain.fromdict(newdom)
    return Dataset(df, newdom)


# ----------------------------- CLI ----------------------------- #

def _parse_list(s: Optional[str]) -> List[str]:
    if s is None or s.strip() == "":
        return []
    parts = [p.strip() for p in s.replace(",", " ").split()]
    return [p for p in parts if p]


def default_params():
    params = {}
    params['dataset'] = '../data/adult.csv'
    params['domain'] = '../data/adult-domain.json'
    params['epsilon'] = 1.0
    params['delta'] = 1e-9
    params['degree'] = 2
    params['num_marginals'] = None
    params['max_cells'] = 10000
    params['outcome'] = ""
    params['admissible'] = ""
    params['protected'] = ""
    return params


if __name__ == '__main__':

    description = 'PreFair (optimal) — fair MST via best-first search.'
    formatter = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(description=description, formatter_class=formatter)
    parser.add_argument('--dataset', help='dataset to use')
    parser.add_argument('--domain', help='domain to use')
    parser.add_argument('--epsilon', type=float, help='privacy parameter')
    parser.add_argument('--delta', type=float, help='privacy parameter')

    parser.add_argument('--degree', type=int, help='degree of marginals in workload')
    parser.add_argument('--num_marginals', type=int, help='number of marginals in workload')
    parser.add_argument('--max_cells', type=int, help='maximum number of cells for marginals in workload')

    parser.add_argument('--outcome', type=str, help='target attribute(s), e.g. "income"', default="")
    parser.add_argument('--admissible', type=str, help='admissible attribute(s), e.g. "education,age"', default="")
    parser.add_argument('--protected', type=str, help='protected attribute(s), e.g. "sex,race"', default="")

    parser.add_argument('--save', type=str, help='path to save synthetic data')

    parser.set_defaults(**default_params())
    args = parser.parse_args()

    data = Dataset.load(args.dataset, args.domain)

    # Optional evaluation workload
    workload = list(itertools.combinations(data.domain, args.degree))
    workload = [cl for cl in workload if data.domain.size(cl) <= args.max_cells]
    prng = np.random.RandomState(None)
    if args.num_marginals is not None:
        workload = [workload[i] for i in prng.choice(len(workload), args.num_marginals, replace=False)]

    ret = MST(
        data,
        args.epsilon,
        args.delta,
        outcome=_parse_list(args.outcome),
        admissible=_parse_list(args.admissible),
        protected=_parse_list(args.protected),
    )

    if not isinstance(ret, dict):
        raise RuntimeError("MST() should return a dict with keys {'est','undo_fn','edges'}.")

    est = ret["est"]
    undo_fn = ret["undo_fn"]
    edges = ret.get("edges", [])

    synth = est.synthetic_data()
    synth = undo_fn(synth)

    if args.save is not None:
        synth.df.to_csv(args.save, index=False)

    if workload:
        errors = []
        for proj in workload:
            X = data.project(proj).datavector()
            Y = synth.project(proj).datavector()
            e = 0.5 * np.linalg.norm(
                X / max(X.sum(), 1e-12) - Y / max(Y.sum(), 1e-12), 1
            )
            errors.append(e)
        print('Average Error: ', np.mean(errors))

    if edges:
        print("Edges used by PreFairE:", edges)
