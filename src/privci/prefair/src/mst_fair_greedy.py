import numpy as np
from .prefair_mbi import FactoredInference, Dataset, Domain
from scipy import sparse
from disjoint_set import DisjointSet
import networkx as nx
import itertools
from ..mechanisms.cdp2adp import cdp_rho
from scipy.special import logsumexp
import argparse
from ...ppgm.mechanisms import mst as vanilla_mst

"""
PreFair (greedy) MST-style mechanism with admissibility constraint.

UPDATED:
- MST(...) now returns a dict: {"est", "undo_fn", "edges"}
- Exponential mechanism treats inputs as LOSSES (smaller is better)
- CLI takes --outcome and --admissible (comma/space separated)
"""


# ----------------------------- Public API ----------------------------- #

def MST(data, epsilon, delta, outcome, admissible):
    """
    Args:
        data: MBI-like Dataset
        epsilon, delta: DP parameters
        outcome: list[str] (target attributes)
        admissible: list[str] (attributes allowed on paths to outcome)
    Returns:
        {
          "est": estimator (FactoredInference result),
          "undo_fn": function to map compressed synthetic -> original domain,
          "edges": list[(u, v)] final fair MST edges
        }
    """
    outcome = list(outcome or [])
    admissible = set(admissible or [])

    rho = cdp_rho(epsilon, delta)
    sigma = np.sqrt(3.0 / (2.0 * max(rho, 1e-12)))

    # unary cliques & measurements
    cliques = [(col,) for col in data.domain]
    log1 = measure(data, cliques, sigma)

    # compress domain & re-express unary measurements
    data_c, log1_c, undo_compress_fn = compress_domain(data, log1)

    # select pairwise cliques (fair tree) on compressed domain
    edges, proxy_mi_mat = select(data_c, rho / 3.0, log1_c, outcome, admissible)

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

    # Return structured payload
    return {
        "est": est,
        "undo_fn": undo_common_fn,
        "edges": list(edges),
        "proxy_mi_mat": proxy_mi_mat,
    }


# ----------------------------- Measurements ----------------------------- #

def measure(data, cliques, sigma, weights=None):
    if cliques is None or len(cliques) == 0:
        return []
    if weights is None:
        weights = np.ones(len(cliques), dtype=float)
    weights = np.asarray(weights, dtype=float)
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
    """
    Compress each unary by grouping low-support categories into an 'other' bucket.
    Re-express the measurement over the new unary domain using a diagonal scaling.
    """
    supports = {}
    new_measurements = []
    for Q, y, sigma, proj in measurements:
        col = proj[0]
        sup = y >= 3.0 * sigma
        supports[col] = sup
        if sup.sum() == y.size:
            new_measurements.append((Q, y, sigma, proj))
        else:
            y2 = np.append(y[sup], y[~sup].sum())
            I2 = np.ones(y2.size)
            denom = np.sqrt(max(y.size - y2.size + 1.0, 1.0))
            I2[-1] = 1.0 / denom
            y2[-1] /= denom
            I2 = sparse.diags(I2)
            new_measurements.append((I2, y2, sigma, proj))
    undo_compress_fn = lambda d: reverse_data(d, supports)
    return transform_data(data, supports), new_measurements, undo_compress_fn


# ----------------------------- Fair MST selection ----------------------------- #

def exponential_mechanism(q, eps, sensitivity, prng=np.random, monotonic=False):
    """
    Exponential mechanism over q.
    If monotonic=False (default), q is treated as losses (smaller is better).
    """
    q = np.asarray(q, dtype=float)
    if q.size == 0:
        raise ValueError("exponential_mechanism received empty score vector")
    sens = max(sensitivity, 1e-12)
    if monotonic:
        scores = (eps / sens) * q
    else:
        scores = -(eps / sens) * q  # prefer smaller losses
    probas = np.exp(scores - logsumexp(scores))
    return prng.choice(q.size, p=probas)


def select(data, rho, measurement_log, outcome, admissible, cliques=[]):
    """
    Greedy fair MST selection:
      - Removes any candidate edge (a,b) that directly connects outcome to a non-admissible attribute.
      - Builds a tree via an exponential mechanism over pairwise losses.
        Returns:
            (edges, proxy_mi_mat)
    """
    engine = FactoredInference(data.domain, iters=1000)
    est = engine.estimate(measurement_log)

    candidates = list(itertools.combinations(data.domain.attrs, 2))

    # Filter out edges that directly connect an outcome attribute to a non-admissible one
    to_remove = []
    for a, b in candidates:
        if (a in outcome and b not in admissible) or (b in outcome and a not in admissible):
            to_remove.append((a, b))
    for pair in to_remove:
        # guard if already filtered elsewhere
        if pair in candidates:
            candidates.remove(pair)

    # Losses: L1 between estimated and true pairwise marginals
    weights = {}
    for a, b in candidates:
        xhat = est.project([a, b]).datavector()
        x = data.project([a, b]).datavector()
        weights[a, b] = float(np.linalg.norm(x - xhat, 1))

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
    ds = DisjointSet()

    # Seed with provided cliques
    for e in cliques:
        if len(e) == 2:
            T.add_edge(*e)
            ds.union(*e)

    r = len(list(nx.connected_components(T)))
    merges_needed = max(r - 1, 0)
    eps_denom = (r - 1) if (r - 1) > 0 else 1
    epsilon = np.sqrt(8.0 * rho / eps_denom)

    for _ in range(merges_needed):
        avail = [e for e in candidates if not ds.connected(*e)]
        if not avail:
            break
        wgts = np.array([weights[e] for e in avail], dtype=float)
        idx = exponential_mechanism(wgts, epsilon, sensitivity=1.0, monotonic=True)
        e = avail[idx]
        T.add_edge(*e)
        ds.union(*e)

    return list(T.edges), proxy_mi_mat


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

def _parse_list(s: str) -> list:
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
    return params


if __name__ == '__main__':

    description = 'PreFair (greedy) fair MST with admissibility constraint.'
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
        print("Edges used by PreFairG:", edges)
