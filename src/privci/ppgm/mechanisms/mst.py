import numpy as np
from ..src.mbi import estimation, Dataset, Domain, LinearMeasurement
from scipy import sparse
from scipy.sparse.linalg import LinearOperator
from scipy.cluster.hierarchy import DisjointSet
import networkx as nx
import itertools
from .cdp2adp import cdp_rho
from scipy.special import logsumexp
import argparse

"""
Generalized MST mechanism (NIST 2018-inspired), dataset-agnostic.

Changes (updated):
- MST(...) now returns a dict: {"est", "undo_fn", "edges", "proxy_mi_mat"}
- Exponential mechanism prefers smaller losses (when monotonic=False)
- Safer guards for division-by-zero
- 'proxy_mi_mat' captures the pairwise scores used for MST selection
  (here: L1 loss between true and estimated pairwise marginals).
"""


# ----------------------------- Public API ----------------------------- #

def MST(data: Dataset, epsilon: float, delta: float):
  """
  Train the MST mechanism and return:
    {
      "est": <estimator on compressed domain>,
      "undo_fn": <function mapping compressed synthetic -> original domain>,
      "edges": [ (attr_i, attr_j), ... ],        # final tree edges
      "proxy_mi_mat": np.ndarray (A x A)         # scores used to select edges
    }

  Note: 'proxy_mi_mat' is *not* mutual information; it's the pairwise
  loss (L1 distance between true and estimated pairwise marginals)
  that the DP Kruskal-like procedure optimizes over. We expose it so
  callers can debug why the DP MST prefers different edges than the
  true MI-based Chow–Liu tree.
  """
  rho = cdp_rho(epsilon, delta)
  sigma = np.sqrt(3.0 / (2.0 * max(rho, 1e-12)))

  # unary cliques & measurements
  cliques = [(col,) for col in data.domain]
  log1 = measure(data, cliques, sigma)

  # compress domain & re-express unary measurements
  data_c, log1_c, undo_compress_fn = compress_domain(data, log1)

  # select pairwise cliques (tree) on compressed domain
  # NOTE: 'proxy_mi_mat' here is actually the loss matrix over pairs.
  edges, proxy_mi_mat = select(data_c, rho / 3.0, log1_c)

  # pairwise measurements
  log2 = measure(data_c, edges, sigma)

  # reconstruction
  est = estimation.mirror_descent(data_c.domain, log1_c + log2, iters=10000)

  # return structured payload
  return {
    "est": est,
    "undo_fn": undo_compress_fn,
    "edges": list(edges),
    "proxy_mi_mat": proxy_mi_mat,
  }


# ----------------------------- Measurements ----------------------------- #

def measure(data: Dataset, cliques, sigma, weights=None):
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
    # Default LinearMeasurement form (no custom query)
    measurements.append(LinearMeasurement(y, proj, scale))
  return measurements


# ----------------------------- Compression ----------------------------- #

def compress_domain(data: Dataset, measurements):
  """
  Compress each unary by grouping low-support categories into an 'other' bucket.
  Re-express the measurement over the new unary domain using an identity-like query.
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
      denom = np.sqrt(max(y.size - y2.size + 1.0, 1.0))
      I2[-1] = 1.0 / denom
      y2[-1] /= denom
      # Re-express via multiplicative scaling on mu (temporary hack compatible with prior code)
      query = (lambda I2: lambda mu: mu * I2)(I2)
      new_measurements.append(LinearMeasurement(y2, M.clique, M.stddev, query=query))
  undo_compress_fn = lambda d: reverse_data(d, supports)
  return transform_data(data, supports), new_measurements, undo_compress_fn


def transform_data(data: Dataset, supports):
  df = data.df.copy()
  newdom = {}
  for col in data.domain:
    support = supports[col]
    size = int(support.sum())
    # +1 bucket when compressed
    newdom[col] = size if size == support.size else (size + 1)
    mapping = {}
    idx = 0
    for i in range(support.size):
      if support[i]:
        mapping[i] = idx
        idx += 1
      else:
        mapping[i] = size  # collapsed 'other'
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


# ----------------------------- Edge selection ----------------------------- #

def exponential_mechanism(q, eps, sensitivity, prng=np.random, monotonic: bool = False):
  """
  Exponential mechanism over scores q.
  If monotonic=False (default), we interpret q as *losses* (smaller is better), so we negate.
  If monotonic=True, we prefer larger values in q.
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


def select(data: Dataset, rho, measurement_log, cliques=[]):
  """
  DP-aware Kruskal-like selection using an exponential mechanism over edge losses.

  Returns:
    edges:        list of (u, v) pairs (the final tree)
    proxy_mi_mat: np.ndarray (A x A) of scores used to select edges
                  (here: L1 loss between true and estimated pairwise marginals).
                  The ordering matches data.domain.attrs.
  """
  # Fit a quick model to estimate pairwise discrepancies (losses)
  est = estimation.mirror_descent(data.domain, measurement_log, iters=2500)

  # Candidate edges and their losses (L1 between estimated and true pairwise)
  weights = {}
  attrs = list(data.domain.attrs)
  candidates = list(itertools.combinations(attrs, 2))
  for a, b in candidates:
    xhat = est.project([a, b]).datavector()
    x = data.project([a, b]).datavector()
    weights[a, b] = float(np.linalg.norm(x - xhat, 1))

  # Build a symmetric matrix of these scores for debugging/logging.
  A = len(attrs)
  proxy_mi_mat = np.zeros((A, A), dtype=float)
  idx = {a: i for i, a in enumerate(attrs)}
  for (a, b), w in weights.items():
    i, j = idx[a], idx[b]
    proxy_mi_mat[i, j] = w
    proxy_mi_mat[j, i] = w

  T = nx.Graph()
  T.add_nodes_from(attrs)
  ds = DisjointSet(attrs)

  # Seed with any pre-existing cliques
  for e in cliques:
    if len(e) == 2:
      T.add_edge(*e)
      ds.merge(*e)

  # Number of connected components
  r = len(list(nx.connected_components(T)))
  merges_needed = max(r - 1, 0)
  eps_denom = (r - 1) if (r - 1) > 0 else 1
  epsilon = np.sqrt(8.0 * rho / eps_denom)

  for _ in range(merges_needed):
    avail = [e for e in candidates if not ds.connected(*e)]
    if not avail:
      break
    wgts = np.array([weights[e] for e in avail], dtype=float)
    # idx_choice = exponential_mechanism(wgts, epsilon, sensitivity=1.0, monotonic=False)
    idx_choice = exponential_mechanism(wgts, epsilon, sensitivity=1.0, monotonic=True)
    e = avail[idx_choice]
    T.add_edge(*e)
    ds.merge(*e)

  return list(T.edges), proxy_mi_mat


# ----------------------------- CLI ----------------------------- #

def default_params():
  """
  Return default parameters to run this program
  """
  params = {}
  params["dataset"] = "../data/adult.csv"
  params["domain"] = "../data/adult-domain.json"
  params["epsilon"] = 1.0
  params["delta"] = 1e-9
  params["degree"] = 2
  params["num_marginals"] = None
  params["max_cells"] = 10000
  return params


if __name__ == "__main__":
  description = "MST-based private synthetic generator (site-packages MBI)."
  formatter = argparse.ArgumentDefaultsHelpFormatter
  parser = argparse.ArgumentParser(description=description, formatter_class=formatter)
  parser.add_argument("--dataset", help="dataset to use")
  parser.add_argument("--domain", help="domain to use")
  parser.add_argument("--epsilon", type=float, help="privacy parameter")
  parser.add_argument("--delta", type=float, help="privacy parameter")

  parser.add_argument("--degree", type=int, help="degree of marginals in workload")
  parser.add_argument("--num_marginals", type=int, help="number of marginals in workload")
  parser.add_argument("--max_cells", type=int, help="maximum number of cells for marginals in workload")

  parser.add_argument("--save", type=str, help="path to save synthetic data")

  parser.set_defaults(**default_params())
  args = parser.parse_args()

  data = Dataset.load(args.dataset, args.domain)

  # training
  ret = MST(data, args.epsilon, args.delta)
  if not isinstance(ret, dict):
    raise RuntimeError("MST() should return a dict with keys {'est','undo_fn','edges','proxy_mi_mat'}.")

  est = ret["est"]
  undo_fn = ret["undo_fn"]
  edges = ret.get("edges", [])
  proxy_mi_mat = ret.get("proxy_mi_mat", None)

  synth = est.synthetic_data()
  synth = undo_fn(synth)

  if args.save is not None:
    synth.df.to_csv(args.save, index=False)

  # evaluation (optional)
  workload = list(itertools.combinations(data.domain, args.degree))
  workload = [cl for cl in workload if data.domain.size(cl) <= args.max_cells]
  if args.num_marginals is not None and len(workload) > 0:
    prng = np.random.RandomState(None)
    workload = [workload[i] for i in prng.choice(len(workload), args.num_marginals, replace=False)]

  if workload:
    errors = []
    for proj in workload:
      X = data.project(proj).datavector()
      Y = synth.project(proj).datavector()
      e = 0.5 * np.linalg.norm(X / max(X.sum(), 1e-12) - Y / max(Y.sum(), 1e-12), 1)
      errors.append(e)
    print("Average Error: ", np.mean(errors))
  if edges:
    print("Edges used by MST:", edges)
  if proxy_mi_mat is not None:
    print("Proxy MI / loss matrix shape:", proxy_mi_mat.shape)
