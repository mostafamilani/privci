#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import re
import warnings

print(f"[DEBUG] Python executable: {sys.executable}")
print(f"[DEBUG] sys.path: {sys.path}")
try:
    import ot
    print("[DEBUG] POT (ot) import: SUCCESS")
except Exception as e:
    print(f"[DEBUG] POT (ot) import: FAILED ({e})")

import itertools
import json
import math
import os
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd

# ========= Optional deps (handled softly) =========
try:
    import torch
    TORCH_AVAILABLE = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
except Exception:
    TORCH_AVAILABLE = False
    device = None

try:
    import ot  # POT: Python Optimal Transport
    OT_AVAILABLE = True
except Exception:
    OT_AVAILABLE = False

try:
    from scipy.stats import chi2_contingency
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

# ---- Wasserstein memory/accuracy tradeoff knobs ----
MAX_WASSERSTEIN_SUPPORT = 2000
WASSERSTEIN_TAIL_MASS = 1e-3

# ---- Wasserstein numerical stability knobs ----
WASS_EPS = 1e-12          # smoothing for p/q
WASS_REG = 5e-2           # bigger reg => more stable sinkhorn
WASS_MAXITER = 2000
WASS_STOPTHR = 1e-9
WASS_FALLBACK_EMD2 = True # if sinkhorn fails, try exact emd2

# ========= ML stack =========
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


# ------------------- flat filename helpers -------------------

def method_to_slug(method_name: str) -> str:
    """'PreFairE' -> 'prefaire', 'PreFairG' -> 'prefairg', 'MST' -> 'mst'."""
    return ''.join(ch for ch in method_name.lower() if ch.isalnum())


def eps_to_token(eps) -> str:
    """
    Integers untouched ('1', '10'); decimals replace '.' with '-' ('0.1'->'0-1').
    """
    if eps is None:
        return None
    v = float(eps)
    if abs(v - int(v)) < 1e-12:
        return str(int(v))
    # IMPORTANT: keep python's float string stable enough; replace dot with dash.
    return str(eps).replace('.', '-')


def train_filename(dataset: str, fold: int) -> str:
    return f"{dataset}-{fold}-train.csv"


def test_filename(dataset: str, fold: int) -> str:
    return f"{dataset}-{fold}-test.csv"


def _as_str_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def _unique_keep_order(cols: List[str]) -> List[str]:
    return list(dict.fromkeys(cols))


def synth_filename(dataset: str, fold: int, method_name: str, eps) -> str:
    """
    Standard synthetic filename, e.g. adult-1-prefairg-e1.csv.
    NOTE: PrivCIR is handled specially.
    """
    slug = method_to_slug(method_name)
    etok = eps_to_token(eps)
    return f"{dataset}-{fold}-{slug}-e{etok}.csv" if etok is not None else f"{dataset}-{fold}-{slug}.csv"


def degree_from_filename(fname: str) -> float:
    try:
        after = fname.split("-deg", 1)[1]
        token = after.split("-e", 1)[0]
        return float(token)
    except Exception:
        return float("nan")


def ci_strength_from_filename(fname: str) -> float:
    try:
        if "-ci" in fname:
            after = fname.split("-ci", 1)[1]
        elif "-cmi" in fname:
            after = fname.split("-cmi", 1)[1]
        else:
            return float("nan")

        if "-lam" in after:
            token = after.split("-lam", 1)[0]
        else:
            token = after.rsplit(".", 1)[0]

        return float(token.replace("-", "."))
    except Exception:
        return float("nan")


def lambda_from_filename(fname: str) -> float:
    try:
        after = fname.split("-lam", 1)[1]
        token = after.rsplit(".", 1)[0]
        return float(token.replace("-", "."))
    except Exception:
        return float("nan")


# ------------------- PrivCIR robust filename parsing -------------------

# Accept both:
#  adult-3-privcir-deg250-e0-1-cmi0-1-lam0.csv
#  adult-3-privcir-deg250-e1-cmi0-1-lam0.csv
#  adult-3-privcir-deg250-e1-ci0-1.csv
#  ... with/without lam, cmi/ci
PRIVCIR_RE = re.compile(
    r"^(?P<ds>.+?)-(?P<fold>\d+)-privcir-"
    r"deg(?P<deg>[0-9]+(?:\.[0-9]+)?)"
    r"-e(?P<eps>[0-9]+(?:-[0-9]+)*)"
    r"(?:-(?P<citag>cmi|ci)(?P<ci>[0-9]+(?:-[0-9]+)*))?"
    r"(?:-lam(?P<lam>[0-9]+(?:-[0-9]+)*))?"
    r"\.csv$"
)

def parse_privcir_filename(fname: str) -> Optional[Dict[str, Any]]:
    m = PRIVCIR_RE.match(fname)
    if not m:
        return None
    gd = m.groupdict()

    def tok_to_float(tok: Optional[str]) -> float:
        if tok is None:
            return float("nan")
        return float(tok.replace("-", "."))

    return {
        "ds": gd["ds"],
        "fold": int(gd["fold"]),
        "deg": float(gd["deg"]) if gd["deg"] is not None else float("nan"),
        "eps_token": gd["eps"],                 # keep token form for matching
        "ci_strength": tok_to_float(gd.get("ci")),
        "lambda_max": tok_to_float(gd.get("lam")),
        "ci_tag": gd.get("citag"),
    }


# ------------------- General robust filename parsing (ALL NON-PRIVCIR) -------------------

# Accept BOTH eps formats in filenames:
#   e0-1  OR  e0.1  OR  e1  OR  e10
# Also accept files with no epsilon token (rare), e.g., adult-1-mst.csv
GENERAL_SYNTH_RE = re.compile(
    r"^(?P<ds>.+?)-(?P<fold>\d+)-(?P<slug>[a-z0-9]+)"
    r"(?:-e(?P<eps>(?:[0-9]+(?:[-.][0-9]+)*)+))?"
    r"\.csv$",
    re.IGNORECASE
)

def _normalize_eps_token(tok: Optional[str]) -> Optional[str]:
    if tok is None:
        return None
    return tok.replace(".", "-")

def parse_general_synth_filename(fname: str) -> Optional[Dict[str, Any]]:
    """
    Parses non-PrivCIR synthetic filenames like:
      adult-5-mst-e0-1.csv
      adult-5-mst-e0.1.csv
      adult-5-prefaire-e1.csv
      adult-5-prefairg.csv
    Returns:
      ds, fold, slug, eps_token (normalized to dash form, e.g., '0-1')
    """
    if "privcir" in fname.lower():
        return None
    m = GENERAL_SYNTH_RE.match(fname)
    if not m:
        return None
    gd = m.groupdict()
    return {
        "ds": gd["ds"],
        "fold": int(gd["fold"]),
        "slug": gd["slug"].lower(),
        "eps_token": _normalize_eps_token(gd.get("eps")),
    }

def build_synth_index(ds_dir: str, ds_key: str, fold: int) -> Dict[Tuple[str, Optional[str]], List[str]]:
    """
    Build an index for quick robust matching:
      (slug, eps_token) -> [filenames...]
    """
    idx: Dict[Tuple[str, Optional[str]], List[str]] = {}
    try:
        for fname in os.listdir(ds_dir):
            if not fname.lower().endswith(".csv"):
                continue
            info = parse_general_synth_filename(fname)
            if info is None:
                continue
            if info["ds"] != ds_key or info["fold"] != fold:
                continue
            key = (info["slug"], info["eps_token"])
            idx.setdefault(key, []).append(fname)
    except FileNotFoundError:
        return {}

    # deterministic ordering
    for k in list(idx.keys()):
        idx[k].sort()
    return idx


# ------------------- fidelity metrics -------------------

def kl_divergence(p_dist, q_dist, epsilon=1e-12):
    if isinstance(p_dist, dict) and isinstance(q_dist, dict):
        keys = list(set(p_dist.keys()) | set(q_dist.keys()))
        if not keys:
            return 0.0
        p = np.array([float(p_dist.get(k, 0.0)) for k in keys], dtype=np.float64) + epsilon
        q = np.array([float(q_dist.get(k, 0.0)) for k in keys], dtype=np.float64) + epsilon
        p /= p.sum() if p.sum() > 0 else 1.0
        q /= q.sum() if q.sum() > 0 else 1.0
        return float(np.sum(p * np.log(p / q)))

    p = np.array(p_dist, dtype=np.float64) + epsilon
    q = np.array(q_dist, dtype=np.float64) + epsilon
    p /= p.sum() if p.sum() > 0 else 1.0
    q /= q.sum() if q.sum() > 0 else 1.0
    return float(np.sum(p * np.log(p / q)))


def total_variation(p_dist, q_dist):
    if isinstance(p_dist, dict) and isinstance(q_dist, dict):
        keys = list(set(p_dist.keys()) | set(q_dist.keys()))
        if not keys:
            return 0.0
        p = np.array([float(p_dist.get(k, 0.0)) for k in keys], dtype=np.float64)
        q = np.array([float(q_dist.get(k, 0.0)) for k in keys], dtype=np.float64)
        if p.sum() > 0:
            p = p / p.sum()
        if q.sum() > 0:
            q = q / q.sum()
        return float(0.5 * np.sum(np.abs(p - q)))

    p = np.array(p_dist, dtype=np.float64)
    q = np.array(q_dist, dtype=np.float64)
    if p.sum() > 0:
        p = p / p.sum()
    if q.sum() > 0:
        q = q / q.sum()
    return float(0.5 * np.sum(np.abs(p - q)))


def _truncate_support_for_wasserstein(
    p: np.ndarray,
    q: np.ndarray,
    domain_array: np.ndarray,
    max_support: int = MAX_WASSERSTEIN_SUPPORT,
    tail_mass: float = WASSERSTEIN_TAIL_MASS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert p.shape == q.shape == (domain_array.shape[0],)

    n = len(p)
    if n <= max_support:
        return p, q, domain_array

    mass = p + q
    if mass.sum() <= 0:
        return p, q, domain_array

    idx_sorted = np.argsort(mass)[::-1]
    cumulative = np.cumsum(mass[idx_sorted])

    cutoff_mass = (1.0 - tail_mass) * cumulative[-1]
    k = np.searchsorted(cumulative, cutoff_mass) + 1
    k = min(k, max_support)

    keep_idx = idx_sorted[:k]

    p_new = p[keep_idx]
    q_new = q[keep_idx]
    X_new = domain_array[keep_idx]

    ps = p_new.sum()
    qs = q_new.sum()
    if ps > 0:
        p_new = p_new / ps
    if qs > 0:
        q_new = q_new / qs

    return p_new, q_new, X_new


def wasserstein_discrete(p_dist, q_dist, domain_array):
    """
    Stable Wasserstein-1 via Sinkhorn, with smoothing and fallback.
    """
    if not OT_AVAILABLE:
        raise RuntimeError("POT (ot) is required for 'w' distance.")

    p = np.array(p_dist, dtype=np.float64)
    q = np.array(q_dist, dtype=np.float64)

    if p.sum() > 0:
        p = p / p.sum()
    if q.sum() > 0:
        q = q / q.sum()

    n = len(p)
    if n == 0 or n != len(q) or n != len(domain_array):
        return float("nan")

    if np.allclose(p, q, atol=1e-12):
        return 0.0

    # Truncate first (cheaper), then apply smoothing
    if n > MAX_WASSERSTEIN_SUPPORT:
        p, q, domain_array = _truncate_support_for_wasserstein(
            p, q, np.asarray(domain_array, dtype=np.float64)
        )
        n = len(p)
        if n == 0:
            return float("nan")
        if n == 1:
            return 0.0

    # Smooth p, q to avoid zeros that break Sinkhorn internals
    p = np.clip(p, WASS_EPS, None)
    q = np.clip(q, WASS_EPS, None)
    p = p / p.sum()
    q = q / q.sum()

    # Ground metric
    if TORCH_AVAILABLE:
        X = torch.from_numpy(np.asarray(domain_array, dtype=np.float64)).float().to(device)
        M = torch.cdist(X, X, p=2).cpu().numpy().astype(np.float64)
    else:
        X = np.asarray(domain_array, dtype=np.float64)
        diffs = X[:, None, :] - X[None, :, :]
        M = np.sqrt((diffs ** 2).sum(axis=2))

    # Scale cost to improve numeric conditioning
    pos = M[M > 0]
    scale = float(np.median(pos)) if pos.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.max(M)) if np.max(M) > 0 else 1.0
    M = M / (scale + 1e-12)

    reg = WASS_REG

    # Sinkhorn with warnings captured
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        try:
            val = ot.sinkhorn2(p, q, M, reg, numItermax=WASS_MAXITER, stopThr=WASS_STOPTHR)
            val = float(val)
            if not np.isfinite(val):
                raise FloatingPointError("sinkhorn2 returned non-finite")
            return val
        except Exception:
            if WASS_FALLBACK_EMD2:
                try:
                    val2 = ot.emd2(p, q, M)
                    val2 = float(val2)
                    return val2 if np.isfinite(val2) else float("nan")
                except Exception:
                    return float("nan")
            return float("nan")


def wasserstein_sparse(p_dist: Dict[Any, float], q_dist: Dict[Any, float]) -> float:
    keys = list(set(p_dist.keys()) | set(q_dist.keys()))
    if not keys:
        return 0.0

    domain_array = np.array(keys, dtype=np.float64)
    p = np.array([float(p_dist.get(k, 0.0)) for k in keys], dtype=np.float64)
    q = np.array([float(q_dist.get(k, 0.0)) for k in keys], dtype=np.float64)
    return wasserstein_discrete(p, q, domain_array)


def get_fidelity_fn(name):
    name = name.lower()
    if name == "kl":
        return lambda p, q, grid: kl_divergence(p, q)
    if name in ("tvd", "tv"):
        return lambda p, q, grid: total_variation(p, q)
    if name in ("w", "wasserstein"):
        return lambda p, q, grid: wasserstein_sparse(p, q) if isinstance(p, dict) and isinstance(q, dict) else wasserstein_discrete(p, q, grid)
    raise ValueError(f"Unsupported fidelity metric: {name}")


# ------------------- domain & pmf helpers -------------------

def load_domain_info(domain_json_path):
    with open(domain_json_path, "r") as f:
        return json.load(f)


def _product_domain_card(sizes):
    return list(itertools.product(*[list(range(int(s))) for s in sizes]))


def make_domain_for_cols(dom_info, cols):
    sizes = [int(dom_info[c]) for c in cols]
    return np.array(_product_domain_card(sizes), dtype=np.float64)


def convert_to_dist(df, selected_columns, domain_tuples=None):
    freq = dict(df[selected_columns].value_counts(normalize=True))
    if domain_tuples is None:
        return freq
    return np.array([freq.get(x, 0.0) for x in domain_tuples], dtype=np.float64)


# ------------------- CI: CMI -------------------

def _as_key(seq):
    if isinstance(seq, tuple):
        return seq[0] if len(seq) == 1 else seq
    if isinstance(seq, list):
        return seq[0] if len(seq) == 1 else tuple(seq)
    return seq


def conditional_mutual_information(
    df: pd.DataFrame,
    X: List[str],
    Y: List[str],
    G: List[str],
    laplace: float = 1e-9
) -> float:
    if not X or not Y:
        return float("nan")
    if not G:
        x_key = "__X__"
        y_key = "__Y__"
        tmp = df.copy()
        tmp[x_key] = list(map(tuple, tmp[X].values)) if len(X) > 1 else tmp[X[0]]
        tmp[y_key] = list(map(tuple, tmp[Y].values)) if len(Y) > 1 else tmp[Y[0]]
        ct = pd.crosstab(tmp[x_key], tmp[y_key], dropna=False)
        return _mi_from_table(ct)
    cols_all = X + Y + G
    counts_xyz = df.groupby(cols_all, dropna=False).size().astype(float)
    counts_xg = df.groupby(X + G, dropna=False).size().astype(float)
    counts_yg = df.groupby(Y + G, dropna=False).size().astype(float)
    counts_g = df.groupby(G, dropna=False).size().astype(float)

    N = float(len(df))
    cmi = 0.0
    lenX, lenY = len(X), len(Y)

    for (values_xyz, n_xyz) in counts_xyz.items():
        if not isinstance(values_xyz, tuple):
            values_xyz = (values_xyz,)
        x_vals = values_xyz[:lenX]
        y_vals = values_xyz[lenX: lenX + lenY]
        g_vals = values_xyz[lenX + lenY:]

        key_xg = _as_key(list(x_vals) + list(g_vals))
        key_yg = _as_key(list(y_vals) + list(g_vals))
        key_g = _as_key(list(g_vals))

        n_xg = counts_xg.get(key_xg, 0.0)
        n_yg = counts_yg.get(key_yg, 0.0)
        n_g = counts_g.get(key_g, 0.0)

        p_xyz = (n_xyz + laplace) / (N + laplace)
        p_xg = (n_xg + laplace) / (N + laplace)
        p_yg = (n_yg + laplace) / (N + laplace)
        p_g = (n_g + laplace) / (N + laplace)

        den = p_xg * p_yg
        if den <= 0:
            continue
        cmi += p_xyz * math.log((p_xyz * p_g) / den + 1e-300)

    return float(max(cmi, 0.0))


def _mi_from_table(ct: pd.DataFrame) -> float:
    n = ct.values.sum()
    if n <= 0:
        return 0.0
    px = ct.sum(axis=1).values / n
    py = ct.sum(axis=0).values / n
    pxy = ct.values / n
    mi = 0.0
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            if pxy[i, j] > 0 and px[i] > 0 and py[j] > 0:
                mi += pxy[i, j] * math.log(pxy[i, j] / (px[i] * py[j]))
    return float(max(mi, 0.0))


def cmi_alt_table(df: pd.DataFrame, X: List[str], Y: List[str], G: List[str]) -> Tuple[float, int]:
    if not X or not Y or not G:
        return float("nan"), 0

    df_tmp = df.copy()
    X_key, Y_key, G_key = "__X__", "__Y__", "__G__"
    df_tmp[X_key] = list(map(tuple, df_tmp[X].values)) if len(X) > 1 else df_tmp[X[0]]
    df_tmp[Y_key] = list(map(tuple, df_tmp[Y].values)) if len(Y) > 1 else df_tmp[Y[0]]
    df_tmp[G_key] = list(map(tuple, df_tmp[G].values)) if len(G) > 1 else df_tmp[G[0]]

    N = len(df_tmp)
    if N == 0:
        return 0.0, 0

    cmi = 0.0
    used = 0
    for _, grp in df_tmp.groupby(G_key, dropna=False):
        ct = pd.crosstab(grp[X_key], grp[Y_key])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        mi_g = _mi_from_table(ct)
        pg = len(grp) / N
        cmi += pg * mi_g
        used += 1
    return float(max(cmi, 0.0)), used


def stratified_chi2_pvalue(df: pd.DataFrame, X: List[str], Y: List[str], G: List[str]) -> float:
    if not SCIPY_AVAILABLE or not X or not Y or not G:
        return float("nan")

    df_tmp = df.copy()
    X_key, Y_key, G_key = "__X__", "__Y__", "__G__"
    df_tmp[X_key] = list(map(tuple, df_tmp[X].values)) if len(X) > 1 else df_tmp[X[0]]
    df_tmp[Y_key] = list(map(tuple, df_tmp[Y].values)) if len(Y) > 1 else df_tmp[Y[0]]
    df_tmp[G_key] = list(map(tuple, df_tmp[G].values)) if len(G) > 1 else df_tmp[G[0]]

    pvals = []
    for _, grp in df_tmp.groupby(G_key, dropna=False):
        ct = pd.crosstab(grp[X_key], grp[Y_key])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        try:
            chi2, p, dof, exp = chi2_contingency(ct, correction=False)
            pvals.append(p)
        except Exception:
            continue
    if len(pvals) == 0:
        return float("nan")

    stat = -2.0 * np.sum(np.log(np.clip(pvals, 1e-300, 1.0)))
    df_chi = 2 * len(pvals)
    try:
        from scipy.stats import chi2 as chi2_dist
        return float(chi2_dist.sf(stat, df_chi))
    except Exception:
        return float("nan")


# ------------------- ML & fairness -------------------

def _heuristic_categorical_columns(
    df: pd.DataFrame, cols: List[str], max_unique_for_cat: int = 50
) -> Tuple[List[str], List[str]]:
    cat_cols, num_cols = [], []
    for c in cols:
        s = df[c]
        if s.dtype.name in ("object", "category"):
            cat_cols.append(c)
        else:
            nunq = int(s.nunique(dropna=False))
            if nunq <= max_unique_for_cat:
                cat_cols.append(c)
            else:
                num_cols.append(c)
    return cat_cols, num_cols


def _build_preprocessor(train_df: pd.DataFrame, inputs: List[str]) -> ColumnTransformer:
    cat_cols, num_cols = _heuristic_categorical_columns(train_df, inputs, max_unique_for_cat=50)
    transformers = []
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    if num_cols:
        transformers.append(("num", StandardScaler(with_mean=True, with_std=True), num_cols))
    return ColumnTransformer(transformers, remainder="drop")


def build_model(name: str, preprocessor: ColumnTransformer):
    name = name.lower()
    if name == "lr":
        # Helps when synthetic label distribution is skewed
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    elif name == "svm":
        clf = SVC(probability=True)
    elif name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42, early_stopping=True
        )
    else:
        raise ValueError(f"Unsupported ML model: {name}")
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def compute_fairness_multi(y_true, y_pred, s):
    groups = np.unique(s)
    pos_rate, tpr, fpr = {}, {}, {}
    for g in groups:
        mask = s == g
        if mask.sum() == 0:
            continue
        yp = y_pred[mask]
        yt = y_true[mask]
        pos_rate[g] = float(np.mean(yp == 1))
        tn = np.sum((yp == 0) & (yt == 0))
        fp = np.sum((yp == 1) & (yt == 0))
        fn = np.sum((yp == 0) & (yt == 1))
        tp = np.sum((yp == 1) & (yt == 1))
        tpr[g] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr[g] = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    def max_pair_diff(d: Dict[Any, float]) -> float:
        keys = list(d.keys())
        if len(keys) <= 1:
            return 0.0
        return float(
            max(abs(d[keys[i]] - d[keys[j]]) for i in range(len(keys)) for j in range(i + 1, len(keys)))
        )

    dp = max_pair_diff(pos_rate)
    eod = max_pair_diff(tpr)
    eo = max(max_pair_diff(tpr), max_pair_diff(fpr))
    return dp, eo, eod


def _majority_baseline_acc(y: np.ndarray) -> float:
    vals, counts = np.unique(y, return_counts=True)
    return float(counts.max() / len(y)) if len(y) else float("nan")


def _is_binary_labels(y: np.ndarray) -> bool:
    vals = np.unique(y)
    return len(vals) == 2 and set(vals) <= {0, 1}


def evaluate_ml(train_df, test_df, inputs, label, sensitive, model_names):
    if not model_names:
        return {}

    X_train = train_df[inputs]
    y_train = train_df[label].values
    X_test = test_df[inputs]
    y_test = test_df[label].values
    s_test = test_df[sensitive].values

    # Diagnostics: label distribution (helps explain constant predictions)
    try:
        tr_vals, tr_cnt = np.unique(y_train, return_counts=True)
        te_vals, te_cnt = np.unique(y_test, return_counts=True)
        print(f"[ML] y_train dist: {list(zip(tr_vals.tolist(), tr_cnt.tolist()))}")
        print(f"[ML] y_test  dist: {list(zip(te_vals.tolist(), te_cnt.tolist()))}")
        if _is_binary_labels(y_train):
            pos = float(np.mean(y_train == 1))
            if pos < 0.01:
                print(f"[WARN] Synthetic train has very low positive rate: {pos:.6f} (LR may collapse)")
    except Exception:
        pass

    preprocessor = _build_preprocessor(X_train, inputs)

    results = {}
    num_label_classes = len(np.unique(y_test))
    auc_kwargs = {} if num_label_classes == 2 else dict(multi_class="ovr")

    for m in model_names:
        model = build_model(m, preprocessor)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        try:
            if hasattr(model.named_steps["clf"], "predict_proba"):
                prob = model.predict_proba(X_test)
                if num_label_classes == 2:
                    results[f"auc_{m}"] = float(roc_auc_score(y_test, prob[:, 1]))
                else:
                    results[f"auc_{m}"] = float(roc_auc_score(y_test, prob, **auc_kwargs))
            elif hasattr(model.named_steps["clf"], "decision_function"):
                score = model.decision_function(X_test)
                results[f"auc_{m}"] = float(roc_auc_score(y_test, score, **auc_kwargs))
            else:
                results[f"auc_{m}"] = np.nan
        except Exception:
            results[f"auc_{m}"] = np.nan

        if num_label_classes == 2:
            y_true_bin = y_test
            y_pred_bin = y_pred
        else:
            max_lab = np.max(y_test)
            y_true_bin = (y_test == max_lab).astype(int)
            y_pred_bin = (y_pred == max_lab).astype(int)

        _, eo, _ = compute_fairness_multi(y_true_bin, y_pred_bin, s_test)
        results[f"eo_{m}"] = float(eo)

    return results


# ------------------- MST metadata loader -------------------

def load_mst_metadata(synth_path: str, ds_dir: str, data_root: str) -> Tuple[float, str, float]:
    stem = os.path.splitext(os.path.basename(synth_path))[0]

    candidates = [
        os.path.join(ds_dir, f"{stem}.json"),
        os.path.join(ds_dir, f"{stem}.meta.json"),
        os.path.join(ds_dir, "mst_json", f"{stem}.json"),
        os.path.join(data_root, "mst_json", f"{stem}.json"),
        os.path.join(ds_dir, "mst_meta", f"{stem}.meta.json"),
        os.path.join(data_root, "mst_meta", f"{stem}.meta.json"),
    ]

    for meta_path in candidates:
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)

                mi_sum = meta.get("mst_mi_sum", float("nan"))
                try:
                    mi_sum = float(mi_sum)
                except Exception:
                    mi_sum = float("nan")

                # Compute proxy-score sum from metadata.
                # Priority:
                #   1) Sum explicit per-edge proxy scores when available (proxy_mi / proxyMI / proxy).
                #   2) Fallback to per-edge MI sum when proxy scores are absent.
                #   3) Final fallback to mst_mi_sum.
                def _proxy_like_sum_from_meta(m):
                    try:
                        edges = m.get("edge_mi") or m.get("edges") or m.get("mst_edges") or []
                        if not isinstance(edges, list):
                            return float("nan")

                        proxy_total = 0.0
                        mi_total = 0.0
                        found_proxy = False
                        found_mi = False

                        for e in edges:
                            if not isinstance(e, dict):
                                continue

                            pm = None
                            for k in ("proxy_mi", "proxyMI", "proxy_mi_value", "proxy"):
                                if k in e:
                                    pm = e.get(k)
                                    break
                            if pm is not None:
                                try:
                                    proxy_total += float(pm)
                                    found_proxy = True
                                except Exception:
                                    pass

                            mi_val = e.get("mi")
                            if mi_val is not None:
                                try:
                                    mi_total += float(mi_val)
                                    found_mi = True
                                except Exception:
                                    pass

                        if found_proxy:
                            return float(proxy_total)
                        if found_mi:
                            return float(mi_total)

                        mi_fallback = m.get("mst_mi_sum", float("nan"))
                        try:
                            return float(mi_fallback)
                        except Exception:
                            return float("nan")
                    except Exception:
                        return float("nan")

                proxy_sum = _proxy_like_sum_from_meta(meta)

                meta_str = json.dumps(meta, sort_keys=True)
                return mi_sum, meta_str, proxy_sum
            except Exception as e:
                print(f"[WARN] Failed to load MST metadata from {meta_path}: {e}")
                return float("nan"), "", float("nan")

    return float("nan"), "", float("nan")


# ------------------- unified evaluation per dataset -------------------

def evaluate_dataset(
    cfg,
    ds_key,
    data_root,
    eps_list,
    general_cv,
    fid_metrics,
    rows_accum,
    model_names,
):
    ds_cfg = cfg["datasets"][ds_key]

    outcome_cols = _as_str_list(ds_cfg.get("OUTCOME", []))
    protected_cols = _as_str_list(ds_cfg.get("PROTECTED", []))
    admissible_cols = _as_str_list(ds_cfg.get("ADMISSIBLE", []))
    inadmissible_cols = _as_str_list(ds_cfg.get("INADMISSIBLE", []))

    # Distances must use all attributes relevant to CI constraints.
    fidelity_cols = _unique_keep_order(
        protected_cols + outcome_cols + admissible_cols + inadmissible_cols
    )
    if fid_metrics and not fidelity_cols:
        print(
            f"[WARN] [{ds_key}] No PROTECTED/OUTCOME/ADMISSIBLE/INADMISSIBLE attrs; "
            "fidelity metrics will be skipped."
        )

    # Keep CI evaluation aligned with generation constraints:
    #   OUTCOME ⟂ PROTECTED | ADMISSIBLE
    X = outcome_cols
    Y = protected_cols
    G = admissible_cols
    ci_active = bool(X and Y)

    ml_spec = ds_cfg.get("ML", {})
    label = ml_spec.get("label", None)
    sensitive = ml_spec.get("protected", None)

    # ML should use (admissible + inadmissible + outcome), optionally dropping sensitive.
    ml_inputs_from_constraints = _unique_keep_order(
        admissible_cols + inadmissible_cols + outcome_cols
    )

    ds_dir = os.path.join(data_root, ds_key)

    domain_grid = None
    real_train_dist = None
    if fidelity_cols and fid_metrics:
        domain_grid = None

    methods = cfg.get("general", {}).get("METHOD", [])
    if not methods:
        print(f"[WARN] No methods in general.METHOD; skipping dataset={ds_key}.")
        return

    cv_effective = int(ds_cfg.get("CV", general_cv))

    for fold in range(1, cv_effective + 1):
        real_train_path = os.path.join(ds_dir, train_filename(ds_key, fold))
        real_test_path = os.path.join(ds_dir, test_filename(ds_key, fold))
        if not os.path.isfile(real_train_path) or not os.path.isfile(real_test_path):
            print(f"[WARN] Missing real train/test for dataset={ds_key} fold={fold}; skipping fold.")
            continue

        real_train_df = pd.read_csv(real_train_path)
        real_test_df = pd.read_csv(real_test_path)

        fidelity_cols_effective = [c for c in fidelity_cols if c in real_train_df.columns]
        if fidelity_cols and len(fidelity_cols_effective) != len(fidelity_cols):
            missing = [c for c in fidelity_cols if c not in real_train_df.columns]
            print(f"[WARN] [{ds_key}] Missing fidelity columns in real train split: {missing}")

        if fidelity_cols_effective and fid_metrics:
            real_train_dist = convert_to_dist(real_train_df, fidelity_cols_effective)
        else:
            real_train_dist = None

        # Derive ML feature columns from CI constraints and keep only present columns.
        if label is not None:
            inputs_effective = [c for c in ml_inputs_from_constraints if c in real_train_df.columns]
            if sensitive is not None:
                inputs_effective = [c for c in inputs_effective if c != sensitive]
            if label in inputs_effective:
                inputs_effective = [c for c in inputs_effective if c != label]

            if inputs_effective:
                print(
                    f"[INFO] [{ds_key}] ML inputs (CI-aligned): {inputs_effective}"
                )
            else:
                print(
                    f"[WARN] [{ds_key}] No CI-aligned ML inputs available after filtering columns."
                )
        else:
            inputs_effective = []

        # Build robust index for *all non-PrivCIR* files for this fold once
        synth_index = build_synth_index(ds_dir, ds_key, fold)

        for eps in (eps_list if eps_list else [None]):
            eps_tok_cfg = eps_to_token(eps)

            for method in methods:
                base_slug = method_to_slug(method)

                # ----- Special handling for PrivCIR (kept as-is) -----
                if base_slug == "privcir":
                    etok = eps_to_token(eps)
                    found_any = False

                    matches = []
                    for fname in os.listdir(ds_dir):
                        if not fname.endswith(".csv"):
                            continue
                        if "privcir" not in fname.lower():
                            continue

                        info = parse_privcir_filename(fname)
                        if info is None:
                            continue
                        if info["ds"] != ds_key or info["fold"] != fold:
                            continue
                        if etok is not None and info["eps_token"] != etok:
                            continue

                        matches.append((fname, info))

                    matches.sort(key=lambda t: t[0])

                    for fname, info in matches:
                        synth_path = os.path.join(ds_dir, fname)
                        synth_df = pd.read_csv(synth_path)

                        degree_spec = float(info["deg"])
                        ci_spec = float(info["ci_strength"])
                        lam_spec = float(info["lambda_max"]) if np.isfinite(info["lambda_max"]) else np.nan

                        deg_str = f"{int(degree_spec)}" if abs(degree_spec - int(degree_spec)) < 1e-9 else f"{degree_spec:g}"
                        ci_str = f"{ci_spec:g}" if np.isfinite(ci_spec) else "nan"
                        if not np.isnan(lam_spec):
                            lam_str = f"{lam_spec:g}"
                            method_with_params = f"{method}_deg{deg_str}_ci{ci_str}_lam{lam_str}"
                        else:
                            method_with_params = f"{method}_deg{deg_str}_ci{ci_str}"

                        row = {
                            "dataset": ds_key,
                            "fold": fold,
                            "epsilon": eps,
                            "method": method_with_params,
                            "deg": float(degree_spec),
                            "ci_strength": float(ci_spec) if np.isfinite(ci_spec) else np.nan,
                            "lambda_max": float(lam_spec) if not np.isnan(lam_spec) else np.nan,
                        }

                        mst_sum, mst_meta, mst_proxy = load_mst_metadata(synth_path, ds_dir, data_root)
                        row["mst_mi_sum"] = mst_sum
                        row["mst_meta_json"] = mst_meta
                        row["mst_proxy_mi_sum"] = mst_proxy

                        if fidelity_cols_effective and fid_metrics and (real_train_dist is not None):
                            missing_synth = [c for c in fidelity_cols_effective if c not in synth_df.columns]
                            if missing_synth:
                                print(
                                    f"[WARN] [{ds_key}] Missing fidelity columns in synth file {fname}: {missing_synth}"
                                )
                                synth_dist = None
                            else:
                                synth_dist = convert_to_dist(synth_df, fidelity_cols_effective)
                            for fm in fid_metrics:
                                try:
                                    if synth_dist is None:
                                        val = np.nan
                                    else:
                                        val = get_fidelity_fn(fm)(real_train_dist, synth_dist, domain_grid)
                                except Exception as e:
                                    val = np.nan
                                    if fm in ("w", "wasserstein"):
                                        if not OT_AVAILABLE:
                                            print("[WARN] POT (ot) not installed; 'w' set to NaN.")
                                        else:
                                            print(f"[WARN] Wasserstein failed ({type(e).__name__}): {e}")
                                row[fm.lower()] = float(val) if np.isfinite(val) else np.nan
                                print(
                                    f"Fidelity: ds={ds_key} fold={fold} eps={eps} "
                                    f"method={method_with_params} {fm}={row[fm.lower()]}"
                                )

                        if ci_active:
                            cmi_val = conditional_mutual_information(synth_df, X, Y, G)
                            row["cmi"] = float(cmi_val) if np.isfinite(cmi_val) else np.nan
                            print(
                                f"CI: ds={ds_key} fold={fold} eps={eps} method={method_with_params} "
                                f"cmi={row['cmi']}"
                            )

                        ml_cols_ok = inputs_effective and (label is not None) and (sensitive is not None)
                        if ml_cols_ok and model_names:
                            try:
                                ml_metrics = evaluate_ml(synth_df, real_test_df, inputs_effective, label, sensitive, model_names)
                            except Exception as e:
                                print(
                                    f"[ERROR] ML failed for ds={ds_key} fold={fold} "
                                    f"eps={eps} method={method_with_params}: {e}"
                                )
                                ml_metrics = {}
                                for m in model_names:
                                    for k in ["auc", "eo"]:
                                        ml_metrics[f"{k}_{m}"] = np.nan
                            row.update(ml_metrics)

                        rows_accum.append(row)
                        found_any = True

                    if not found_any:
                        print(f"[WARN] No PrivCIR files found for ds={ds_key} fold={fold} eps={eps}.")
                    continue

                # ----- Robust handling for ALL other methods: scan + parse like PrivCIR -----
                # Find all filenames that match (slug, eps_token)
                key = (base_slug, eps_tok_cfg)
                matches = synth_index.get(key, [])

                # If eps is None, also consider files without eps token
                if eps_tok_cfg is None:
                    matches = synth_index.get((base_slug, None), [])

                if not matches:
                    # Optional debug line (comment out if noisy)
                    # print(f"[DEBUG] No matches for ds={ds_key} fold={fold} slug={base_slug} eps_token={eps_tok_cfg}")
                    continue

                for fname in matches:
                    synth_path = os.path.join(ds_dir, fname)
                    synth_df = pd.read_csv(synth_path)

                    row = {"dataset": ds_key, "fold": fold, "epsilon": eps, "method": method}

                    mst_sum, mst_meta, mst_proxy = load_mst_metadata(synth_path, ds_dir, data_root)
                    row["mst_mi_sum"] = mst_sum
                    row["mst_meta_json"] = mst_meta
                    row["mst_proxy_mi_sum"] = mst_proxy

                    if fidelity_cols_effective and fid_metrics and (real_train_dist is not None):
                        missing_synth = [c for c in fidelity_cols_effective if c not in synth_df.columns]
                        if missing_synth:
                            print(
                                f"[WARN] [{ds_key}] Missing fidelity columns in synth file {fname}: {missing_synth}"
                            )
                            synth_dist = None
                        else:
                            synth_dist = convert_to_dist(synth_df, fidelity_cols_effective)
                        for fm in fid_metrics:
                            try:
                                if synth_dist is None:
                                    val = np.nan
                                else:
                                    val = get_fidelity_fn(fm)(real_train_dist, synth_dist, domain_grid)
                            except Exception:
                                val = np.nan
                                if fm in ("w", "wasserstein") and not OT_AVAILABLE:
                                    print("[WARN] POT (ot) not installed; 'w' set to NaN.")
                            row[fm.lower()] = float(val) if np.isfinite(val) else np.nan
                            print(
                                f"Fidelity: ds={ds_key} fold={fold} eps={eps} "
                                f"method={method} {fm}={row[fm.lower()]}"
                            )

                    if ci_active:
                        cmi_val = conditional_mutual_information(synth_df, X, Y, G)
                        row["cmi"] = float(cmi_val) if np.isfinite(cmi_val) else np.nan
                        print(
                            f"CI: ds={ds_key} fold={fold} eps={eps} method={method} "
                            f"cmi={row['cmi']}"
                        )

                    ml_cols_ok = inputs_effective and (label is not None) and (sensitive is not None)
                    if ml_cols_ok and model_names:
                        try:
                            ml_metrics = evaluate_ml(synth_df, real_test_df, inputs_effective, label, sensitive, model_names)
                        except Exception as e:
                            print(f"[ERROR] ML failed for ds={ds_key} fold={fold} eps={eps} method={method}: {e}")
                            ml_metrics = {}
                            for m in model_names:
                                for k in ["auc", "eo"]:
                                    ml_metrics[f"{k}_{m}"] = np.nan
                        row.update(ml_metrics)

                    rows_accum.append(row)


# ------------------- CSV merge helper -------------------

def merge_into_output(out_csv: str, new_rows: List[Dict[str, Any]], ensure_cols: List[str]):
    key_cols = ["dataset", "epsilon", "fold", "method"]
    df_new = pd.DataFrame(new_rows)

    if os.path.isfile(out_csv):
        df_old = pd.read_csv(out_csv)
        for c in key_cols:
            if c not in df_old.columns:
                df_old[c] = np.nan

        df = pd.merge(df_old, df_new, on=key_cols, how="outer", suffixes=("", "_new"))

        # FIX: row-wise fill (combine_first) so placeholders get completed next run
        for col in list(df.columns):
            if col.endswith("_new"):
                base = col[:-4]
                if base not in df.columns:
                    df[base] = df[col]
                else:
                    df[base] = df[col].combine_first(df[base])
                df.drop(columns=[col], inplace=True)
    else:
        df = df_new

    for c in ensure_cols:
        if c not in df.columns:
            df[c] = np.nan

    front = key_cols
    others = [c for c in df.columns if c not in front]
    df = df[front + others]
    df.to_csv(out_csv, index=False)
    print(f"\nSaved evaluation to: {out_csv}")


# ------------------- CLI -------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Unified evaluation: Fidelity + CI (CMI) + ML & fairness. "
            "Flat filenames, config-driven."
        )
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--datasets", nargs="*", default=None, help="Datasets to run (default: all in config).")
    parser.add_argument("--data_root", default=None, help="Override data root (else general.DATA_ROOT or ./data).")
    parser.add_argument("--eps", type=float, nargs="*", default=None, help="Override epsilon values (else general.EPS).")
    parser.add_argument("--cv", type=int, default=None, help="Override number of folds (else general.CV).")
    parser.add_argument("--out", required=True, help="Output CSV (e.g., results/evaluation_all.csv).")
    args = parser.parse_args()

    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    global MAX_WASSERSTEIN_SUPPORT, WASSERSTEIN_TAIL_MASS
    ws_max_support = cfg.get("general", {}).get("WASSERSTEIN_MAX_SUPPORT", None)
    ws_tail_mass = cfg.get("general", {}).get("WASSERSTEIN_TAIL_MASS", None)
    if ws_max_support is not None:
        try:
            MAX_WASSERSTEIN_SUPPORT = max(1, int(ws_max_support))
        except Exception:
            pass
    if ws_tail_mass is not None:
        try:
            WASSERSTEIN_TAIL_MASS = float(ws_tail_mass)
        except Exception:
            pass
    print(
        f"[INFO] Wasserstein caps: max_support={MAX_WASSERSTEIN_SUPPORT}, "
        f"tail_mass={WASSERSTEIN_TAIL_MASS}"
    )

    data_root = args.data_root or cfg.get("general", {}).get("DATA_ROOT", None)
    if not data_root:
        data_root = os.path.join(os.getcwd(), "data")
        print(f"[INFO] DATA_ROOT not provided; defaulting to {data_root}")
    if not os.path.isdir(data_root):
        raise ValueError(f"DATA_ROOT directory does not exist: {data_root}")

    datasets_cfg = cfg.get("datasets", {}) or {}
    all_datasets = list(datasets_cfg.keys())
    ds_list = args.datasets if args.datasets else all_datasets

    general_cv = args.cv if args.cv is not None else int(cfg.get("general", {}).get("CV", 1))
    eps_list = (
        args.eps if (args.eps is not None and len(args.eps) > 0)
        else cfg.get("general", {}).get("EPS", [])
    )
    if not eps_list:
        eps_list = [None]

    fid_metrics = [m.lower() for m in (cfg.get("general", {}).get("EVAL_DISTANCES", []) or [])]
    fid_metrics = [m for m in fid_metrics if m in {"kl", "tv", "tvd", "w", "wasserstein"}]
    fid_metrics = ["tvd" if m == "tv" else m for m in fid_metrics]
    fid_metrics = ["w" if m == "wasserstein" else m for m in fid_metrics]
    fid_metrics = list(dict.fromkeys(fid_metrics))
    if not fid_metrics:
        print("[INFO] No statistical distances enabled; skipping KL/TVD/W.")
    else:
        print(f"[INFO] Fidelity metrics enabled: {fid_metrics}.")

    ci_requested = False
    for ds in datasets_cfg.values():
        outc = ds.get("OUTCOME", []) or []
        prot = ds.get("PROTECTED", []) or []
        if not isinstance(outc, list):
            outc = [outc]
        if not isinstance(prot, list):
            prot = [prot]
        if outc and prot:
            ci_requested = True
            break
    if not ci_requested:
        print("[INFO] No valid OUTCOME/PROTECTED specs; skipping CMI evaluation.")

    configured_models = [str(m).lower() for m in (cfg.get("general", {}).get("ML_MODELS", []) or [])]
    model_names: List[str] = [m for m in configured_models if m == "lr"]
    if model_names:
        print(f"[INFO] ML evaluation enabled for models: {model_names} (reporting AUC + EO only).")
    else:
        print("[INFO] ML evaluation disabled (no supported models configured).")

    rows: List[Dict[str, Any]] = []
    for ds in ds_list:
        evaluate_dataset(cfg, ds, data_root, eps_list, general_cv, fid_metrics, rows, model_names)

    ensure_cols: List[str] = []
    ensure_cols += ["mst_mi_sum", "mst_meta_json", "mst_proxy_mi_sum"]
    ensure_cols += ["deg", "ci_strength", "lambda_max"]
    ensure_cols += [m.lower() for m in fid_metrics]
    if ci_requested:
        ensure_cols += ["cmi"]
    if model_names:
        for m in model_names:
            ensure_cols += [
                f"auc_{m}",
                f"eo_{m}",
            ]

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    merge_into_output(args.out, rows, ensure_cols)


if __name__ == "__main__":
    main()
