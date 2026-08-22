#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Synthetic data generator (dataset-agnostic) synced with config format:
- YAML keys: datasets / general / methods
- Discovers flat CV splits: <name>-<k>-train.csv created by preprocess.py
- Methods:
    * MST:      privci.ppgm.mechanisms.mst.MST(data, eps, delta) -> dict with {"est","undo_fn","edges", ...}
    * PrivCIG:  privci.privcig.MST(data, eps, delta, ...)       -> (est, decode_fn) OR dict w/ "edges"
    * PrivCIR:  privci.privcir.MST(data, eps, delta, cmi, degree, lambda_max, proc_attr, constraint)
                 -> dict with {"est","undo_fn","edges","logs"} or equivalent
    * PreFairG: privci.prefair.src.mst_fair_greedy.MST(data, eps, delta, [y], [adm]) -> Dataset OR dict w/ "edges"
    * PreFairE: privci.prefair.src.mst_fair_optimal.MST(data, eps, delta, [y], [adm], [prot]) -> Dataset OR dict w/ "edges"

Outputs:
  <name>-<k>-<method>-e<eps_tag>.csv

  For PrivCIR, filenames additionally encode degree, CMI, and lambda:
    <name>-<k>-privcir-deg<deg_tag>-e<eps_tag>-cmi<cmi_tag>-lam<lambda_tag>.csv

Behavior:
- Skips generation if output CSV already exists (no tree logging on skip).
- For each split, logs two baselines on that split’s train data:
    (1) Optimal Chow–Liu tree (no fairness)
    (2) Best fairness-feasible tree (exact for small n, else greedy)
- For every method that runs (not skipped), logs:
    - Edges with per-edge MI and total MI (from the SAME per-split MI matrix)
    - Diff vs OPT-fair: extra/missing edges (each with MI)
- For every synthetic CSV generated, writes a sidecar JSON with MST stats:
    - Stored under:  <dataset_folder>/mst_meta/<csv_stem>.meta.json
    - Contains: mst_mi_sum, per-edge MI, mst_tree text, and some metadata/debug info.
- NEW (dataset-level):
    - For each dataset, also writes:
        <dataset_folder>/mst_meta/<dataset>-reference_trees.json
      containing, for each split:
        * OPT-no-fair tree (Chow–Liu) with per-edge MI
        * OPT-fair tree (fairness-constrained) with per-edge MI
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import itertools
import numpy as np
import pandas as pd
import yaml
import warnings

warnings.filterwarnings("ignore")

# ----------------------------- Logging helpers ----------------------------- #

def log_info(msg: str):
    print(f"[INFO] {msg}", flush=True)

def log_ok(msg: str):
    print(f"[OK]   {msg}", flush=True)

def log_warn(msg: str):
    print(f"[WARN] {msg}", flush=True)

def log_error(msg: str, exc: Exception | None = None):
    print(f"[ERROR] {msg}", flush=True)
    if exc:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        print(tb, file=sys.stderr, flush=True)

# ----------------------------- MBI imports (global & local) ----------------------------- #

try:
    from mbi import Dataset as GDataset  # type: ignore
    from mbi import Domain as GDomain    # type: ignore
except Exception:
    GDataset = None
    GDomain = None

try:
    from privci.ppgm.src.mbi import Dataset as LDataset  # type: ignore
    from privci.ppgm.src.mbi import Domain as LDomain    # type: ignore
except Exception:
    LDataset = None
    LDomain = None

# Algorithms
from privci.ppgm.mechanisms import mst as mst
from privci import privcig
from privci import privcir

# PreFair (optional)
try:
    from privci.prefair.src import mst_fair_greedy as prefair_g  # type: ignore
    from privci.prefair.src import mst_fair_optimal as prefair_e  # type: ignore
except Exception:
    prefair_g = None
    prefair_e = None

# ----------------------------- Project root & config ----------------------------- #

def find_project_root(start: Optional[Path] = None) -> Path:
    here = (start or Path(__file__).resolve()).parent
    for p in [here, *here.parents]:
        if (p / "data").is_dir() and (p / "config").is_dir():
            return p
    if (Path.cwd() / "data").is_dir() and (Path.cwd() / "config").is_dir():
        return Path.cwd()
    raise RuntimeError("Could not locate project root (needs 'data/' and 'config/').")

def resolve_config_path(arg_cfg: str, project_root: Path) -> Path:
    p = Path(arg_cfg)
    if p.is_absolute() and p.exists():
        return p
    for base in (Path.cwd(), project_root):
        cand = base / p
        if cand.exists():
            return cand
    default = project_root / "config" / "config.yaml"
    if default.exists():
        return default
    raise FileNotFoundError(f"Config not found. Tried {arg_cfg} and default {default}")

def load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_dataset_cfg(cfg: Dict[str, Any], dataset_name: str) -> Dict[str, Any]:
    datasets = cfg.get("datasets")
    if not isinstance(datasets, dict):
        raise ValueError("Config must contain a 'datasets' mapping.")
    dn = dataset_name.strip().lower()
    if dn not in datasets:
        raise ValueError(
            f"Dataset '{dataset_name}' not found under 'datasets'. Available: {list(datasets.keys())}"
        )
    return datasets[dn]

def dataset_paths(project_root: Path, dataset_name: str) -> Tuple[Path, Path]:
    folder = project_root / "data" / dataset_name
    domain = folder / "domain.json"
    if not domain.exists():
        raise FileNotFoundError(f"domain.json not found at {domain}")
    return folder, domain

def discover_flat_cv_indices(dataset_folder: Path, dataset_name: str) -> List[int]:
    indices: List[int] = []
    for p in sorted(dataset_folder.glob(f"{dataset_name}-*-train.csv")):
        parts = p.stem.split("-")
        if len(parts) >= 3 and parts[0] == dataset_name and parts[-1] == "train":
            try:
                indices.append(int(parts[1]))
            except ValueError:
                pass
    if not indices:
        raise RuntimeError(f"No CV train files under {dataset_folder} named '{dataset_name}-*-train.csv'")
    return sorted(indices)

# ----------------------------- Argument parsing helpers ----------------------------- #

def parse_dataset_arg(arg_val: str, cfg: Dict[str, Any]) -> List[str]:
    datasets_cfg = cfg.get("datasets") or {}
    all_names = [k.strip().lower() for k in datasets_cfg.keys()]

    if arg_val.strip().lower() == "all":
        if not all_names:
            raise ValueError("No datasets found under 'datasets' in the config.")
        return all_names

    parts = [p.strip().lower() for p in arg_val.replace(" ", "").split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --dataset argument.")
    missing = [p for p in parts if p not in all_names]
    if missing:
        raise ValueError(f"Unknown dataset(s): {missing}. Available: {all_names}")
    return parts

# ----------------------------- Utility & type guards ----------------------------- #

def sanitize_tag(x: Any) -> str:
    s = str(x)
    try:
        from decimal import Decimal
        s = format(Decimal(str(x)).normalize(), "f")
    except Exception:
        pass
    return s.replace(".", "-")

def _is_dataset_like(d: Any) -> bool:
    try:
        if GDataset is not None and isinstance(d, GDataset):
            return True
    except Exception:
        pass
    try:
        if LDataset is not None and isinstance(d, LDataset):
            return True
    except Exception:
        pass
    return hasattr(d, "df") and hasattr(d, "domain")

def _assert_dataset(d: Any, where: str = "") -> None:
    if not _is_dataset_like(d):
        raise TypeError(f"{where} expected mbi.Dataset-like, got {type(d)}")
    if not hasattr(d, "domain") or not hasattr(d, "df"):
        raise TypeError(f"{where} Dataset missing .domain or .df")
    if not isinstance(d.df, pd.DataFrame):
        raise TypeError(f"{where} Dataset.df must be pandas.DataFrame")

def _fresh_dataset(d: Any) -> Any:
    _assert_dataset(d, "input")
    df = d.df.copy()
    dom = d.domain
    if GDataset is not None and isinstance(d, GDataset):
        return GDataset(df, dom)
    if LDataset is not None and isinstance(d, LDataset):
        return LDataset(df, dom)
    if GDataset is not None:
        return GDataset(df, dom)
    if LDataset is not None:
        return LDataset(df, dom)
    raise RuntimeError("No MBI Dataset class available to create fresh copy.")

def _coerce_df_to_domain(d: Any, where: str = "") -> Any:
    _assert_dataset(d, where + "/pre")
    df = d.df.copy()
    dom = d.domain
    attrs = list(getattr(dom, "attrs", list(df.columns)))
    for col in attrs:
        if col not in df.columns:
            raise ValueError(f"{where} column '{col}' in Domain not found in DataFrame")
        s = df[col]
        if not pd.api.types.is_integer_dtype(s):
            s = s.astype("category").cat.codes
        try:
            K = dom.size(col)
        except Exception:
            s_num = pd.to_numeric(s, errors="coerce")
            K = int(np.nan_to_num(s_num.max(), nan=-1)) + 1
        s = s.fillna(0)
        s = s.clip(lower=0, upper=max(K - 1, 0)).astype(np.int64)
        df[col] = s
    if GDataset is not None and isinstance(d, GDataset):
        coerced = GDataset(df, dom)
    elif LDataset is not None and isinstance(d, LDataset):
        coerced = LDataset(df, dom)
    elif GDataset is not None:
        coerced = GDataset(df, dom)
    elif LDataset is not None:
        coerced = LDataset(df, dom)
    else:
        raise RuntimeError("No MBI Dataset class available for coercion.")
    _assert_dataset(coerced, where + "/post")
    bad = {c: str(df[c].dtype) for c in df.columns if df[c].dtype == "object"}
    if bad:
        raise TypeError(f"{where} object dtypes after coercion: {bad}")
    return coerced

def _normalize_to_dataset(obj: Any, where: str = "") -> Any:
    if _is_dataset_like(obj):
        return obj
    if isinstance(obj, dict):
        ds = obj.get("dataset")
        if _is_dataset_like(ds):
            return ds
        raise TypeError(f"{where} expected Dataset-like in dict under 'dataset'")
    synth_fn = getattr(obj, "synthetic_data", None)
    if callable(synth_fn):
        out = synth_fn()
        if _is_dataset_like(out):
            return out
    raise TypeError(f"{where} could not normalize to Dataset-like. Got {type(obj)}")

def _unpack_synth_and_edges(ret: Any, where: str = "") -> Tuple[Any, List[tuple]]:
    if isinstance(ret, dict):
        est = ret.get("est")
        undo = ret.get("undo_fn")
        if est is not None and undo is not None and hasattr(est, "synthetic_data"):
            ds = est.synthetic_data()
            ds = undo(ds)
            edges = ret.get("edges", [])
            return ds, list(edges) if edges else []
        ds = ret.get("dataset")
        if _is_dataset_like(ds):
            return ds, list(ret.get("edges", [])) if ret.get("edges") is not None else []
    if isinstance(ret, tuple) and len(ret) >= 2 and hasattr(ret[0], "synthetic_data") and callable(ret[1]):
        est, undo = ret[0], ret[1]
        ds = est.synthetic_data()
        ds = undo(ds)
        return ds, []
    if hasattr(ret, "synthetic_data"):
        ds = ret.synthetic_data()
        return ds, []
    if _is_dataset_like(ret):
        return ret, []
    raise TypeError(f"{where} could not normalize to Dataset-like. Got {type(ret)}")

# ----------------------------- File/skip helpers ----------------------------- #

def already_done(path: Path) -> bool:
    try:
        return path.exists() and path.stat().st_size > 0
    except Exception:
        return False

# ----------------------------- MI & tree utilities ----------------------------- #

def _safe_log(x: np.ndarray) -> np.ndarray:
    return np.log(np.clip(x, 1e-12, None))

def mutual_information_from_counts(joint_counts: np.ndarray) -> float:
    N = joint_counts.sum()
    if N <= 0:
        return 0.0
    Pxy = joint_counts / N
    Px = Pxy.sum(axis=1, keepdims=True)
    Py = Pxy.sum(axis=0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        mi = (Pxy * (_safe_log(Pxy) - _safe_log(Px) - _safe_log(Py))).sum()
    return float(mi) if np.isfinite(mi) else 0.0

def compute_mi_matrix(dataset, domain, attrs: List[str]) -> np.ndarray:
    A = len(attrs)
    mi = np.zeros((A, A), dtype=float)
    df = dataset.df
    codes = []
    card = []
    for a in attrs:
        col = df[a]
        if not pd.api.types.is_categorical_dtype(col):
            col = col.astype("category")
        codes.append(col.cat.codes.to_numpy())
        card.append(len(col.cat.categories))
    for i in range(A):
        for j in range(i + 1, A):
            kx, ky = card[i], card[j]
            xy = np.zeros((kx, ky), dtype=np.int64)
            np.add.at(xy, (codes[i], codes[j]), 1)
            m = mutual_information_from_counts(xy)
            mi[i, j] = mi[j, i] = m
    return mi

def chow_liu_tree(attrs: List[str], mi_mat: np.ndarray) -> List[Tuple[str, str]]:
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(attrs)
    A = len(attrs)
    for i in range(A):
        for j in range(i + 1, A):
            w = float(mi_mat[i, j])
            G.add_edge(attrs[i], attrs[j], weight=max(w, 0.0))
    T = nx.maximum_spanning_tree(G, weight="weight")
    return list(T.edges())

def total_mi(edges: List[Tuple[str, str]], attrs: List[str], mi_mat: np.ndarray) -> float:
    idx = {a: k for k, a in enumerate(attrs)}
    return float(sum(mi_mat[idx[u], idx[v]] for (u, v) in edges))

# -------- detailed logging helpers (per-edge MI + diffs) -------- #

def edges_with_weights(edges: List[Tuple[str, str]], attrs: List[str], mi_mat: np.ndarray) -> List[Tuple[str, str, float]]:
    idx = {a: k for k, a in enumerate(attrs)}
    out: List[Tuple[str, str, float]] = []
    for (u, v) in edges:
        w = float(mi_mat[idx[u], idx[v]])
        out.append((u, v, w))
    return out

def _edge_set(edges: List[Tuple[str, str]]) -> set:
    return {tuple(sorted((u, v))) for (u, v) in edges}

def log_tree_details(prefix: str,
                     edges: List[Tuple[str, str]],
                     attrs: List[str],
                     mi_mat: np.ndarray,
                     *,
                     compare_to: Optional[List[Tuple[str, str]]] = None):
    ew = edges_with_weights(edges, attrs, mi_mat)
    total = sum(w for (_, _, w) in ew)
    # Try to get proxy_mi_mat if available from caller context (not always possible)
    import inspect
    frame = inspect.currentframe()
    proxy_mi_mat = None
    try:
        while frame:
            if 'proxy_mi_mat' in frame.f_locals:
                proxy_mi_mat = frame.f_locals['proxy_mi_mat']
                break
            frame = frame.f_back
    finally:
        del frame
    q_sum = None
    if proxy_mi_mat is not None:
        idx = {a: k for k, a in enumerate(attrs)}
        q_sum = 0.0
        for (u, v, _) in ew:
            i, j = idx[u], idx[v]
            q_sum += float(proxy_mi_mat[i, j])
    if not ew:
        log_info(f"Final edges in the tree ({prefix}): []")
        log_info(f"Tree MI sum ({prefix}): 0.000000")
        if q_sum is not None:
            log_info(f"Tree q sum ({prefix}): 0.000000")
        return
    ew.sort(key=lambda x: x[2], reverse=True)
    log_info(f"Final edges in the tree ({prefix}):")
    for (u, v, w) in ew:
        log_info(f"  - ({u}, {v})  MI={w:.6f}")
    log_info(f"Tree MI sum ({prefix}): {total:.6f}")
    if q_sum is not None:
        log_info(f"Tree q sum ({prefix}): {q_sum:.6f}")

    if compare_to is not None:
        S = _edge_set(edges)
        T = _edge_set(compare_to)
        extra = sorted(S - T)
        missing = sorted(T - S)
        if extra:
            log_info(f"Extra edges vs OPT-fair ({prefix}):")
            for (u, v) in extra:
                w = total_mi([(u, v)], attrs, mi_mat)
                log_info(f"  + ({u}, {v})  MI={w:.6f}")
        else:
            log_info(f"Extra edges vs OPT-fair ({prefix}): []")
        if missing:
            log_info(f"Missing edges vs OPT-fair ({prefix}):")
            for (u, v) in missing:
                w = total_mi([(u, v)], attrs, mi_mat)
                log_info(f"  - ({u}, {v})  MI={w:.6f}")
        else:
            log_info(f"Missing edges vs OPT-fair ({prefix}): []")

# -------- helpers for tree JSON payloads -------- #

def build_tree_payload(
    edges: List[Tuple[str, str]],
    attrs: List[str],
    mi_mat: np.ndarray,
    *,
    proxy_mi_mat: Optional[np.ndarray] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a dict with mst_mi_sum, edges, and edge_mi for a given tree.

    If proxy_mi_mat is provided (same shape and ordering as mi_mat),
    we also attach a 'proxy_mi' field per edge so we can debug the
    scores used by DP MST selection.
    """
    canon_edges = [tuple(sorted((u, v))) for (u, v) in edges] if edges else []
    canon_edges = sorted(set(canon_edges))

    q_sum = 0.0
    if canon_edges:
        idx = {a: k for k, a in enumerate(attrs)}
        edge_mi: List[Dict[str, Any]] = []
        mi_sum = 0.0
        q_sum = 0.0
        for (u, v) in canon_edges:
            i, j = idx[u], idx[v]
            w = float(mi_mat[i, j])
            rec: Dict[str, Any] = {"u": u, "v": v, "mi": w}
            if proxy_mi_mat is not None:
                q_val = float(proxy_mi_mat[i, j])
                rec["proxy_mi"] = q_val
                q_sum += q_val
            edge_mi.append(rec)
            mi_sum += w
    else:
        mi_sum = 0.0
        edge_mi = []
        q_sum = 0.0

    payload: Dict[str, Any] = {
        "mst_mi_sum": mi_sum,
        "mst_q_sum": q_sum if proxy_mi_mat is not None else None,
        "edges": [[u, v] for (u, v) in canon_edges],
        "edge_mi": edge_mi,
    }
    if extra:
        payload.update(extra)
    return payload

# -------- JSON writers -------- #

def save_mst_metadata_json(
    csv_path: Path,
    json_root: Path,
    edges: List[Tuple[str, str]],
    attrs: List[str],
    mi_mat: np.ndarray,
    *,
    proxy_mi_mat: Optional[np.ndarray] = None,
    dataset: str,
    fold: int,
    epsilon: float,
    method: str,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save MST info for this synthetic CSV into:
        json_root / f"{csv_path.stem}.meta.json"

    Fields:
      - dataset, fold, epsilon, method
      - mst_mi_sum: sum of MI over edges
      - mst_tree:   "(a-b),(b-c),..."
      - edges:      [["a","b"],["b","c"],...]
      - edge_mi:    [{"u": "a", "v": "b", "mi": 0.xx, "proxy_mi": 0.yy?}, ...]
      - plus anything in `extra`
    """
    try:
        json_root.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log_warn(f"Could not create MST meta directory {json_root}: {e}")
        return

    tree_payload = build_tree_payload(
        edges,
        attrs,
        mi_mat,
        proxy_mi_mat=proxy_mi_mat,
        extra=None,
    )
    canon_edges = tree_payload["edges"]
    edge_mi = tree_payload["edge_mi"]
    mi_sum = float(tree_payload["mst_mi_sum"])
    if canon_edges:
        tree_str = ",".join(f"({u}-{v})" for (u, v) in canon_edges)
    else:
        tree_str = ""

    payload: Dict[str, Any] = {
        "dataset": dataset,
        "fold": int(fold),
        "epsilon": float(epsilon),
        "method": str(method),
        "mst_mi_sum": mi_sum,
        "mst_tree": tree_str,
        "edges": canon_edges,
        "edge_mi": edge_mi,
    }
    if extra:
        payload.update(extra)

    meta_path = json_root / f"{csv_path.stem}.meta.json"
    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        log_ok(f"Saved MST metadata -> {meta_path}")
    except Exception as e:
        log_warn(f"Failed to write MST metadata for {csv_path}: {e}")

def save_reference_trees_json(
    json_root: Path,
    dataset: str,
    per_split_trees: List[Dict[str, Any]],
) -> None:
    """
    Save per-split reference trees (OPT-no-fair and OPT-fair) into:
        json_root / f"{dataset}-reference_trees.json"
    """
    if not per_split_trees:
        return
    try:
        json_root.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log_warn(f"Could not create MST meta directory {json_root}: {e}")
        return

    payload = {
        "dataset": dataset,
        "splits": per_split_trees,
    }
    out_path = json_root / f"{dataset}-reference_trees.json"
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        log_ok(f"Saved reference trees JSON -> {out_path}")
    except Exception as e:
        log_warn(f"Failed to write reference trees JSON for {dataset}: {e}")

# ----------------------------- Fairness constraint & optimal search ----------------------------- #

def _paths_include_admissible(edges: List[Tuple[str, str]],
                              attrs: List[str],
                              protected: List[str],
                              outcome: Optional[str],
                              admissible: List[str]) -> bool:
    if not outcome or not protected:
        return True
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(attrs)
    G.add_edges_from(edges)
    for p in protected:
        if not G.has_node(p) or not G.has_node(outcome):
            continue
        if G.has_edge(p, outcome):
            return False
        if not nx.has_path(G, p, outcome):
            continue
        path = nx.shortest_path(G, p, outcome)
        middle = path[1:-1]
        if not any(v in admissible for v in middle):
            return False
    return True

def _paths_include_admissible(edges: List[Tuple[str, str]],
                              attrs: List[str],
                              protected: List[str],
                              outcome: Optional[str],
                              admissible: List[str]) -> bool:
    if not outcome or not protected:
        return True
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(attrs)
    G.add_edges_from(edges)
    for p in protected:
        if not G.has_node(p) or not G.has_node(outcome):
            continue
        if G.has_edge(p, outcome):
            return False
        if not nx.has_path(G, p, outcome):
            continue
        path = nx.shortest_path(G, p, outcome)
        middle = path[1:-1]
        if not any(v in admissible for v in middle):
            return False
    return True

def _prufer_sequences(n: int):
    return itertools.product(range(n), repeat=max(0, n - 2))

def _prufer_to_edges(seq: List[int], labels: List[str]) -> List[Tuple[str, str]]:
    n = len(labels)
    if n == 1:
        return []
    if n == 2:
        return [(labels[0], labels[1])]
    import heapq
    degree = [1] * n
    for v in seq:
        degree[v] += 1
    leaves = [i for i in range(n) if degree[i] == 1]
    heapq.heapify(leaves)
    edges_idx = []
    for v in seq:
        u = heapq.heappop(leaves)
        edges_idx.append((u, v))
        degree[u] -= 1
        degree[v] -= 1
        if degree[v] == 1:
            heapq.heappush(leaves, v)
    u = heapq.heappop(leaves)
    v = heapq.heappop(leaves)
    edges_idx.append((u, v))
    return [(labels[i], labels[j]) for (i, j) in edges_idx]

def optimal_fair_tree(attrs: List[str],
                      mi_mat: np.ndarray,
                      protected: List[str],
                      outcome: Optional[str],
                      admissible: List[str],
                      *,
                      exact_max_n: int = 8) -> Tuple[List[Tuple[str, str]], float, str]:
    n = len(attrs)
    if n <= 1:
        return [], 0.0, "exact"

    def fair_ok(edges: List[Tuple[str, str]]) -> bool:
        return _paths_include_admissible(edges, attrs, protected, outcome, admissible)

    if n <= exact_max_n:
        best_edges, best_score = None, -1.0
        for seq in _prufer_sequences(n):
            edges = _prufer_to_edges(list(seq), attrs)
            if fair_ok(edges):
                s = total_mi(edges, attrs, mi_mat)
                if s > best_score:
                    best_edges, best_score = edges, s
        if best_edges is None:
            return [], 0.0, "exact"
        return best_edges, best_score, "exact"

    # Approximate greedy
    all_edges: List[Tuple[Tuple[str, str], float]] = []
    for i, u in enumerate(attrs):
        for j in range(i + 1, n):
            v = attrs[j]
            all_edges.append(((u, v), float(mi_mat[i, j])))
    all_edges.sort(key=lambda x: x[1], reverse=True)

    parent = {a: a for a in attrs}
    rank = {a: 0 for a in attrs}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
        return True

    chosen: List[Tuple[str, str]] = []
    for (u, v), w in all_edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        tentative = chosen + [(u, v)]
        if _paths_include_admissible(tentative, attrs, protected, outcome, admissible):
            union(u, v)
            chosen.append((u, v))
            if len(chosen) == n - 1:
                break

    return chosen, total_mi(chosen, attrs, mi_mat), "approx"

# ----------------------------- Method wrappers ----------------------------- #

def run_privcig_fixed(
    train_data: Any,
    eps: float,
    delta: float,
    protected: List[str],
    outcome: List[str],
    admissible: List[str],
    inadmissible: List[str] | None,
):
    ret = privcig.MST(
        train_data, eps, delta,
        protected=protected,
        outcome=outcome,
        admissible=admissible,
        inadmissible=inadmissible,
    )
    if isinstance(ret, tuple):
        if len(ret) >= 2:
            return ret[0], ret[1], None, None
        return ret[0], (lambda x: x), None, None
    if isinstance(ret, dict):
        est = ret.get("est") or ret.get("model")
        decode = ret.get("undo_fn") or ret.get("decode_fn") or (lambda x: x)
        edges = ret.get("edges")
        proxy_mi_mat = ret.get("proxy_mi_mat")
        if est is None:
            raise RuntimeError("PrivCIG returned dict without 'est'/'model'.")
        return est, decode, edges, proxy_mi_mat
    return ret, (lambda x: x), None, None

def run_privcir(
    train_data: Any,
    eps: float,
    delta: float,
    *,
    proc_attr: Optional[str],
    degree: int,
    cmi_ratio: float,
    lambda_max: float,
    constraint: Optional[Dict[str, Any]],
):
    """
    Wrapper around privcir.MST so we have a uniform interface.

    NOTE: This now passes the CI constraint through, so the CMI-regularizer
    can actually enforce fairness, and also passes the lambda_max knob.
    """
    ret = privcir.MST(
        train_data,
        eps,
        delta,
        cmi_value=cmi_ratio,
        degree=degree,
        lambda_max=lambda_max,
        proc_attr=proc_attr,
        constraint=constraint,
    )
    if isinstance(ret, tuple):
        return ret[0], ret[1], None, None
    if isinstance(ret, dict):
        est = ret.get("est") or ret.get("model")
        undo = ret.get("undo_fn") or (lambda x: x)
        edges = ret.get("edges")
        proxy_mi_mat = ret.get("proxy_mi_mat")
        if est is None:
            raise RuntimeError("PrivCIR returned dict without 'est'/'model'.")
        return est, undo, edges, proxy_mi_mat
    return ret, (lambda x: x), None, None

def extract_edges_from_return(ret: Any) -> Optional[List[Tuple[str, str]]]:
    if isinstance(ret, dict):
        e = ret.get("edges")
        if e is not None:
            return list(map(tuple, e))
    e = getattr(ret, "edges", None)
    if e is not None:
        return list(map(tuple, e))
    return None

# ----------------------------- Per-dataset runner ----------------------------- #

def _ensure_list(x) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v) for v in x]
    return [str(x)]

def run_one_dataset(dataset_name: str, cfg: Dict[str, Any], project_root: Path, seed: int) -> bool:
    try:
        log_info(f"=== Dataset '{dataset_name}' ===")

        general = cfg.get("general", {})
        EPS = list(general.get("EPS", [0.1, 1, 10]))
        DELTA = float(general.get("DELTA", 1e-9))
        methods_cfg: dict = cfg.get("methods", {})
        if not methods_cfg:
            raise ValueError("'methods' block missing in config.")

        ds_cfg = get_dataset_cfg(cfg, dataset_name)
        name = str(ds_cfg["NAME"]).strip().lower()

        protected_list = _ensure_list(ds_cfg.get("PROTECTED"))
        admissible     = _ensure_list(ds_cfg.get("ADMISSIBLE"))
        inadmissible   = _ensure_list(ds_cfg.get("INADMISSIBLE"))
        outcome_list   = _ensure_list(ds_cfg.get("OUTCOME"))
        outcome_name   = outcome_list[0] if outcome_list else None
        proc_attr      = protected_list[0] if protected_list else None
        protected_for_prefair = list(protected_list)

        data_folder, domain_json = dataset_paths(project_root, name)
        # Folder for MST JSON metadata
        json_meta_folder = data_folder / "mst_meta"
        json_meta_folder.mkdir(exist_ok=True)

        cv_indices = discover_flat_cv_indices(data_folder, name)

        log_info(f"Root: {project_root}")
        log_info(f"Train domain: {domain_json}")
        log_info(f"CV splits found: {cv_indices}")
        log_info(f"Enabled methods: {[m for m, v in methods_cfg.items() if v.get('enabled', False)]}")
        log_info(f"EPS: {EPS}, DELTA: {DELTA}")
        log_info(f"MST metadata JSON folder: {json_meta_folder}")

        if GDataset is None:
            raise RuntimeError("Global MBI not available to load CSV/domain.")

        # Accumulate reference trees per split for this dataset
        reference_trees: List[Dict[str, Any]] = []

        # ---------- Main loop over splits ---------- #
        for k in cv_indices:
            train_csv = data_folder / f"{name}-{k}-train.csv"
            if not train_csv.exists():
                log_warn(f"Missing train split: {train_csv} — skipping split {k}")
                continue

            log_info(f"\n--- Split {k} ---")
            data = GDataset.load(str(train_csv), str(domain_json))
            _assert_dataset(data, "loaded")
            data = _coerce_df_to_domain(data, where=f"split={k}")

            attrs = list(getattr(data.domain, "attrs", list(data.df.columns)))
            mi_mat = compute_mi_matrix(data, data.domain, attrs)

            # Baseline trees
            opt_edges = chow_liu_tree(attrs, mi_mat)
            log_info("Optimal tree without fairness (Chow–Liu over MI):")
            log_tree_details("OPT-no-fair", opt_edges, attrs, mi_mat)

            fair_edges, fair_score, mode = optimal_fair_tree(
                attrs, mi_mat, protected_list, outcome_name, admissible, exact_max_n=8
            )
            if fair_edges:
                log_info(f"Optimal tree with fairness (mode={mode}):")
                log_tree_details("OPT-fair", fair_edges, attrs, mi_mat)
            else:
                log_warn("No fairness-feasible tree found (under current proxy constraint), or empty result.")

            # Add to reference_trees for this split
            opt_no_fair_payload = build_tree_payload(opt_edges, attrs, mi_mat)
            if fair_edges:
                opt_fair_payload = build_tree_payload(fair_edges, attrs, mi_mat, extra={"mode": mode})
            else:
                opt_fair_payload = {
                    "mode": mode,
                    "mst_mi_sum": 0.0,
                    "edges": [],
                    "edge_mi": [],
                }
            reference_trees.append(
                {
                    "fold": int(k),
                    "opt_no_fair": opt_no_fair_payload,
                    "opt_fair": opt_fair_payload,
                }
            )

            for e in EPS:
                e_tag = sanitize_tag(e)
                log_info(f"  ε={e}")

                for method_name, mcfg in methods_cfg.items():
                    if not mcfg.get("enabled", False):
                        continue

                    method_tag = method_name.lower()

                    def out_path(base_tag: str, *, suffix: str = "") -> Path:
                        """
                        Build output CSV path for this split/epsilon/method.

                        For PrivCIR we use `suffix` to append things like
                        '-cmi{...}-lam{...}' after the epsilon tag.
                        """
                        if method_name == "PrivCIR":
                            return data_folder / f"{name}-{k}-{base_tag}-e{e_tag}{suffix}.csv"
                        return data_folder / f"{name}-{k}-{base_tag}-e{e_tag}.csv"

                    try:
                        data_in = _fresh_dataset(data)

                        if method_name == "MST":
                            t0 = time.time()
                            out_csv = out_path(method_tag)
                            if already_done(out_csv):
                                log_info(f"[SKIP] MST -> {out_csv} (exists)")
                                continue
                            ret = mst.MST(data_in, e, DELTA)
                            # Try to get proxy_mi_mat from MST (for DP edge scores)
                            proxy_mi_mat = None
                            if isinstance(ret, dict):
                                proxy_mi_mat = ret.get("proxy_mi_mat", None)
                            synth, edges = _unpack_synth_and_edges(ret, "MST/output")
                            _assert_dataset(synth, "MST/output")
                            synth.df.to_csv(out_csv, index=False)
                            log_ok(f"MST -> {out_csv}  (t={time.time()-t0:.2f}s)")
                            edges = edges or chow_liu_tree(attrs, mi_mat)
                            log_tree_details(
                                "MST", edges, attrs, mi_mat,
                                compare_to=fair_edges if fair_edges else None
                            )
                            save_mst_metadata_json(
                                out_csv,
                                json_meta_folder,
                                edges,
                                attrs,
                                mi_mat,
                                proxy_mi_mat=proxy_mi_mat,
                                dataset=name,
                                fold=k,
                                epsilon=e,
                                method="MST",
                            )

                        elif method_name == "PrivCIG":
                            t0 = time.time()
                            out_csv = out_path(method_tag)
                            if already_done(out_csv):
                                log_info(f"[SKIP] PrivCIG -> {out_csv} (exists)")
                                continue
                            est, decode_fn, maybe_edges, proxy_mi_mat = run_privcig_fixed(
                                data_in, e, DELTA,
                                protected=protected_list,
                                outcome=outcome_list,
                                admissible=admissible,
                                inadmissible=inadmissible or None,
                            )
                            synth = est.synthetic_data()
                            synth = decode_fn(synth)
                            _assert_dataset(synth, "PrivCIG/output")
                            synth.df.to_csv(out_csv, index=False)
                            log_ok(f"PrivCIG -> {out_csv}  (t={time.time()-t0:.2f}s)")
                            edges = maybe_edges or chow_liu_tree(attrs, mi_mat)
                            log_tree_details(
                                "PrivCIG", edges, attrs, mi_mat,
                                compare_to=fair_edges if fair_edges else None
                            )
                            save_mst_metadata_json(
                                out_csv,
                                json_meta_folder,
                                edges,
                                attrs,
                                mi_mat,
                                proxy_mi_mat=proxy_mi_mat,
                                dataset=name,
                                fold=k,
                                epsilon=e,
                                method="PrivCIG",
                            )

                        elif method_name == "PrivCIR":
                            params = mcfg.get("params", {})

                            degree_values = (
                                params.get("degree")
                                or params.get("DEGREE")
                                or [2]
                            )
                            if not isinstance(degree_values, list):
                                degree_values = [degree_values]

                            cmi_values = (
                                params.get("cmi_values")
                                or params.get("CMI_VALUES")
                                or [params.get("cmi_ratio", params.get("CMI_RATIO", 0.0))]
                            )
                            if not isinstance(cmi_values, list):
                                cmi_values = [cmi_values]

                            lambda_values = (
                                params.get("lambda_max_values")
                                or params.get("LAMBDA_MAX_VALUES")
                                or [0.0]
                            )
                            if not isinstance(lambda_values, list):
                                lambda_values = [lambda_values]

                            # Build CI constraint once per split (same for all cmi/degree/λ)
                            if proc_attr is not None and outcome_name is not None:
                                ci_constraint: Optional[Dict[str, Any]] = {
                                    "target": outcome_name,
                                    "protected": proc_attr,
                                    "admissibles": list(admissible or []),
                                }
                            else:
                                ci_constraint = None

                            for deg in degree_values:
                                degree = int(deg)
                                deg_tag = sanitize_tag(degree)

                                for cmi in cmi_values:
                                    cmi = float(cmi)
                                    cmi_tag = sanitize_tag(cmi)

                                    for lam in lambda_values:
                                        lam = float(lam)
                                        lam_tag = sanitize_tag(lam)

                                        base_tag = f"{method_tag}-deg{deg_tag}"
                                        suffix = f"-cmi{cmi_tag}-lam{lam_tag}"
                                        out_csv = out_path(base_tag, suffix=suffix)

                                        if already_done(out_csv):
                                            log_info(
                                                f"[SKIP] PrivCIR(deg={degree}, cmi={cmi}, λ={lam}) "
                                                f"-> {out_csv} (exists)"
                                            )
                                            continue

                                        t0 = time.time()
                                        est, undo_fn, maybe_edges, proxy_mi_mat = run_privcir(
                                            data_in, e, DELTA,
                                            proc_attr=proc_attr,
                                            degree=degree,
                                            cmi_ratio=cmi,
                                            lambda_max=lam,
                                            constraint=ci_constraint,
                                        )
                                        synth = est.synthetic_data()
                                        synth = undo_fn(synth)
                                        _assert_dataset(synth, "PrivCIR/output")
                                        synth.df.to_csv(out_csv, index=False)
                                        log_ok(
                                            f"PrivCIR(deg={degree}, cmi={cmi}, λ={lam}) "
                                            f"-> {out_csv}  (t={time.time()-t0:.2f}s)"
                                        )
                                        edges = maybe_edges or chow_liu_tree(attrs, mi_mat)
                                        log_tree_details(
                                            f"PrivCIR(cmi={cmi},deg={degree},λ={lam})",
                                            edges,
                                            attrs,
                                            mi_mat,
                                            compare_to=fair_edges if fair_edges else None,
                                        )
                                        save_mst_metadata_json(
                                            out_csv,
                                            json_meta_folder,
                                            edges,
                                            attrs,
                                            mi_mat,
                                            proxy_mi_mat=proxy_mi_mat,
                                            dataset=name,
                                            fold=k,
                                            epsilon=e,
                                            method=f"PrivCIR(deg={degree}, cmi={cmi}, λ={lam})",
                                            extra={
                                                "cmi_ratio": float(cmi),
                                                "degree": int(degree),
                                                "lambda_max": float(lam),
                                            },
                                        )

                        elif method_name == "PreFairG":
                            if prefair_g is None:
                                raise RuntimeError("PreFair modules not importable (privci.prefair.src)")
                            if not outcome_list or not protected_for_prefair:
                                raise ValueError("PreFairG requires non-empty outcome and protected attribute lists.")
                            t0 = time.time()
                            out_csv = out_path(method_tag)
                            if already_done(out_csv):
                                log_info(f"[SKIP] PreFairG -> {out_csv} (exists)")
                                continue
                            ret = prefair_g.MST(
                                data_in, e, DELTA,
                                outcome_list, admissible or []
                            )
                            proxy_mi_mat = ret.get("proxy_mi_mat") if isinstance(ret, dict) else None
                            synth, edges = _unpack_synth_and_edges(ret, "PreFairG/output")
                            _assert_dataset(synth, "PreFairG/output")
                            synth.df.to_csv(out_csv, index=False)
                            log_ok(
                                f"PreFairG(p={protected_for_prefair}, y={outcome_list}) -> {out_csv}  "
                                f"(t={time.time()-t0:.2f}s)"
                            )
                            edges = edges or chow_liu_tree(attrs, mi_mat)
                            log_tree_details(
                                "PreFairG", edges, attrs, mi_mat,
                                compare_to=fair_edges if fair_edges else None
                            )
                            save_mst_metadata_json(
                                out_csv,
                                json_meta_folder,
                                edges,
                                attrs,
                                mi_mat,
                                proxy_mi_mat=proxy_mi_mat,
                                dataset=name,
                                fold=k,
                                epsilon=e,
                                method="PreFairG",
                            )

                        elif method_name == "PreFairE":
                            if prefair_e is None:
                                raise RuntimeError("PreFair modules not importable (privci.prefair.src)")
                            if not outcome_list or not protected_for_prefair:
                                raise ValueError("PreFairE requires non-empty outcome and protected attribute lists.")
                            t0 = time.time()
                            out_csv = out_path(method_tag)
                            if already_done(out_csv):
                                log_info(f"[SKIP] PreFairE -> {out_csv} (exists)")
                                continue
                            ret = prefair_e.MST(
                                data_in, e, DELTA,
                                outcome_list, admissible or [], protected_for_prefair
                            )
                            proxy_mi_mat = ret.get("proxy_mi_mat") if isinstance(ret, dict) else None
                            synth, edges = _unpack_synth_and_edges(ret, "PreFairE/output")
                            _assert_dataset(synth, "PreFairE/output")
                            synth.df.to_csv(out_csv, index=False)
                            log_ok(
                                f"PreFairE(p={protected_for_prefair}, y={outcome_list}) -> {out_csv}  "
                                f"(t={time.time()-t0:.2f}s)"
                            )
                            edges = edges or chow_liu_tree(attrs, mi_mat)
                            log_tree_details(
                                "PreFairE", edges, attrs, mi_mat,
                                compare_to=fair_edges if fair_edges else None
                            )
                            save_mst_metadata_json(
                                out_csv,
                                json_meta_folder,
                                edges,
                                attrs,
                                mi_mat,
                                proxy_mi_mat=proxy_mi_mat,
                                dataset=name,
                                fold=k,
                                epsilon=e,
                                method="PreFairE",
                            )

                        else:
                            log_warn(f"Unknown method '{method_name}' — skipping.")

                    except Exception as ex:
                        log_error(f"{method_name} failed on split={k}, eps={e}", ex)

        # After all splits for this dataset: save reference trees JSON
        save_reference_trees_json(json_meta_folder, name, reference_trees)

        log_info(f"=== Done dataset '{dataset_name}' ===\n")
        return True

    except Exception as e:
        log_error(f"Fatal failure in dataset '{dataset_name}'", e)
        return False

# ----------------------------- Main ----------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic data using YAML config (supports --dataset all)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset key (e.g., 'adult'), a comma-separated list (e.g., 'compas,legal'), or 'all'",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    args = parser.parse_args()

    try:
        np.random.seed(args.seed)
        project_root = find_project_root()
        cfg_path = resolve_config_path(args.config, project_root)
        cfg = load_config(cfg_path)
        log_ok(f"Loaded config from {cfg_path}")

        targets = parse_dataset_arg(args.dataset, cfg)
        log_info(f"Datasets to process: {targets}")

        successes, failures = [], []
        for ds in targets:
            ok = run_one_dataset(ds, cfg, project_root, args.seed)
            (successes if ok else failures).append(ds)

        log_info("=== Summary ===")
        if successes:
            log_ok(f"Succeeded: {successes}")
        else:
            log_warn("Succeeded: []")
        if failures:
            log_error(f"Failed: {failures}")
            print("[EXIT] Exit code: 1", flush=True)
            sys.exit(1)
        else:
            log_ok("Failed: []")
            print("[EXIT] Exit code: 0", flush=True)
            sys.exit(0)

    except Exception as e:
        log_error("Fatal error before running datasets", e)
        print("[EXIT] Exit code: 1 (exception before running datasets)", flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
