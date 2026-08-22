#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

# Optional deps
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


# ------------------- Metrics -------------------

def kl_divergence(p_dist, q_dist, epsilon=1e-12):
    """KL(p || q) with smoothing; inputs are discrete pmfs over same domain."""
    p = np.array(p_dist, dtype=np.float64) + epsilon
    q = np.array(q_dist, dtype=np.float64) + epsilon
    p /= p.sum() if p.sum() > 0 else 1
    q /= q.sum() if q.sum() > 0 else 1
    return float(np.sum(p * np.log(p / q)))

def total_variation(p_dist, q_dist):
    """0.5 * L1 distance."""
    p = np.array(p_dist, dtype=np.float64)
    q = np.array(q_dist, dtype=np.float64)
    ps = p.sum(); qs = q.sum()
    if ps > 0: p = p / ps
    if qs > 0: q = q / qs
    return float(0.5 * np.sum(np.abs(p - q)))

def wasserstein_discrete(p_dist, q_dist, domain_array):
    """EMD/Wasserstein-1 with Euclidean ground metric on the joint domain grid."""
    if not OT_AVAILABLE:
        raise RuntimeError("POT (ot) is not installed but 'w' distance was requested.")
    # Cost matrix
    if TORCH_AVAILABLE:
        X = torch.from_numpy(domain_array).float().to(device)
        M = torch.cdist(X, X, p=2).cpu().numpy().astype(np.float64)
    else:
        X = domain_array.astype(np.float64)
        diffs = X[:, None, :] - X[None, :, :]
        M = np.sqrt((diffs ** 2).sum(axis=2))
    p = np.array(p_dist, dtype=np.float64)
    q = np.array(q_dist, dtype=np.float64)
    ps = p.sum(); qs = q.sum()
    if ps > 0: p = p / ps
    if qs > 0: q = q / qs
    return float(ot.emd2(p, q, M))

def get_metric_fn(name):
    name = name.lower()
    if name == "kl":
        return lambda p, q, grid: kl_divergence(p, q)
    if name == "tvd":
        return lambda p, q, grid: total_variation(p, q)
    if name in ("w", "wasserstein"):
        return wasserstein_discrete
    raise ValueError(f"Unsupported metric: {name}")


# ------------------- Domain & distribution helpers -------------------

def load_domain_info(domain_json_path):
    with open(domain_json_path, "r") as f:
        return json.load(f)

def _product_domain_card(sizes):
    return list(itertools.product(*[list(range(int(s))) for s in sizes]))

def make_domain_for_cols(dom_info, cols):
    sizes = [int(dom_info[c]) for c in cols]
    return np.array(_product_domain_card(sizes), dtype=np.float64)

def convert_to_dist(df, selected_columns, domain_tuples):
    """Return pmf vector aligned with `domain_tuples` order."""
    freq = dict(df[selected_columns].value_counts(normalize=True))
    return np.array([freq.get(x, 0.0) for x in domain_tuples], dtype=np.float64)


# ------------------- Flat filename scheme -------------------

def method_to_slug(method_name: str) -> str:
    """'PreFairE' -> 'prefaire', 'PreFairG' -> 'prefairg', 'MST' -> 'mst'."""
    return ''.join(ch for ch in method_name.lower() if ch.isalnum())

def eps_to_token(eps) -> str:
    """
    Simple rule:
      - if eps is integer-valued => '1', '10'
      - else => replace '.' with '-'  (e.g., 0.1 -> '0-1', 0.25 -> '0-25')
    """
    if eps is None:
        return None
    v = float(eps)
    if abs(v - int(v)) < 1e-12:
        return str(int(v))
    return str(eps).replace('.', '-')

def train_filename(dataset: str, fold: int) -> str:
    return f"{dataset}-{fold}-train.csv"

def synth_filename(dataset: str, fold: int, method_name: str, eps) -> str:
    slug = method_to_slug(method_name)
    etok = eps_to_token(eps)
    if etok is None:
        return f"{dataset}-{fold}-{slug}.csv"
    return f"{dataset}-{fold}-{slug}-e{etok}.csv"


# ------------------- Core evaluation -------------------

def evaluate_fidelity_for_dataset(cfg, dataset_key, data_root, metrics, eps_list, cv, rows_accum):
    ds_cfg = cfg["datasets"][dataset_key]

    fidelity_cols = ds_cfg.get("FIDELITY")
    if not fidelity_cols or not isinstance(fidelity_cols, list):
        raise ValueError(f"[{dataset_key}] FIDELITY must be a list of columns.")

    ds_dir = os.path.join(data_root, dataset_key)
    dom_path = os.path.join(ds_dir, "domain.json")
    dom_info = load_domain_info(dom_path)

    domain_grid = make_domain_for_cols(dom_info, fidelity_cols)
    domain_tuples = [tuple(x) for x in domain_grid]

    method_names = cfg["general"].get("METHOD", [])
    if not method_names:
        print(f"[WARN] No methods listed in general.METHOD; skipping dataset={dataset_key}.")
        return

    methods_cfg = cfg.get("methods", {})

    for fold in range(int(cv)):
        tname = train_filename(dataset_key, fold)
        train_path = os.path.join(ds_dir, tname)
        if not os.path.isfile(train_path):
            print(f"[WARN] Missing train.csv at {train_path}; skipping fold {fold}.")
            continue

        train_df = pd.read_csv(train_path)
        train_dist = convert_to_dist(train_df, fidelity_cols, domain_tuples)

        eps_values = eps_list if (eps_list is not None and len(eps_list) > 0) else [None]
        for eps in eps_values:
            for method_name in method_names:
                method_cfg = methods_cfg.get(method_name, {})
                if not method_cfg.get("enabled", True):
                    continue

                sname = synth_filename(dataset_key, fold, method_name, eps)
                synth_path = os.path.join(ds_dir, sname)
                if not os.path.isfile(synth_path):
                    continue

                try:
                    synth_df = pd.read_csv(synth_path)
                except Exception as e:
                    print(f"[WARN] Could not read {synth_path}: {e}")
                    continue
                synth_dist = convert_to_dist(synth_df, fidelity_cols, domain_tuples)

                row = {
                    "dataset": dataset_key,
                    "fold": fold,
                    "epsilon": eps,
                    "method": method_name,
                }
                for mname in metrics:
                    try:
                        val = get_metric_fn(mname)(train_dist, synth_dist, domain_grid)
                        row[mname.lower()] = float(val)
                        eps_str = "None" if eps is None else str(eps)
                        print(f"dataset={dataset_key} fold={fold} eps={eps_str} method={method_name} metric={mname} value={val:.6f}")
                    except Exception as e:
                        row[mname.lower()] = np.nan
                        print(f"[ERROR] dataset={dataset_key} fold={fold} eps={eps} method={method_name} metric={mname}: {e}")

                rows_accum.append(row)


# ------------------- CLI -------------------

def main():
    parser = argparse.ArgumentParser(description="Compute distribution distances (fidelity) train vs synthetic across datasets (flat filenames).")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Datasets to run (default: all in config).")
    parser.add_argument("--data_root", default=None,
                        help="Override data root (else use general.DATA_ROOT if present).")
    parser.add_argument("--eps", type=float, nargs="*", default=None,
                        help="Override epsilon values. If omitted, use config general.EPS or [None].")
    parser.add_argument("--cv", type=int, default=None,
                        help="Override number of folds (else use general.CV).")
    parser.add_argument("--out", required=True,
                        help="Output CSV path for consolidated results (e.g., /path/to/fidelity_all.csv)")
    args = parser.parse_args()

    # Load config
    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    data_root = args.data_root or cfg.get("general", {}).get("DATA_ROOT", None)
    if not data_root:
        raise ValueError("DATA_ROOT is not provided. Pass --data_root or set general.DATA_ROOT in config.")

    metrics = [m.lower() for m in cfg.get("general", {}).get("EVAL_DISTANCES", ["kl", "tvd", "w"])]

    all_datasets = list(cfg.get("datasets", {}).keys())
    ds_list = args.datasets if args.datasets else all_datasets

    cv = args.cv if args.cv is not None else int(cfg.get("general", {}).get("CV", 1))
    if args.eps is not None and len(args.eps) > 0:
        eps_list = args.eps
    else:
        eps_list = cfg.get("general", {}).get("EPS", [])
        if not eps_list:
            eps_list = [None]

    rows = []
    for ds in ds_list:
        evaluate_fidelity_for_dataset(cfg, ds, data_root, metrics, eps_list, cv, rows)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    df_out = pd.DataFrame(rows)
    for m in metrics:
        col = m.lower()
        if col not in df_out.columns:
            df_out[col] = np.nan

    sort_cols = ["dataset", "epsilon", "fold", "method"]
    keep_cols = sort_cols + [m.lower() for m in metrics]
    for c in sort_cols:
        if c not in df_out.columns:
            df_out[c] = np.nan
    if not df_out.empty:
        df_out = df_out[keep_cols].sort_values(by=sort_cols, kind="mergesort")

    df_out.to_csv(args.out, index=False)
    print(f"\nSaved consolidated fidelity results to: {args.out}")

if __name__ == "__main__":
    main()
