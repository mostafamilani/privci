#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
General preprocessing pipeline for DP synthetic data generation.

Examples (run from repo root):
    python -m privci.preprocess --dataset adult
    python -m privci.preprocess --dataset compas,legal,dutch
    python -m privci.preprocess --dataset all
    python -m privci.preprocess --dataset all --config config/config.yaml --seed 42
"""

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

# Optional ARFF support (for Dutch, etc.)
try:
    import arff  # liac-arff
    ARFF_AVAILABLE = True
except ImportError:
    arff = None
    ARFF_AVAILABLE = False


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


# ----------------------------- Project root & config ----------------------------- #

def find_project_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__).resolve()).parent
    for p in [here, *here.parents]:
        if (p / "data").is_dir() and (p / "config").is_dir():
            return p
    if (Path.cwd() / "data").is_dir() and (Path.cwd() / "config").is_dir():
        return Path.cwd()
    raise RuntimeError("Could not locate project root (needs 'data/' and 'config/' folders).")


def resolve_config_path(arg_cfg: str, project_root: Path) -> Path:
    p = Path(arg_cfg)
    if p.is_absolute() and p.exists():
        return p
    cand_cwd = Path.cwd() / p
    if cand_cwd.exists():
        return cand_cwd
    cand_root = project_root / p
    if cand_root.exists():
        return cand_root
    default = project_root / "config" / "config.yaml"
    if default.exists():
        return default
    raise FileNotFoundError(f"Config not found. Tried: {cand_cwd}, {cand_root}, {default}")


# ----------------------------- Config & Paths ----------------------------- #

def load_config(config_path: Path) -> Dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_dataset_cfg(cfg: Dict, dataset_name: str) -> Dict:
    """
    Expects cfg['datasets'][<name>] structure.
    """
    datasets = cfg.get("datasets")
    if not isinstance(datasets, dict):
        raise ValueError("Config must contain a 'datasets' mapping.")
    dn = dataset_name.strip().lower()
    if dn not in datasets:
        raise ValueError(
            f"Dataset '{dataset_name}' not found under 'datasets'. "
            f"Available: {list(datasets.keys())}"
        )
    return datasets[dn]


def convert_arff_to_csv(arff_path: Path, csv_path: Path):
    """
    Convert an ARFF file to CSV and save as `csv_path`.
    This is used when <dataset>.csv is missing but an ARFF file exists.
    """
    if not ARFF_AVAILABLE:
        raise RuntimeError(
            f"ARFF file found ({arff_path}) but 'liac-arff' is not installed. "
            f"Install it via 'pip install liac-arff' and retry."
        )
    log_info(f"Converting ARFF to CSV: {arff_path.name} -> {csv_path.name}")
    with arff_path.open("r") as f:
        dataset = arff.load(f)
    df = pd.DataFrame(dataset["data"], columns=[a[0] for a in dataset["attributes"]])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    log_ok(f"Converted ARFF to CSV: {arff_path} -> {csv_path}")


def dataset_paths(project_root: Path, dataset_name: str) -> Tuple[Path, Path]:
    """
    Return (folder, csv_path).

    Behavior:
      - If data/<dataset>/<dataset>.csv exists, use it.
      - Else, if any .arff file exists in data/<dataset>/ (preferring <dataset>.arff),
        convert the ARFF file to <dataset>.csv and then use that.
      - Else, raise FileNotFoundError.
    """
    folder = project_root / "data" / dataset_name
    csv_path = folder / f"{dataset_name}.csv"

    # Case 1: CSV already present
    if csv_path.exists():
        return folder, csv_path

    # Case 2: look for ARFF to auto-convert
    if not folder.exists():
        raise FileNotFoundError(f"Data folder not found for dataset '{dataset_name}': {folder}")

    # Prefer <dataset>.arff if present
    preferred_arff = folder / f"{dataset_name}.arff"
    arff_path: Path | None = None
    if preferred_arff.exists():
        arff_path = preferred_arff
    else:
        # Fallback: any *.arff in the folder
        arff_files = list(folder.glob("*.arff"))
        if arff_files:
            arff_path = arff_files[0]

    if arff_path is not None:
        log_warn(
            f"CSV not found for dataset '{dataset_name}'. "
            f"Using ARFF file '{arff_path.name}' and converting to '{csv_path.name}'."
        )
        convert_arff_to_csv(arff_path, csv_path)
        if csv_path.exists():
            return folder, csv_path

    # Case 3: nothing usable
    raise FileNotFoundError(
        f"Input CSV not found: {csv_path} and no suitable .arff file found in {folder}"
    )


# ----------------------------- Utilities ----------------------------- #

def ensure_repro(seed: int):
    np.random.seed(seed)


def _to_str_list(x: Any) -> List[str]:
    """
    Normalize None/str/iterable/nested-iterables -> flat List[str].
    Never split a single string into characters.
    """
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    out: List[str] = []

    def _flatten(v):
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, (list, tuple, set)):
            for u in v:
                _flatten(u)
        elif v is None:
            return
        else:
            out.append(str(v))

    _flatten(x)
    # Deduplicate while preserving order
    seen = set()
    flat = []
    for s in out:
        if s not in seen:
            seen.add(s)
            flat.append(s)
    return flat


def select_columns(df: pd.DataFrame,
                   protected: List[str],
                   admissible: List[str],
                   inadmissible: List[str],
                   outcome_list: List[str]) -> pd.DataFrame:
    """
    Keep only the columns mentioned in the config: admissible, inadmissible,
    protected, outcome. Extra columns in the raw CSV are dropped.
    """
    cols_ordered_unique = list(dict.fromkeys(admissible + inadmissible + protected + outcome_list))
    missing = [c for c in cols_ordered_unique if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")
    return df[cols_ordered_unique].copy()


def hot_deck_impute(df: pd.DataFrame, rng: np.random.RandomState) -> pd.DataFrame:
    """
    Simple random hot-deck imputation: for each column with missing values,
    sample from observed values with replacement. If a column is fully missing,
    fill with 0.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].isna().any():
            observed = df[col].dropna().values
            if len(observed) == 0:
                df[col] = 0
            else:
                na_idx = df[col].isna()
                df.loc[na_idx, col] = rng.choice(observed, size=na_idx.sum(), replace=True)
    return df


def is_numeric_series(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)


def discretize_numeric_to_k(s: pd.Series, k_max: int = 6) -> Tuple[pd.Series, Dict]:
    """
    Discretize a numeric series aiming for (up to) k_max buckets.

    Strategy:
      1. If number of unique non-NA values <= k_max: map each unique value to an ID.
      2. Else:
         - Try quantile-based binning (qcut) with k_max bins.
         - If qcut returns fewer than k_max bins (due to ties), fall back to equal-width (cut).
         - If we still get fewer than k_max bins, accept it and log a warning.
    """
    s = pd.to_numeric(s, errors="coerce")
    unique_non_na = s.dropna().unique()
    n_unique = len(unique_non_na)

    if n_unique == 0:
        return pd.Series(np.zeros(len(s), dtype=int), index=s.index), {
            "type": "numeric_empty",
            "k": 1
        }

    # Case 1: few unique values -> one bucket per value (up to k_max)
    if n_unique <= k_max:
        sorted_vals = np.sort(unique_non_na)
        val2id = {str(v): int(i) for i, v in enumerate(sorted_vals)}
        encoded = s.map(lambda x: val2id.get(str(x), 0)).astype(int)
        return encoded, {
            "type": "numeric_unique_map",
            "mapping": val2id,
            "k": n_unique
        }

    # Case 2: lots of unique values -> try quantile-based first
    # Attempt 1: qcut with k_max bins
    try:
        cats_q = pd.qcut(s, q=k_max, labels=False, duplicates="drop")
        cats_q = cats_q.astype("Int64").fillna(0).astype(int)
        k_q = int(cats_q.max()) + 1 if not cats_q.empty else 1
    except ValueError:
        cats_q = pd.Series(0, index=s.index, dtype=int)
        k_q = 1

    if k_q == k_max:
        return cats_q, {
            "type": "numeric_qcut",
            "k": k_q,
            "note": f"quantile bins 0..{k_q-1}"
        }

    # Attempt 2: equal-width cut with k_max bins
    try:
        cats_cut = pd.cut(s, bins=k_max, labels=False, include_lowest=True, duplicates="drop")
        cats_cut = cats_cut.astype("Int64").fillna(0).astype(int)
        k_cut = int(cats_cut.max()) + 1 if not cats_cut.empty else 1
    except ValueError:
        cats_cut = pd.Series(0, index=s.index, dtype=int)
        k_cut = 1

    if k_cut == k_max:
        return cats_cut, {
            "type": "numeric_cut",
            "k": k_cut,
            "note": f"equal-width bins 0..{k_cut-1}"
        }

    # Fallback: accept fewer bins, but record what happened
    if k_q >= k_cut:
        enc = cats_q
        k_final = k_q
        method = "numeric_qcut_fallback"
        note = f"requested {k_max}, got {k_q} quantile bins due to duplicates"
    else:
        enc = cats_cut
        k_final = k_cut
        method = "numeric_cut_fallback"
        note = f"requested {k_max}, got {k_cut} equal-width bins due to duplicates"

    if k_final < k_max:
        log_warn(
            f"Numeric discretization: requested {k_max} bins but only got {k_final} "
            f"(many ties / low variance in data)."
        )

    return enc, {
        "type": method,
        "k": k_final,
        "note": note
    }


def discretize_categorical_to_k(s: pd.Series, k_max: int = 6) -> Tuple[pd.Series, Dict]:
    """
    Discretize a categorical series to at most k_max buckets.
    - If number of categories <= k_max: map each category to an integer ID.
    - Else: keep top (k_max - 1) categories by frequency and map remaining
      to an <OTHER> bucket.
    """
    s = s.astype(str)
    value_counts = s.value_counts(dropna=False)
    cats = list(value_counts.index)

    if len(cats) <= k_max:
        mapping = {str(cat): int(i) for i, cat in enumerate(cats)}
        encoded = s.map(mapping).astype(int)
        return encoded, {
            "type": "categorical_map",
            "mapping": mapping,
            "k": len(cats)
        }

    top = cats[:(k_max - 1)]
    mapping = {str(cat): int(i) for i, cat in enumerate(top)}
    other_id = k_max - 1
    encoded = s.map(lambda x: mapping.get(str(x), other_id)).astype(int)
    mapping_info = mapping.copy()
    mapping_info["<OTHER>"] = other_id
    return encoded, {
        "type": "categorical_top_other",
        "mapping": mapping_info,
        "k": k_max
    }


def discretize_all_with_buckets(
    df: pd.DataFrame,
    bucket_cfg: Dict[str, int],
    default_k_max: int = 6
) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Discretize all columns in df using per-column bucket counts from bucket_cfg.

    For EACH column, prints:
      1) number of unique values + set of raw values
      2) number of unique values + set of encoded values
    """
    enc = pd.DataFrame(index=df.index)
    mappings: Dict[str, Dict] = {}

    for col in df.columns:
        k_max = int(bucket_cfg.get(col, default_k_max))
        if col not in bucket_cfg:
            log_warn(
                f"No DISCRETIZATION bucket count specified for column '{col}'. "
                f"Using default k_max={default_k_max}."
            )

        # Raw values (before discretization)
        raw_vals = df[col].dropna().unique()
        # Convert to strings just for stable printing
        raw_vals_str = sorted({str(v) for v in raw_vals})
        raw_count = len(raw_vals_str)

        log_info(f"--- Column '{col}' ---")
        log_info(f"Raw unique values count = {raw_count}")
        log_info(f"Raw unique values set   = {raw_vals_str}")
        log_info(f"Requested buckets (k_max) from config = {k_max}")

        # Discretize
        if is_numeric_series(df[col]):
            enc[col], mappings[col] = discretize_numeric_to_k(df[col], k_max=k_max)
        else:
            enc[col], mappings[col] = discretize_categorical_to_k(df[col], k_max=k_max)

        # Ensure codes are in 0..k_max-1 (defensive)
        enc[col] = enc[col].clip(lower=0, upper=k_max - 1)

        # Encoded values (after discretization)
        enc_vals = enc[col].dropna().unique()
        enc_vals_sorted = sorted({int(v) for v in enc_vals})
        enc_count = len(enc_vals_sorted)

        log_info(f"Encoded unique values count = {enc_count}")
        log_info(f"Encoded unique values set   = {enc_vals_sorted}")
        log_info(f"Discretization method       = {mappings[col].get('type', 'unknown')}")
        log_info("")

    return enc, mappings


def dump_domain_info(folder: Path, df: pd.DataFrame, mappings: Dict[str, Dict]):
    domain = {col: int(df[col].nunique()) for col in df.columns}
    folder.mkdir(parents=True, exist_ok=True)

    with open(folder / "domain.json", "w") as f:
        json.dump(domain, f, indent=4)

    with open(folder / "column_mappings.json", "w") as f:
        json.dump(mappings, f, indent=4)


def stratified_kfold_write_flat(
    data_folder: Path,
    df: pd.DataFrame,
    outcome_col: str,
    n_splits: int,
    seed: int,
    dataset_name: str
):
    X = df.drop(columns=[outcome_col])
    y = df[outcome_col].astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for split_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        train = df.iloc[train_idx].reset_index(drop=True)
        test = df.iloc[test_idx].reset_index(drop=True)
        train_path = data_folder / f"{dataset_name}-{split_idx}-train.csv"
        test_path = data_folder / f"{dataset_name}-{split_idx}-test.csv"
        train.to_csv(train_path, index=False)
        test.to_csv(test_path, index=False)


# ----------------------------- Orchestration ----------------------------- #

def parse_dataset_arg(arg_val: str, cfg: Dict) -> List[str]:
    """
    Accepts:
      - a single dataset name (e.g., 'adult')
      - a comma-separated list (e.g., 'compas,legal,dutch')
      - the literal 'all' to process every dataset under cfg['datasets']
    """
    datasets_cfg = cfg.get("datasets") or {}
    all_names = [k.strip().lower() for k in datasets_cfg.keys()]

    if arg_val.strip().lower() == "all":
        if not all_names:
            raise ValueError("No datasets found under 'datasets' in the config.")
        return all_names

    # Comma or space separated list
    parts = [p.strip().lower() for p in arg_val.replace(" ", "").split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --dataset argument.")
    # Validate upfront for better error messages
    missing = [p for p in parts if p not in all_names]
    if missing:
        raise ValueError(f"Unknown dataset(s): {missing}. Available: {all_names}")
    return parts


def get_discretization_buckets(ds_cfg: Dict, cols: List[str]) -> Dict[str, int]:
    """
    Read per-column bucket counts from dataset config.

    Expected structure inside ds_cfg:
      DISCRETIZATION:
        col_name_1: k1
        col_name_2: k2
        ...

    Returns a dict col_name -> k.
    """
    disc_cfg = ds_cfg.get("DISCRETIZATION", {}) or {}
    if not isinstance(disc_cfg, dict):
        raise ValueError("DISCRETIZATION must be a mapping from column name to bucket count (integer).")

    bucket_cfg: Dict[str, int] = {}
    for c in cols:
        if c in disc_cfg:
            bucket_cfg[c] = int(disc_cfg[c])
    return bucket_cfg


def run_one_dataset(dataset_name: str, cfg: Dict, project_root: Path, seed: int) -> bool:
    """
    Run the full preprocessing pipeline for a single dataset.
    Returns True on success, False on failure (after logging error).
    """
    try:
        log_info(f"=== Starting preprocessing for dataset '{dataset_name}' ===")

        # General settings
        general = cfg.get("general", {})
        cv_splits = int(general.get("CV", 5))

        # Dataset config
        ds_cfg = get_dataset_cfg(cfg, dataset_name)
        name = str(ds_cfg["NAME"]).strip().lower()

        # Normalize all lists (accept str or list in YAML)
        outcome_list   = _to_str_list(ds_cfg.get("OUTCOME"))
        protected_list = _to_str_list(ds_cfg.get("PROTECTED"))
        admissible     = _to_str_list(ds_cfg.get("ADMISSIBLE"))
        inadmissible   = _to_str_list(ds_cfg.get("INADMISSIBLE"))

        if not outcome_list:
            raise ValueError("OUTCOME must be provided (as a string or list with at least one entry).")
        if len(outcome_list) > 1:
            log_warn(f"Multiple OUTCOME columns provided {outcome_list}; using the first: '{outcome_list[0]}'")
        outcome_col = outcome_list[0]

        # Paths & input (may auto-convert ARFF -> CSV)
        data_folder, csv_path = dataset_paths(project_root, name)
        log_info(f"Project root: {project_root}")
        log_info(f"Loading dataset from {csv_path}")
        df_raw = pd.read_csv(csv_path)
        log_ok(f"Loaded {len(df_raw)} rows, {len(df_raw.columns)} columns (raw)")

        # Keep only needed columns (admissible, inadmissible, protected, outcome)
        df = select_columns(df_raw, protected_list, admissible, inadmissible, outcome_list)
        log_ok(f"Selected {len(df.columns)} relevant columns: {list(df.columns)}")

        # Impute missing values
        rng = np.random.RandomState(seed)
        log_info("Applying hot-deck imputation for missing values...")
        df = hot_deck_impute(df, rng)
        log_ok("Imputation complete")

        # Determine per-column bucket counts from config
        all_cols = list(df.columns)
        bucket_cfg = get_discretization_buckets(ds_cfg, all_cols)
        log_info(f"Bucket config for dataset '{dataset_name}': {bucket_cfg}")

        # Discretize according to config-driven bucket counts
        log_info("Discretizing columns according to DISCRETIZATION config...")
        df_enc, mappings = discretize_all_with_buckets(df, bucket_cfg=bucket_cfg, default_k_max=6)
        log_ok("Discretization complete")

        # Persist metadata
        dump_domain_info(data_folder, df_enc, mappings)
        log_ok("Domain and mappings saved")

        # Persist full encoded dataset
        full_out = data_folder / f"{name}_encoded.csv"
        df_enc.to_csv(full_out, index=False)
        log_ok(f"Encoded dataset saved to {full_out}")

        # Write CV splits
        log_info(f"Writing stratified {cv_splits}-fold splits by OUTCOME='{outcome_col}'...")
        stratified_kfold_write_flat(
            data_folder=data_folder,
            df=df_enc,
            outcome_col=outcome_col,
            n_splits=cv_splits,
            seed=seed,
            dataset_name=name
        )
        log_ok("All splits written successfully")
        log_info(f"=== Done preprocessing dataset '{dataset_name}' ===")
        return True

    except Exception as e:
        log_error(f"Preprocessing failed for dataset '{dataset_name}'", e)
        return False


# ----------------------------- Main ----------------------------- #

def main():
    parser = argparse.ArgumentParser(description="General preprocessing for DP synthetic data pipeline")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset key (e.g., 'adult'), a comma-separated list (e.g., 'compas,legal'), or 'all'")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    try:
        project_root = find_project_root()
        config_path = resolve_config_path(args.config, project_root)
        cfg = load_config(config_path)
        log_ok(f"Loaded config from {config_path}")

        targets = parse_dataset_arg(args.dataset, cfg)
        log_info(f"Datasets to process: {targets}")

        successes, failures = [], []
        for ds in targets:
            ok = run_one_dataset(ds, cfg, project_root, args.seed)
            (successes if ok else failures).append(ds)

        # Summary
        log_info("=== Summary ===")
        log_ok(f"Succeeded: {successes}") if successes else log_warn("Succeeded: []")
        if failures:
            log_error(f"Failed: {failures}")
            sys.exit(1)
        else:
            log_ok("Failed: []")
            sys.exit(0)

    except Exception as e:
        log_error("Fatal error before running datasets", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
