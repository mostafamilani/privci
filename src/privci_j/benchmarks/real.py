"""Preprocessed B1 real-dataset loader aligned with config/journal/datasets.yaml."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

from mbi import Dataset, Domain
import numpy as np
import pandas as pd

from privci_j.constraints import DatasetSpec, load_dataset_specs


@dataclass(frozen=True)
class RealFoldData:
    """Loaded train/test fold and validated metadata for a B1 dataset."""

    dataset: str
    fold: int
    spec: DatasetSpec
    domain: Domain
    train: Dataset
    test: Dataset
    train_path: Path
    test_path: Path
    domain_path: Path
    domain_adjustments: dict[str, tuple[int, int]]


def _is_privci_root(path: Path) -> bool:
    return (
        (path / "config" / "journal" / "datasets.yaml").is_file()
        and (path / "src" / "privci_j").is_dir()
    )


def resolve_privci_root(start: Path | None = None) -> Path:
    """Locate the privci repository root containing config/journal/datasets.yaml."""
    anchor = Path(start).resolve() if start is not None else Path(__file__).resolve()
    candidates = [anchor, *anchor.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents]
    for cand in candidates:
        if _is_privci_root(cand):
            return cand
        nested = cand / "privci"
        if _is_privci_root(nested):
            return nested
    raise FileNotFoundError(
        "Could not locate privci repository root containing 'config/journal/datasets.yaml' "
        "and 'src/privci_j/'."
    )


def _missing_preprocessed_message(dataset: str, missing_path: Path) -> str:
    return (
        f"Missing preprocessed file for dataset '{dataset}': {missing_path}. "
        f"Run preprocessing first (no fallback to legacy configs): "
        f"PYTHONPATH=src python -m privci.preprocess --dataset {dataset} --config config/config.yaml"
    )


def resolve_dataset_dir(spec: DatasetSpec, *, repo_root: Path | None = None) -> Path:
    """Resolve `spec.data_dir` relative to the privci repository root."""
    if not spec.data_dir:
        raise ValueError(
            f"Dataset '{spec.name}' in journal config is missing 'data_dir'."
        )
    root = resolve_privci_root() if repo_root is None else Path(repo_root).resolve()
    ds_dir = Path(spec.data_dir)
    if not ds_dir.is_absolute():
        ds_dir = root / ds_dir
    if not ds_dir.is_dir():
        raise FileNotFoundError(_missing_preprocessed_message(spec.name, ds_dir))
    return ds_dir


def _validate_integer_frame(df: pd.DataFrame, cols: Sequence[str], source: str) -> pd.DataFrame:
    """Validate columns exist, contain no NaNs, and hold non-negative integers."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing domain column(s) {missing}.")

    out = df.loc[:, list(cols)].copy()
    for col in cols:
        ser = out[col]
        if ser.isna().any():
            raise ValueError(f"{source}: column '{col}' contains NaN values.")
        if pd.api.types.is_bool_dtype(ser.dtype):
            raise ValueError(f"{source}: column '{col}' must be integer-coded, got bool.")
        if pd.api.types.is_integer_dtype(ser.dtype):
            arr = ser.to_numpy(dtype=np.int64, copy=False)
        elif pd.api.types.is_float_dtype(ser.dtype):
            farr = ser.to_numpy(dtype=np.float64, copy=False)
            if not np.all(np.isfinite(farr)) or not np.all(np.floor(farr) == farr):
                raise ValueError(f"{source}: column '{col}' contains non-integer float values.")
            arr = farr.astype(np.int64)
        else:
            raise ValueError(
                f"{source}: column '{col}' must be integer-coded, got dtype {ser.dtype}."
            )
        if arr.size > 0 and int(arr.min()) < 0:
            raise ValueError(
                f"{source}: column '{col}' contains negative value {int(arr.min())}."
            )
        out[col] = arr
    return out


def load_real_domain(
    dataset_dir: Path,
    *,
    observed_dfs: Sequence[pd.DataFrame] = (),
    strict_domain: bool = True,
) -> tuple[Domain, dict[str, tuple[int, int]]]:
    """Load domain.json, reconciling public column_mappings.json cardinality when needed.

    Public ``column_mappings.json`` (``k``) is treated as the authoritative public
    discretization cardinality before inspecting any data rows, keeping the
    resulting ``Domain`` invariant across folds and subsamples (DP Golden Rule).
    When ``strict_domain=True`` (default), observed data exceeding the public
    cardinality raises ``ValueError`` instead of growing ``Domain`` from private rows.
    """
    ds_dir = Path(dataset_dir)
    dataset_name = ds_dir.name
    domain_path = ds_dir / "domain.json"
    if not domain_path.is_file():
        raise FileNotFoundError(_missing_preprocessed_message(dataset_name, domain_path))

    with domain_path.open("r", encoding="utf-8") as f:
        raw_domain = json.load(f)
    if not isinstance(raw_domain, dict) or not raw_domain:
        raise ValueError(f"Invalid domain.json at {domain_path}: expected non-empty mapping.")

    attrs = [str(k) for k in raw_domain.keys()]
    json_cards: dict[str, int] = {}
    for col, card in raw_domain.items():
        if isinstance(card, bool) or not isinstance(card, int) or card < 1:
            raise ValueError(f"{domain_path}: invalid cardinality {card!r} for column '{col}'.")
        json_cards[str(col)] = int(card)

    effective_cards = dict(json_cards)
    adjustments: dict[str, tuple[int, int]] = {}

    mappings_path = ds_dir / "column_mappings.json"
    mapping_cards: dict[str, int] = {}
    if mappings_path.is_file():
        with mappings_path.open("r", encoding="utf-8") as f:
            raw_mappings = json.load(f)
        if isinstance(raw_mappings, dict):
            for col in attrs:
                entry = raw_mappings.get(col)
                if isinstance(entry, dict) and "k" in entry:
                    mk = entry["k"]
                    if isinstance(mk, int) and not isinstance(mk, bool) and mk >= 1:
                        mapping_cards[col] = int(mk)

    expanded_from_mapping: list[str] = []
    for col in attrs:
        mk = mapping_cards.get(col)
        if mk is not None and mk > effective_cards[col]:
            adjustments[col] = (json_cards[col], mk)
            effective_cards[col] = mk
            expanded_from_mapping.append(f"{col}: {json_cards[col]}->{mk}")
    if expanded_from_mapping:
        warnings.warn(
            f"Dataset '{dataset_name}': expanded in-memory Domain from public "
            f"column_mappings.json k ({', '.join(expanded_from_mapping)}) because "
            f"domain.json recorded fewer unique bins.",
            UserWarning,
            stacklevel=2,
        )

    for idx, df in enumerate(observed_dfs):
        checked = _validate_integer_frame(df, attrs, f"{dataset_name}[{idx}]")
        for col in attrs:
            if len(checked) == 0:
                continue
            obs_max = int(checked[col].max())
            if obs_max >= effective_cards[col]:
                if strict_domain:
                    raise ValueError(
                        f"Dataset '{dataset_name}': column '{col}' has observed value {obs_max} "
                        f">= public domain cardinality {effective_cards[col]} (strict_domain=True)."
                    )
                new_card = obs_max + 1
                adjustments[col] = (json_cards[col], new_card)
                effective_cards[col] = new_card
                warnings.warn(
                    f"Dataset '{dataset_name}': column '{col}' observed max {obs_max} exceeds "
                    f"domain.json/column_mappings.json cardinality; falling back to {new_card}.",
                    UserWarning,
                    stacklevel=2,
                )

    dom = Domain(attrs, [effective_cards[c] for c in attrs])
    return dom, adjustments


def _get_dataset_spec(cfg: Mapping[str, Any], dataset: str) -> DatasetSpec:
    specs = load_dataset_specs(cfg)
    key = dataset.strip().lower()
    if key not in specs:
        raise ValueError(
            f"Unknown dataset '{dataset}' in journal config. Available: {sorted(specs)}."
        )
    return specs[key]


def load_real_fold(
    cfg: Mapping[str, Any],
    dataset: str,
    fold: int,
    *,
    n_frac: float = 1.0,
    seed: int = 0,
    repo_root: Path | None = None,
    strict_domain: bool = True,
) -> RealFoldData:
    """Load one preprocessed train/test fold aligned with config/journal/datasets.yaml."""
    if isinstance(fold, bool) or not isinstance(fold, (int, np.integer)) or int(fold) < 1:
        raise ValueError(f"fold must be an integer >= 1, got {fold!r}.")
    fold_int = int(fold)

    if not math.isfinite(n_frac) or n_frac <= 0.0 or n_frac > 1.0:
        raise ValueError(f"n_frac must be in (0, 1], got {n_frac!r}.")

    spec = _get_dataset_spec(cfg, dataset)
    ds_dir = resolve_dataset_dir(spec, repo_root=repo_root)

    domain_path = ds_dir / "domain.json"
    train_path = ds_dir / f"{spec.name}-{fold_int}-train.csv"
    test_path = ds_dir / f"{spec.name}-{fold_int}-test.csv"
    for req_path in (domain_path, train_path, test_path):
        if not req_path.is_file():
            raise FileNotFoundError(_missing_preprocessed_message(spec.name, req_path))

    train_raw = pd.read_csv(train_path, encoding="utf-8")
    test_raw = pd.read_csv(test_path, encoding="utf-8")
    if len(train_raw) == 0 or len(test_raw) == 0:
        raise ValueError(
            f"Dataset '{spec.name}' fold {fold_int} has empty split "
            f"(train={len(train_raw)}, test={len(test_raw)})."
        )

    dom, adjustments = load_real_domain(
        ds_dir,
        observed_dfs=(train_raw, test_raw),
        strict_domain=strict_domain,
    )
    spec.validate(dom.attrs)

    train_df = _validate_integer_frame(train_raw, dom.attrs, str(train_path))
    test_df = _validate_integer_frame(test_raw, dom.attrs, str(test_path))

    if n_frac < 1.0:
        n_sub = max(1, int(round(len(train_df) * float(n_frac))))
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(len(train_df), size=n_sub, replace=False))
        train_df = train_df.iloc[idx].reset_index(drop=True)

    return RealFoldData(
        dataset=spec.name,
        fold=fold_int,
        spec=spec,
        domain=dom,
        train=Dataset(train_df, dom),
        test=Dataset(test_df, dom),
        train_path=train_path,
        test_path=test_path,
        domain_path=domain_path,
        domain_adjustments=adjustments,
    )


def load_real_encoded(
    cfg: Mapping[str, Any],
    dataset: str,
    *,
    repo_root: Path | None = None,
    strict_domain: bool = True,
) -> tuple[Dataset, Domain, DatasetSpec, dict[str, tuple[int, int]]]:
    """Load the full preprocessed `<dataset>_encoded.csv` table and validated Domain."""
    spec = _get_dataset_spec(cfg, dataset)
    ds_dir = resolve_dataset_dir(spec, repo_root=repo_root)
    domain_path = ds_dir / "domain.json"
    encoded_path = ds_dir / f"{spec.name}_encoded.csv"
    for req_path in (domain_path, encoded_path):
        if not req_path.is_file():
            raise FileNotFoundError(_missing_preprocessed_message(spec.name, req_path))

    df_raw = pd.read_csv(encoded_path, encoding="utf-8")
    if len(df_raw) == 0:
        raise ValueError(f"Encoded dataset at {encoded_path} is empty.")
    dom, adjustments = load_real_domain(
        ds_dir,
        observed_dfs=(df_raw,),
        strict_domain=strict_domain,
    )
    spec.validate(dom.attrs)
    df = _validate_integer_frame(df_raw, dom.attrs, str(encoded_path))
    return Dataset(df, dom), dom, spec, adjustments
