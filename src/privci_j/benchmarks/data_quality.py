"""B3 Data-Quality Scenarios: label leakage, default-value imputation, and selection bias."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import zlib

from mbi import Dataset, Domain
import numpy as np
import pandas as pd

from privci_j.benchmarks.real import load_real_fold
from privci_j.constraints import CISpec, DatasetSpec, validate_constraints
from privci_j.models import cmi_from_joint, empirical_marginal

B3_CORRUPTIONS: tuple[str, ...] = (
    "label_leakage",
    "default_imputation",
    "selection_bias",
)

B3_DEFAULT_STRENGTHS: dict[str, tuple[float, ...]] = {
    "label_leakage": (0.1, 0.3, 0.5),
    "default_imputation": (0.2, 0.5, 0.8),
    "selection_bias": (0.2, 0.5, 0.8),
}

B3_DEFAULT_SPECS: dict[str, dict[str, Any]] = {
    "adult": {
        "A": "gender",
        "B": "income",
        "Z": ("marital-status",),
        "default_val": 0,
    },
    "law": {
        "A": "male",
        "B": "pass_bar",
        "Z": ("race",),
        "default_val": 0,
    },
}


@dataclass(frozen=True)
class DataQualityScenario:
    """Loaded B3 clean + corrupted train/test fold with validated strict domain and CI spec."""

    name: str
    benchmark: str
    source_dataset: str
    corruption: str
    strength: float
    severity: str
    fold: int
    spec: DatasetSpec
    domain: Domain
    clean_train: Dataset
    corrupt_train: Dataset
    clean_test: Dataset
    constraint: CISpec
    clean_cmi: float
    corrupt_cmi: float
    n_clean: int
    n_corrupt: int
    attr_a: str
    attr_b: str
    attr_z: tuple[str, ...]


def _format_strength_token(val: float) -> str:
    fval = float(val)
    if abs(fval - round(fval)) < 1e-12:
        return str(int(round(fval)))
    return f"{fval:g}".replace(".", "p")


def b3_scenario_name(source_dataset: str, corruption: str, strength: float) -> str:
    """Return canonical B3 scenario identifier (e.g. adult_label_leakage_q0p3)."""
    ds = str(source_dataset).strip().lower()
    corr = str(corruption).strip().lower()
    return f"{ds}_{corr}_q{_format_strength_token(strength)}"


def classify_severity(
    corruption: str,
    strength: float,
    *,
    configured_levels: Sequence[float] | None = None,
) -> str:
    """Map corruption strength to 'low', 'med', or 'high' for faceted reporting."""
    corr = str(corruption).strip().lower()
    val = float(strength)
    if configured_levels is not None:
        levels = sorted({float(x) for x in configured_levels})
        if len(levels) >= 3:
            idx = int(np.argmin([abs(val - lv) for lv in levels]))
            if idx == 0:
                return "low"
            if idx == len(levels) - 1:
                return "high"
            return "med"
        if len(levels) == 2:
            return "low" if abs(val - levels[0]) <= abs(val - levels[1]) else "high"

    ref = B3_DEFAULT_STRENGTHS.get(corr, (0.1, 0.3, 0.5))
    idx = int(np.argmin([abs(val - lv) for lv in ref]))
    return ("low", "med", "high")[min(2, max(0, idx))]


def _validate_strength(q: float, *, allow_one: bool = False) -> float:
    fval = float(q)
    upper = 1.0 if allow_one else 1.0 - 1e-12
    if not math.isfinite(fval) or fval < 0.0 or fval > upper:
        bound_str = "[0, 1]" if allow_one else "[0, 1)"
        raise ValueError(f"Corruption strength q must be finite and in {bound_str}, got {q!r}.")
    return fval


def _assert_strict_domain(df: pd.DataFrame, domain: Domain, context: str) -> pd.DataFrame:
    """Verify exact columns, non-null integer dtypes, and strict public domain bounds."""
    if len(df) == 0:
        raise ValueError(f"{context}: corrupted DataFrame is empty.")
    attrs = list(domain.attrs)
    missing = [c for c in attrs if c not in df.columns]
    if missing:
        raise ValueError(f"{context}: missing domain columns {missing}.")

    out = df.loc[:, attrs].copy()
    for col in attrs:
        ser = out[col]
        if ser.isna().any():
            raise ValueError(f"{context}: column '{col}' contains NaN values.")
        if pd.api.types.is_bool_dtype(ser.dtype) or not pd.api.types.is_integer_dtype(ser.dtype):
            raise ValueError(
                f"{context}: column '{col}' must remain integer-coded, got dtype {ser.dtype}."
            )
        arr = ser.to_numpy(dtype=np.int64, copy=False)
        card = int(domain[col])
        min_v = int(arr.min())
        max_v = int(arr.max())
        if min_v < 0 or max_v >= card:
            raise ValueError(
                f"{context}: column '{col}' out-of-domain values [{min_v}, {max_v}] "
                f"for public cardinality {card} (strict_domain=True)."
            )
    return out


def inject_label_leakage(
    df: pd.DataFrame,
    domain: Domain,
    attr_a: str,
    attr_b: str,
    q: float,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Replace A by an in-domain copy/projection of B with probability q."""
    q_val = _validate_strength(q, allow_one=True)
    if attr_a not in domain or attr_b not in domain:
        raise ValueError(f"Attributes ({attr_a!r}, {attr_b!r}) must belong to domain {domain.attrs}.")

    out = df.copy()
    n = len(out)
    mask = rng.random(n) < q_val
    b_vals = out[attr_b].to_numpy(dtype=np.int64, copy=False)
    card_a = int(domain[attr_a])
    card_b = int(domain[attr_b])
    if card_b <= card_a:
        mapped_b = b_vals
    else:
        mapped_b = np.clip(
            np.floor(b_vals.astype(np.float64) * float(card_a) / float(card_b)).astype(np.int64),
            0,
            card_a - 1,
        )
    a_vals = out[attr_a].to_numpy(dtype=np.int64, copy=True)
    a_vals[mask] = mapped_b[mask]
    out[attr_a] = a_vals
    return out


def inject_default_imputation(
    df: pd.DataFrame,
    domain: Domain,
    attr_a: str,
    attr_b: str,
    q: float,
    *,
    default_val: int = 0,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Drop A with probability q when B is positive, then impute with an in-domain default."""
    q_val = _validate_strength(q, allow_one=True)
    if attr_a not in domain or attr_b not in domain:
        raise ValueError(f"Attributes ({attr_a!r}, {attr_b!r}) must belong to domain {domain.attrs}.")
    card_a = int(domain[attr_a])
    card_b = int(domain[attr_b])
    d_val = int(default_val)
    if d_val < 0 or d_val >= card_a:
        raise ValueError(
            f"default_val={d_val} must lie in [0, {card_a - 1}] for '{attr_a}' (strict_domain=True)."
        )

    out = df.copy()
    b_vals = out[attr_b].to_numpy(dtype=np.int64, copy=False)
    b_pos = b_vals >= max(1, card_b // 2)
    miss = b_pos & (rng.random(len(out)) < q_val)

    a_vals = out[attr_a].to_numpy(dtype=np.int64, copy=True)
    a_vals[miss] = d_val
    out[attr_a] = a_vals
    return out


def inject_selection_bias(
    df: pd.DataFrame,
    domain: Domain,
    attr_a: str,
    attr_b: str,
    q: float,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Keep each row with probability 1.0 when (A%2)==(B%2) and (1-q) otherwise."""
    q_val = _validate_strength(q, allow_one=False)
    if attr_a not in domain or attr_b not in domain:
        raise ValueError(f"Attributes ({attr_a!r}, {attr_b!r}) must belong to domain {domain.attrs}.")

    a_vals = df[attr_a].to_numpy(dtype=np.int64, copy=False)
    b_vals = df[attr_b].to_numpy(dtype=np.int64, copy=False)
    concordant = (a_vals % 2) == (b_vals % 2)
    p_keep = np.where(concordant, 1.0, 1.0 - q_val)
    keep = rng.random(len(df)) < p_keep
    out = df.loc[keep].reset_index(drop=True)
    if len(out) < 2:
        raise ValueError(
            f"Selection bias with q={q_val} left too few rows ({len(out)})."
        )
    return out


def _seed_from_parts(*parts: Any) -> int:
    payload = ":".join(str(p) for p in parts).encode("utf-8")
    return int(zlib.crc32(payload) & 0x7FFFFFFF)


def _resolve_b3_attr_spec(
    cfg: Mapping[str, Any],
    source_dataset: str,
    attr_override: Mapping[str, Any] | None,
) -> dict[str, Any]:
    ds_key = str(source_dataset).strip().lower()
    if attr_override is not None:
        raw = dict(attr_override)
    else:
        e7_cfg = cfg.get("e7") or {}
        b3_specs = e7_cfg.get("b3_specs") or {}
        if ds_key in b3_specs:
            raw = dict(b3_specs[ds_key])
        elif ds_key in B3_DEFAULT_SPECS:
            raw = dict(B3_DEFAULT_SPECS[ds_key])
        else:
            raise ValueError(
                f"No B3 attribute spec configured for '{source_dataset}'. "
                f"Built-in defaults: {sorted(B3_DEFAULT_SPECS)}; or provide e7.b3_specs.{ds_key} in YAML."
            )

    attr_a = str(raw["A"])
    attr_b = str(raw["B"])
    raw_z = raw.get("Z", ())
    if isinstance(raw_z, str):
        attr_z = (raw_z,)
    else:
        attr_z = tuple(str(z) for z in raw_z)
    default_val = int(raw.get("default_val", 0))
    return {"A": attr_a, "B": attr_b, "Z": attr_z, "default_val": default_val}


def load_b3_scenario(
    cfg: Mapping[str, Any],
    source_dataset: str,
    fold: int,
    corruption: str,
    strength: float,
    *,
    seed: int = 0,
    repo_root: Path | None = None,
    strict_domain: bool = True,
    attr_override: Mapping[str, Any] | None = None,
    configured_levels: Sequence[float] | None = None,
) -> DataQualityScenario:
    """Load clean real fold and inject one B3 corruption onto train_df under strict_domain=True."""
    ds_key = str(source_dataset).strip().lower()
    corr_key = str(corruption).strip().lower()
    if corr_key not in B3_CORRUPTIONS:
        raise ValueError(
            f"Unknown B3 corruption {corruption!r}; expected one of {B3_CORRUPTIONS}."
        )

    fold_data = load_real_fold(
        cfg,
        ds_key,
        int(fold),
        n_frac=1.0,
        seed=int(seed),
        repo_root=repo_root,
        strict_domain=strict_domain,
    )
    dom = fold_data.domain
    clean_train_df = fold_data.train.df.copy()
    clean_test_df = fold_data.test.df.copy()

    b3_attr = _resolve_b3_attr_spec(cfg, ds_key, attr_override)
    attr_a = b3_attr["A"]
    attr_b = b3_attr["B"]
    attr_z = tuple(b3_attr["Z"])
    default_val = int(b3_attr["default_val"])

    constraint = CISpec(
        name="dq_clean",
        X=(attr_a,),
        Y=(attr_b,),
        Z=attr_z,
    )
    validate_constraints((constraint,), dom.attrs)

    corr_seed = _seed_from_parts(
        "b3", ds_key, int(fold), corr_key, f"{float(strength):.6g}", int(seed)
    )
    rng = np.random.default_rng(corr_seed)

    if corr_key == "label_leakage":
        corrupt_df = inject_label_leakage(
            clean_train_df, dom, attr_a, attr_b, float(strength), rng=rng
        )
    elif corr_key == "default_imputation":
        corrupt_df = inject_default_imputation(
            clean_train_df,
            dom,
            attr_a,
            attr_b,
            float(strength),
            default_val=default_val,
            rng=rng,
        )
    else:
        corrupt_df = inject_selection_bias(
            clean_train_df, dom, attr_a, attr_b, float(strength), rng=rng
        )

    if strict_domain:
        corrupt_df = _assert_strict_domain(
            corrupt_df,
            dom,
            f"B3 {ds_key}/{corr_key}/q={strength}",
        )

    c_attrs = (attr_a, attr_b) + attr_z
    clean_joint = empirical_marginal(clean_train_df, dom, c_attrs)
    corrupt_joint = empirical_marginal(corrupt_df, dom, c_attrs)
    clean_cmi = float(cmi_from_joint(clean_joint, 1, 1, len(attr_z)))
    corrupt_cmi = float(cmi_from_joint(corrupt_joint, 1, 1, len(attr_z)))

    ml_cfg = dict(fold_data.spec.ml)
    ml_cfg["protected"] = attr_a
    ml_cfg["label"] = attr_b
    ml_cfg["inputs"] = [a for a in dom.attrs if a != attr_b]

    scenario_name = b3_scenario_name(ds_key, corr_key, float(strength))
    severity = classify_severity(
        corr_key, float(strength), configured_levels=configured_levels
    )
    spec = DatasetSpec(
        name=scenario_name,
        roles={
            "protected": (attr_a,),
            "outcome": (attr_b,),
            "admissible": attr_z,
        },
        constraints=(constraint,),
        ml=ml_cfg,
        data_dir=fold_data.spec.data_dir,
    )
    spec.validate(dom.attrs)

    return DataQualityScenario(
        name=scenario_name,
        benchmark="B3",
        source_dataset=ds_key,
        corruption=corr_key,
        strength=float(strength),
        severity=severity,
        fold=int(fold),
        spec=spec,
        domain=dom,
        clean_train=Dataset(clean_train_df, dom),
        corrupt_train=Dataset(corrupt_df, dom),
        clean_test=Dataset(clean_test_df, dom),
        constraint=constraint,
        clean_cmi=clean_cmi,
        corrupt_cmi=corrupt_cmi,
        n_clean=len(clean_train_df),
        n_corrupt=len(corrupt_df),
        attr_a=attr_a,
        attr_b=attr_b,
        attr_z=attr_z,
    )
