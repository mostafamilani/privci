"""B2 Multi-CI benchmark: real dataset constraint cascades and synthetic non-nested conflicts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

from mbi import Dataset, Domain
import numpy as np
import pandas as pd

from privci_j.benchmarks.real import load_real_fold
from privci_j.constraints import CISpec, DatasetSpec, validate_constraints
from privci_j.seeding import set_global_seed


@dataclass(frozen=True)
class MultiCIScenario:
    """Loaded or generated B2 Multi-CI benchmark scenario with uniform metadata."""

    name: str
    benchmark: str
    dataset: str
    fold: int
    spec: DatasetSpec
    domain: Domain
    train: Dataset
    test: Dataset
    constraints: tuple[CISpec, ...]
    constraint_order: tuple[str, ...]
    n_constraints: int
    target_col: str
    sensitive_col: str


# E1-ranked constraint cascades per B1 dataset (exact domain.json attribute names).
B2_REAL_CASCADES: dict[str, tuple[CISpec, ...]] = {
    "adult": (
        CISpec(
            name="main",
            X=("gender",),
            Y=("income",),
            Z=("occupation", "educational-num", "hours-per-week"),
        ),
        CISpec(
            name="p1_marital_status",
            X=("marital-status",),
            Y=("income",),
            Z=("occupation", "educational-num", "hours-per-week", "gender"),
        ),
        CISpec(
            name="p2_age",
            X=("age",),
            Y=("income",),
            Z=("occupation", "educational-num", "hours-per-week", "gender"),
        ),
    ),
    "compas": (
        CISpec(
            name="main",
            X=("race",),
            Y=("is_recid",),
            Z=(),
        ),
        CISpec(
            name="p1_age_cat",
            X=("age_cat",),
            Y=("is_recid",),
            Z=("race",),
        ),
        CISpec(
            name="p2_priors_count",
            X=("priors_count",),
            Y=("is_recid",),
            Z=("race",),
        ),
        CISpec(
            name="p3_c_charge_degree",
            X=("c_charge_degree",),
            Y=("is_recid",),
            Z=("race",),
        ),
    ),
    "dutch": (
        CISpec(
            name="main",
            X=("sex",),
            Y=("occupation",),
            Z=("edu_level",),
        ),
        CISpec(
            name="p1_cur_eco_activity",
            X=("cur_eco_activity",),
            Y=("occupation",),
            Z=("edu_level", "sex"),
        ),
        CISpec(
            name="p2_household_size",
            X=("household_size",),
            Y=("occupation",),
            Z=("edu_level", "sex"),
        ),
        CISpec(
            name="p3_country_birth",
            X=("country_birth",),
            Y=("occupation",),
            Z=("edu_level", "sex"),
        ),
        CISpec(
            name="p4_economic_status",
            X=("economic_status",),
            Y=("occupation",),
            Z=("edu_level", "sex"),
        ),
    ),
    "german": (
        CISpec(
            name="main",
            X=("Sex",),
            Y=("Risk",),
            Z=("Duration", "Credit amount"),
        ),
        CISpec(
            name="p1_purpose",
            X=("Purpose",),
            Y=("Risk",),
            Z=("Duration", "Credit amount", "Sex"),
        ),
        CISpec(
            name="p2_age",
            X=("Age",),
            Y=("Risk",),
            Z=("Duration", "Credit amount", "Sex"),
        ),
        CISpec(
            name="p3_checking_account",
            X=("Checking account",),
            Y=("Risk",),
            Z=("Duration", "Credit amount", "Sex"),
        ),
        CISpec(
            name="p4_saving_accounts",
            X=("Saving accounts",),
            Y=("Risk",),
            Z=("Duration", "Credit amount", "Sex"),
        ),
    ),
    "law": (
        CISpec(
            name="main",
            X=("race",),
            Y=("pass_bar",),
            Z=("lsat", "ugpa"),
        ),
        CISpec(
            name="p1_zgpa",
            X=("zgpa",),
            Y=("pass_bar",),
            Z=("lsat", "ugpa", "race"),
        ),
        CISpec(
            name="prot2_male",
            X=("male",),
            Y=("pass_bar",),
            Z=("lsat", "ugpa"),
        ),
        CISpec(
            name="p2_decile1b",
            X=("decile1b",),
            Y=("pass_bar",),
            Z=("lsat", "ugpa", "race"),
        ),
        CISpec(
            name="p3_fam_inc",
            X=("fam_inc",),
            Y=("pass_bar",),
            Z=("lsat", "ugpa", "race"),
        ),
    ),
}


def max_b2_constraints(dataset: str) -> int:
    """Return the maximum number of B2 cascade constraints defined for dataset."""
    key = str(dataset).strip().lower()
    if key not in B2_REAL_CASCADES:
        raise ValueError(
            f"Unknown B2 real dataset '{dataset}'. Available: {sorted(B2_REAL_CASCADES)}."
        )
    return len(B2_REAL_CASCADES[key])


def load_b2_real_scenario(
    cfg: Mapping[str, Any],
    dataset: str,
    fold: int,
    n_constraints: int,
    *,
    n_frac: float = 1.0,
    seed: int = 0,
    repo_root: Path | None = None,
    strict_domain: bool = True,
) -> MultiCIScenario:
    """Load one B1 real fold with the first `n_constraints` B2 cascade constraints."""
    key = str(dataset).strip().lower()
    if key not in B2_REAL_CASCADES:
        raise ValueError(
            f"Unknown B2 real dataset '{dataset}'. Available: {sorted(B2_REAL_CASCADES)}."
        )
    cascade = B2_REAL_CASCADES[key]
    if isinstance(n_constraints, bool) or not isinstance(n_constraints, (int, np.integer)):
        raise ValueError(f"n_constraints must be an integer, got {n_constraints!r}.")
    nc = int(n_constraints)
    if nc < 1 or nc > len(cascade):
        raise ValueError(
            f"Dataset '{key}' supports 1..{len(cascade)} B2 constraints, got n_constraints={nc}."
        )

    fold_data = load_real_fold(
        cfg,
        key,
        fold,
        n_frac=n_frac,
        seed=seed,
        repo_root=repo_root,
        strict_domain=strict_domain,
    )
    constraints = cascade[:nc]
    validate_constraints(constraints, fold_data.domain.attrs)

    spec = DatasetSpec(
        name=key,
        roles=fold_data.spec.roles,
        constraints=constraints,
        ml=fold_data.spec.ml,
        data_dir=fold_data.spec.data_dir,
    )
    target_col = str(fold_data.spec.ml.get("label") or constraints[0].Y[0])
    sensitive_col = str(fold_data.spec.ml.get("protected") or constraints[0].X[0])

    return MultiCIScenario(
        name=f"{key}_k{nc}",
        benchmark="B2",
        dataset=key,
        fold=int(fold),
        spec=spec,
        domain=fold_data.domain,
        train=fold_data.train,
        test=fold_data.test,
        constraints=constraints,
        constraint_order=tuple(c.name for c in constraints),
        n_constraints=nc,
        target_col=target_col,
        sensitive_col=sensitive_col,
    )


def _validate_unit_prob(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}.")
    return fval


def generate_b2_synthetic_scenario(
    n_constraints: int = 3,
    *,
    n: int = 2000,
    n_test: int = 500,
    k: int = 2,
    n_protected: int = 5,
    proxy_strength: float = 0.75,
    corr_strength: float = 0.80,
    seed: int = 0,
) -> MultiCIScenario:
    """Generate a synthetic B2 scenario with non-nested constraints c_i: X_i _|_ Y | Z.

    Correlated X_1..X_p and Y share a latent factor U given Z plus a proxy W, so
    sequential post-release repair of c_2 resamples X_1 conditioned on (X_2, Y, Z)
    and re-breaks c_1 across repair cycles, whereas structural methods satisfy all
    constraints simultaneously.
    """
    if isinstance(n_constraints, bool) or not isinstance(n_constraints, (int, np.integer)):
        raise ValueError(f"n_constraints must be an integer, got {n_constraints!r}.")
    if isinstance(n_protected, bool) or not isinstance(n_protected, (int, np.integer)):
        raise ValueError(f"n_protected must be an integer, got {n_protected!r}.")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError(f"n must be an integer > 0, got {n!r}.")
    if isinstance(n_test, bool) or not isinstance(n_test, (int, np.integer)) or int(n_test) <= 0:
        raise ValueError(f"n_test must be an integer > 0, got {n_test!r}.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 2:
        raise ValueError(f"k must be an integer >= 2, got {k!r}.")

    nc = int(n_constraints)
    np_count = int(n_protected)
    n_int = int(n)
    n_test_int = int(n_test)
    k_int = int(k)
    if nc < 1 or nc > np_count:
        raise ValueError(
            f"n_constraints must be in [1, n_protected={np_count}], got {nc}."
        )
    p_str = _validate_unit_prob(proxy_strength, "proxy_strength")
    c_str = _validate_unit_prob(corr_strength, "corr_strength")

    seed_state = set_global_seed(seed)
    rng = seed_state.np_rng

    attrs = ["Z"] + [f"X{i}" for i in range(1, np_count + 1)] + ["W", "Y"]
    dom = Domain(attrs, [k_int] * len(attrs))

    def _draw_table(n_rows: int) -> pd.DataFrame:
        z = rng.integers(0, k_int, size=n_rows, dtype=np.int64)
        u_lat = rng.integers(0, k_int, size=n_rows, dtype=np.int64)
        cols: dict[str, np.ndarray] = {"Z": z}

        for i in range(1, np_count + 1):
            roll = rng.random(n_rows)
            noise = rng.integers(0, k_int, size=n_rows, dtype=np.int64)
            p_z = 0.2 * (1.0 - c_str)
            xi = np.where(
                roll < c_str,
                u_lat,
                np.where(roll < c_str + p_z, z, noise),
            )
            cols[f"X{i}"] = xi.astype(np.int64, copy=False)

        roll_w = rng.random(n_rows)
        noise_w = rng.integers(0, k_int, size=n_rows, dtype=np.int64)
        cols["W"] = np.where(roll_w < p_str, cols["X1"], noise_w).astype(
            np.int64, copy=False
        )

        roll_y = rng.random(n_rows)
        noise_y = rng.integers(0, k_int, size=n_rows, dtype=np.int64)
        p_yz = 0.3 * (1.0 - p_str)
        cols["Y"] = np.where(
            roll_y < p_str,
            u_lat,
            np.where(roll_y < p_str + p_yz, z, noise_y),
        ).astype(np.int64, copy=False)
        return pd.DataFrame({a: cols[a] for a in attrs})

    train_df = _draw_table(n_int)
    test_df = _draw_table(n_test_int)

    constraints = tuple(
        CISpec(name=f"c{i}", X=(f"X{i}",), Y=("Y",), Z=("Z",))
        for i in range(1, nc + 1)
    )
    validate_constraints(constraints, attrs)

    spec = DatasetSpec(
        name="b2_syn",
        roles={"protected": ("X1",), "outcome": ("Y",), "admissible": ("Z",)},
        constraints=constraints,
        ml={
            "inputs": [a for a in attrs if a != "Y"],
            "label": "Y",
            "protected": "X1",
        },
        data_dir=None,
    )
    spec.validate(dom.attrs)

    return MultiCIScenario(
        name=f"b2_syn_k{nc}",
        benchmark="B2",
        dataset="b2_syn",
        fold=1,
        spec=spec,
        domain=dom,
        train=Dataset(train_df, dom),
        test=Dataset(test_df, dom),
        constraints=constraints,
        constraint_order=tuple(c.name for c in constraints),
        n_constraints=nc,
        target_col="Y",
        sensitive_col="X1",
    )
