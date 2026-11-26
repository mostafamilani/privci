"""Tests for B4 controlled synthetic benchmark, ground-truth invariants, and E1 B4 extension."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from privci_j.benchmarks.synthetic import (
    B4Spec,
    SyntheticBNModel,
    b4_scenario_name,
    build_b4_model,
    generate_b4_dataset,
    parse_b4_spec,
)
from privci_j.experiments.e1 import E1_CSV_COLUMNS, run_e1
from privci_j.metrics.fidelity import tvd_k
from privci_j.metrics.theory import bestsplit_waterfall_model, compute_best_split_model
from privci_j.models import ArrayModel, exact_model_cmi


def test_b4_ground_truth_invariants() -> None:
    """Verify exact CMI/price invariants across B4 knobs (a, b, c, m, one-sided/noise)."""
    # 1. a=0, c=0 => repair_cost == 0 and price == 0
    m_a0, dom_a0, spec_a0 = build_b4_model(B4Spec(a=0.0, b=0.8, c=0.0, m=1, k=2, d=6))
    assert isinstance(m_a0, ArrayModel)
    bs_a0 = compute_best_split_model(m_a0, spec_a0.constraints[0])
    assert math.isclose(bs_a0.repair_cost, 0.0, abs_tol=1e-12)
    assert math.isclose(bs_a0.price, 0.0, abs_tol=1e-12)

    # 2. b=0, c=0 => repair_cost == 0 and price == 0
    m_b0, _, spec_b0 = build_b4_model(B4Spec(a=0.8, b=0.0, c=0.0, m=1, k=2, d=6))
    bs_b0 = compute_best_split_model(m_b0, spec_b0.constraints[0])
    assert math.isclose(bs_b0.repair_cost, 0.0, abs_tol=1e-12)
    assert math.isclose(bs_b0.price, 0.0, abs_tol=1e-12)

    # 3. a=0, b=0, c=0.2 => repair_cost > 0 and price == 0
    m_c, _, spec_c = build_b4_model(B4Spec(a=0.0, b=0.0, c=0.2, m=1, k=2, d=6))
    bs_c = compute_best_split_model(m_c, spec_c.constraints[0])
    assert bs_c.repair_cost > 1e-4
    assert math.isclose(bs_c.price, 0.0, abs_tol=1e-12)

    # 4. Monotonicity in a (fixed b=0.6, m=1), in b (fixed a=0.6, m=1), and symmetric a=b=s
    strengths = (0.0, 0.2, 0.4, 0.6, 0.8)
    rc_a, bc_a = [], []
    for a_val in strengths:
        mod, _, dsp = build_b4_model(B4Spec(a=a_val, b=0.6, c=0.0, m=1, k=2, d=6))
        bs = compute_best_split_model(mod, dsp.constraints[0])
        rc_a.append(bs.repair_cost)
        bc_a.append(bs.bestsplit_cost)
        if a_val > 0.0:
            assert bs.price > 0.0
    assert all(rc_a[i] < rc_a[i + 1] for i in range(len(strengths) - 1))
    assert all(bc_a[i] < bc_a[i + 1] for i in range(len(strengths) - 1))

    rc_b, bc_b = [], []
    for b_val in strengths:
        mod, _, dsp = build_b4_model(B4Spec(a=0.6, b=b_val, c=0.0, m=1, k=2, d=6))
        bs = compute_best_split_model(mod, dsp.constraints[0])
        rc_b.append(bs.repair_cost)
        bc_b.append(bs.bestsplit_cost)
        if b_val > 0.0:
            assert bs.price > 0.0
    assert all(rc_b[i] < rc_b[i + 1] for i in range(len(strengths) - 1))
    assert all(bc_b[i] < bc_b[i + 1] for i in range(len(strengths) - 1))

    pr_sym = []
    for s_val in strengths:
        mod, _, dsp = build_b4_model(B4Spec(a=s_val, b=s_val, c=0.0, m=1, k=2, d=6))
        bs = compute_best_split_model(mod, dsp.constraints[0])
        pr_sym.append(bs.price)
    assert all(pr_sym[i] < pr_sym[i + 1] for i in range(len(strengths) - 1))

    # 5. m-invariance: repair_cost is invariant across m in {1, 2, 4} and price > 0
    rc_m = []
    for m_val in (1, 2, 4):
        mod, _, dsp = build_b4_model(B4Spec(a=0.8, b=0.8, c=0.0, m=m_val, k=2, d=8))
        bs = compute_best_split_model(mod, dsp.constraints[0])
        rc_m.append(bs.repair_cost)
        assert bs.price > 0.0
    assert math.isclose(rc_m[0], rc_m[1], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(rc_m[1], rc_m[2], rel_tol=1e-12, abs_tol=1e-12)

    # 6. One-sided (UX, UY) and noise (N) attributes have zero population waterfall delta
    mod_p, _, dsp_p = build_b4_model(
        B4Spec(a=0.6, b=0.6, c=0.0, m=1, k=2, d=7, n_x_only=1, n_y_only=1, n_noise=1)
    )
    bs_p = compute_best_split_model(mod_p, dsp_p.constraints[0])
    wf_p = bestsplit_waterfall_model(mod_p, bs_p)
    assert wf_p["W1"] > 1e-3
    assert math.isclose(wf_p["UX1"], 0.0, abs_tol=1e-12)
    assert math.isclose(wf_p["UY1"], 0.0, abs_tol=1e-12)
    assert math.isclose(wf_p["N1"], 0.0, abs_tol=1e-12)
    assert math.isclose(
        bs_p.repair_cost + sum(wf_p.values()),
        bs_p.bestsplit_cost,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_b4_seeding_convergence_and_high_dim_scaling() -> None:
    """Verify deterministic seeding, empirical convergence to true_model, and d=20 scaling."""
    spec = B4Spec(a=0.6, b=0.6, c=0.1, m=1, k=2, d=6)
    d1 = generate_b4_dataset(spec, n=2000, seed=13, n_test=200)
    d2 = generate_b4_dataset(spec, n=2000, seed=13, n_test=200)
    assert d1.dataset == b4_scenario_name(spec)
    pd.testing.assert_frame_equal(d1.train.df, d2.train.df)
    assert d1.test is not None and d2.test is not None
    pd.testing.assert_frame_equal(d1.test.df, d2.test.df)
    assert d1.true_opt_repair is not None
    assert math.isclose(
        exact_model_cmi(d1.true_opt_repair, d1.spec.constraints[0]),
        0.0,
        abs_tol=1e-12,
    )

    # Large-sample convergence to true_model
    d_big = generate_b4_dataset(spec, n=20_000, seed=5)
    assert tvd_k(d_big.true_model, d_big.train.df, d_big.domain, k=1) < 0.02
    assert tvd_k(d_big.true_model, d_big.train.df, d_big.domain, k=2) < 0.025

    # High-dimensional scaling (d=20, k=2 => 2^20 > 1e6 cells) uses SyntheticBNModel without OOM
    spec_20 = B4Spec(a=0.6, b=0.6, c=0.0, m=1, k=2, d=20)
    d_20 = generate_b4_dataset(spec_20, n=500, seed=11)
    assert isinstance(d_20.true_model, SyntheticBNModel)
    assert d_20.true_opt_repair is None
    cmi_20 = exact_model_cmi(d_20.true_model, d_20.spec.constraints[0])
    # Must match the d=6 exact model CMI with identical (a, b, c, m, k, s_z)
    m_ref, _, dsp_ref = build_b4_model(B4Spec(a=0.6, b=0.6, c=0.0, m=1, k=2, d=6))
    assert math.isclose(cmi_20, exact_model_cmi(m_ref, dsp_ref.constraints[0]), rel_tol=1e-12, abs_tol=1e-12)


def test_e1_b4_extension_smoke(tmp_path: Path) -> None:
    """Verify run_e1(..., benchmark='B4') writes B4 rows and preserves cached B1."""
    from privci_j.benchmarks.real import resolve_privci_root

    privci_root = resolve_privci_root()
    fast_cfg = privci_root / "config" / "journal" / "fast.yaml"

    scenarios = [
        B4Spec(a=0.0, b=0.0, c=0.0, m=1, k=2, d=6),
        B4Spec(a=0.8, b=0.8, c=0.0, m=1, k=2, d=6),
    ]
    out_csv = run_e1(
        fast_cfg,
        out_dir=tmp_path,
        benchmark="B4",
        b4_scenarios=scenarios,
        b4_n=1000,
        b4_seed=0,
    )
    assert out_csv.is_file()
    df = pd.read_csv(out_csv)
    assert tuple(df.columns) == E1_CSV_COLUMNS
    assert int(df.isna().sum().sum()) == 0
    assert set(df["benchmark"]) == {"B4"}
    assert set(df["method"]) == {"best_split", "chow_liu", "chow_liu_ci"}

    for ds in df["dataset"].unique():
        sub_bs = df[(df["dataset"] == ds) & (df["method"] == "best_split")]
        rc = float(sub_bs[sub_bs["metric"] == "repair_cost"]["value"].iloc[0])
        bc = float(sub_bs[sub_bs["metric"] == "bestsplit_cost"]["value"].iloc[0])
        wf = float(sub_bs[sub_bs["metric"] == "waterfall_delta"]["value"].sum())
        assert math.isclose(rc + wf, bc, rel_tol=1e-10, abs_tol=1e-10)


def test_b4_scenario_name_canonical_across_serialization() -> None:
    """b4_scenario_name omits _f... when free counts match defaults, surviving round-trip."""
    spec_default = B4Spec(a=0, b=0, c=0, m=1, k=2, d=6)
    spec_explicit_default = B4Spec(
        a=0, b=0, c=0, m=1, k=2, d=6, n_x_only=1, n_y_only=1, n_noise=0
    )
    spec_roundtrip = parse_b4_spec(spec_default.to_dict())
    assert b4_scenario_name(spec_default) == "b4_a0_b0_c0_m1_k2_d6"
    assert b4_scenario_name(spec_explicit_default) == "b4_a0_b0_c0_m1_k2_d6"
    assert b4_scenario_name(spec_roundtrip) == "b4_a0_b0_c0_m1_k2_d6"

    spec_nondefault = B4Spec(
        a=0, b=0, c=0, m=1, k=2, d=6, n_x_only=2, n_y_only=0, n_noise=0
    )
    spec_nondefault_rt = parse_b4_spec(spec_nondefault.to_dict())
    assert b4_scenario_name(spec_nondefault) == "b4_a0_b0_c0_m1_k2_d6_f2_0_0"
    assert b4_scenario_name(spec_nondefault_rt) == "b4_a0_b0_c0_m1_k2_d6_f2_0_0"

    spec_d7_default = B4Spec(a=0.4, b=0.4, c=0, m=1, k=2, d=7)
    spec_d7_rt = parse_b4_spec(spec_d7_default.to_dict())
    assert b4_scenario_name(spec_d7_default) == "b4_a0p4_b0p4_c0_m1_k2_d7"
    assert b4_scenario_name(spec_d7_rt) == "b4_a0p4_b0p4_c0_m1_k2_d7"

    spec_d7_custom = B4Spec(
        a=0.4, b=0.4, c=0, m=1, k=2, d=7, n_x_only=2, n_y_only=1, n_noise=0
    )
    spec_d7_custom_rt = parse_b4_spec(spec_d7_custom.to_dict())
    assert b4_scenario_name(spec_d7_custom) == "b4_a0p4_b0p4_c0_m1_k2_d7_f2_1_0"
    assert b4_scenario_name(spec_d7_custom_rt) == "b4_a0p4_b0p4_c0_m1_k2_d7_f2_1_0"
