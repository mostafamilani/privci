"""Unit tests for B2 Multi-CI benchmark, multi-CI structural enforcement, and sequential repair conflicts."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from privci_j.benchmarks.multi_ci import (
    B2_REAL_CASCADES,
    MultiCIScenario,
    generate_b2_synthetic_scenario,
    load_b2_real_scenario,
    max_b2_constraints,
)
from privci_j.benchmarks.real import resolve_privci_root
from privci_j.constraints import load_journal_config
from privci_j.methods import (
    PreFairG,
    PrivCIAIM,
    PrivCIMST,
    PrivCIPrivBayes,
    PrivCIR,
)
from privci_j.models import cmi_sampling_floor, exact_model_cmi
from privci_j.repair import sequential_repair_table


def test_b2_real_cascades_strict_domain_and_cap_validation() -> None:
    """All 5 B1 datasets load cleanly under default strict_domain=True up to their cascade caps."""
    privci_root = resolve_privci_root()
    cfg = load_journal_config(privci_root / "config" / "journal" / "base.yaml")

    expected_caps = {"adult": 3, "compas": 4, "dutch": 5, "german": 5, "law": 5}
    for ds_name, expected_cap in expected_caps.items():
        assert max_b2_constraints(ds_name) == expected_cap

        sc1 = load_b2_real_scenario(cfg, ds_name, fold=1, n_constraints=1, repo_root=privci_root)
        sc_max = load_b2_real_scenario(
            cfg, ds_name, fold=1, n_constraints=expected_cap, repo_root=privci_root
        )
        assert isinstance(sc1, MultiCIScenario)
        assert sc1.benchmark == "B2"
        assert sc1.n_constraints == 1
        assert sc_max.n_constraints == expected_cap
        assert len(sc_max.constraints) == expected_cap
        assert sc_max.constraint_order == tuple(
            c.name for c in B2_REAL_CASCADES[ds_name]
        )
        assert sc_max.target_col in sc_max.domain.attrs
        assert sc_max.sensitive_col in sc_max.domain.attrs

        with pytest.raises(ValueError, match="supports 1\\.\\."):
            load_b2_real_scenario(
                cfg,
                ds_name,
                fold=1,
                n_constraints=expected_cap + 1,
                repo_root=privci_root,
            )
        with pytest.raises(ValueError, match="supports 1\\.\\."):
            load_b2_real_scenario(
                cfg, ds_name, fold=1, n_constraints=0, repo_root=privci_root
            )

    # Law specifically includes non-nested 2nd protected attribute `male` at index 2 (k>=3)
    sc_law = load_b2_real_scenario(cfg, "law", fold=1, n_constraints=3, repo_root=privci_root)
    assert "prot2_male" in sc_law.constraint_order
    assert sc_law.constraints[2].X == ("male",)
    assert sc_law.constraints[2].Z == ("lsat", "ugpa")


def test_b2_synthetic_scenario_schema_and_determinism() -> None:
    """generate_b2_synthetic_scenario has fixed domain, target/sensitive metadata, and fixed-seed determinism."""
    sc_a = generate_b2_synthetic_scenario(n_constraints=3, n=400, n_test=100, seed=17)
    sc_b = generate_b2_synthetic_scenario(n_constraints=3, n=400, n_test=100, seed=17)
    sc_5 = generate_b2_synthetic_scenario(n_constraints=5, n=400, n_test=100, seed=17)

    assert sc_a.domain == sc_5.domain
    assert sc_a.target_col == "Y"
    assert sc_a.sensitive_col == "X1"
    assert len(sc_a.constraints) == 3
    assert len(sc_5.constraints) == 5
    assert sc_a.constraint_order == ("c1", "c2", "c3")
    assert len(sc_a.train.df) == 400 and len(sc_a.test.df) == 100
    pd.testing.assert_frame_equal(sc_a.train.df, sc_b.train.df)
    pd.testing.assert_frame_equal(sc_a.test.df, sc_b.test.df)

    with pytest.raises(ValueError):
        generate_b2_synthetic_scenario(n_constraints=6, n_protected=5)


def test_multi_ci_structural_exact_zero_cmi_and_privcir_guard() -> None:
    """PrivCI-{MST,AIM,PrivBayes} and PreFairG achieve exact_model_cmi <= 1e-8 across all constraints."""
    sc = generate_b2_synthetic_scenario(n_constraints=3, n=1000, n_test=200, seed=5)
    rho = 1.5

    synths = [
        ("privci_mst", lambda: PrivCIMST(md_iters_select=120, md_iters_final=200)),
        ("privci_aim", lambda: PrivCIAIM(degree=2, rounds=8, max_iters=80, final_iters=80)),
        ("privci_privbayes", lambda: PrivCIPrivBayes(admission_mode="dsep", degree=2)),
        ("prefair_g", lambda: PreFairG(md_iters_select=120, md_iters_final=200)),
    ]

    for name, factory in synths:
        res1 = factory().fit(sc.train, sc.domain, sc.constraints, rho=rho, seed=11)
        res2 = factory().fit(sc.train, sc.domain, sc.constraints, rho=rho, seed=11)

        res1.ledger.assert_within_budget()
        assert res1.ledger.spent <= rho + 1e-12
        for entry in res1.ledger.entries:
            if entry.mechanism == "gaussian":
                assert math.isclose(
                    entry.params["sensitivity"], math.sqrt(2.0), rel_tol=1e-12
                )

        # Simultaneous exact model_cmi <= 1e-8 across ALL 3 constraints
        for c in sc.constraints:
            cmi_val = exact_model_cmi(res1.model, c)
            assert cmi_val <= 1e-8, f"{name} violated {c.name}: model_cmi={cmi_val}"

        # Determinism
        assert res1.ledger.as_tuples() == res2.ledger.as_tuples()
        pd.testing.assert_frame_equal(res1.sample(100), res2.sample(100))

    with pytest.raises(ValueError, match="at most 1 CI constraint"):
        PrivCIR(pmd_iters=100).fit(sc.train, sc.domain, sc.constraints, rho=rho, seed=11)


def test_b2_syn_sequential_repair_conflict_vs_structural() -> None:
    """Sequential +repair (1- and 3-cycle) leaves residual CMI on c1 after repairing later constraints, unlike structural."""
    sc = generate_b2_synthetic_scenario(
        n_constraints=5,
        n=4000,
        n_test=500,
        proxy_strength=0.80,
        corr_strength=0.80,
        seed=23,
    )
    c1 = sc.constraints[0]
    c_last = sc.constraints[-1]
    floor_c1 = cmi_sampling_floor(sc.domain, c1, len(sc.train.df))

    for cycles in (1, 3):
        rep_df, logs = sequential_repair_table(
            sc.train.df,
            sc.constraints,
            method="optimal",
            cycles=cycles,
            domain=sc.domain,
            seed=7,
        )
        assert len(logs) == len(sc.constraints) * cycles
        final_log = logs[-1]
        assert final_log["constraint"] == c_last.name
        c1_resid = final_log["residual_cmi"][c1.name]
        last_resid = final_log["residual_cmi"][c_last.name]

        # Repairing c_last drives c_last near the sampling floor while re-breaking c1 well above 5x floor
        assert last_resid < max(5.0 * floor_c1, 0.005)
        assert c1_resid > 5.0 * floor_c1, (
            f"Expected sequential repair conflict on c1 after {cycles} cycle(s), "
            f"got c1_resid={c1_resid:.6f}, floor={floor_c1:.6f}"
        )
        assert len(rep_df) == len(sc.train.df)

    # Structural enforcement satisfies ALL constraints simultaneously
    for synth in (
        PrivCIMST(md_iters_select=120, md_iters_final=200),
        PrivCIPrivBayes(admission_mode="dsep", degree=2),
    ):
        res = synth.fit(sc.train, sc.domain, sc.constraints, rho=1.5, seed=7)
        for c in sc.constraints:
            assert exact_model_cmi(res.model, c) <= 1e-8
