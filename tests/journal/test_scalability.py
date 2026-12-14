"""Unit tests for B5 Scalability benchmark, admission micro-benchmark, and E5/E9 configs."""

from __future__ import annotations

import math
import time

import pandas as pd
import pytest

from privci_j.admission import MultiSepIndex
from privci_j.benchmarks.real import resolve_privci_root
from privci_j.benchmarks.scalability import (
    B5Spec,
    _legacy_path_admits,
    b5_scenario_name,
    benchmark_admission_overhead,
    build_b5_constraints,
    default_b5_scenarios,
    generate_b5_dataset,
    parse_b5_spec,
)
from privci_j.benchmarks.synthetic import SyntheticBNModel
from privci_j.constraints import load_journal_config
from privci_j.ledger import eps_delta_to_rho
from privci_j.methods import AIM, MST, PrivBayes, PrivCIAIM, PrivCIMST, PrivCIPrivBayes
from privci_j.models import exact_model_cmi


def test_b5_spec_constraints_and_defaults() -> None:
    """Validate B5Spec bounds, canonical naming, constraint generation, and fast/base presets."""
    spec = parse_b5_spec(
        {"d": 20, "k": 2, "n": 5000, "n_constraints": 3, "sweep": "constraints"}
    )
    assert spec == B5Spec(d=20, k=2, n=5000, n_constraints=3, sweep="constraints")
    assert b5_scenario_name(spec) == "b5_d20_k2_n5000_c3"
    assert spec.to_dict()["n_constraints"] == 3

    fast_specs = default_b5_scenarios("fast")
    base_specs = default_b5_scenarios("base")
    assert len({b5_scenario_name(s) for s in fast_specs}) == len(fast_specs)
    assert len({b5_scenario_name(s) for s in base_specs}) == len(base_specs)
    assert any(s.d == 50 for s in fast_specs)
    assert any(s.d == 100 for s in base_specs)
    assert any(s.n_constraints == 5 for s in fast_specs)

    with pytest.raises(ValueError, match="n_constraints"):
        B5Spec(d=6, n_constraints=5)
    with pytest.raises(ValueError, match="d"):
        B5Spec(d=4, m=2)
    with pytest.raises(ValueError, match="n_constraints"):
        build_b5_constraints(["Z", "X", "Y", "W1"], n_constraints=3)


@pytest.mark.parametrize(
    "d,k,n_constraints",
    [
        (10, 4, 1),
        (20, 2, 5),
        (50, 2, 3),
        (100, 2, 1),
    ],
)
def test_b5_high_dim_generation_no_joint_materialization_and_determinism(
    d: int,
    k: int,
    n_constraints: int,
) -> None:
    """High-dimensional B5 generation runs in O(n*d) memory/time without k^d materialization."""
    spec = B5Spec(d=d, k=k, n=400, n_constraints=n_constraints, sweep="dim")
    b5_a = generate_b5_dataset(spec, seed=19)
    b5_b = generate_b5_dataset(spec, seed=19)

    assert len(b5_a.domain.attrs) == d
    assert all(b5_a.domain[a] == k for a in b5_a.domain.attrs)
    assert len(b5_a.spec.constraints) == n_constraints
    assert isinstance(b5_a.true_model, SyntheticBNModel)
    assert b5_a.true_opt_repair is None
    assert b5_a.train.df.shape == (400, d)
    pd.testing.assert_frame_equal(b5_a.train.df, b5_b.train.df)

    for col in b5_a.domain.attrs:
        assert int(b5_a.train.df[col].min()) >= 0
        assert int(b5_a.train.df[col].max()) < k


def test_admission_overhead_microbenchmark() -> None:
    """MultiSepIndex and DSepIndex micro-benchmark scales cleanly across d in {10..100} and |C| in {1..5}."""
    rows = benchmark_admission_overhead(
        d_list=(10, 20, 50, 100),
        n_constraints_list=(1, 2, 3, 5),
        n_queries=40,
        seed=0,
    )
    assert len(rows) == 16
    for row in rows:
        assert math.isfinite(row["multi_sep_us_per_call"]) and row["multi_sep_us_per_call"] >= 0.0
        assert math.isfinite(row["dsep_us_per_call"]) and row["dsep_us_per_call"] >= 0.0
        # MultiSepIndex union-find admission must remain sub-millisecond even at d=100, |C|=5
        assert row["multi_sep_us_per_call"] < 1000.0
        if row["d"] <= 20:
            assert math.isfinite(row["legacy_path_us_per_call"]) and row["legacy_path_us_per_call"] > 0.0
        else:
            assert math.isnan(row["legacy_path_us_per_call"])


def test_legacy_path_admits_matches_multi_sep_index() -> None:
    """Verify _legacy_path_admits agrees exactly with MultiSepIndex.admits on random scopes."""
    import networkx as nx
    import numpy as np

    attrs = B4Spec_attrs = ("Z", "X", "Y", "W1", "W2", "UX1", "UY1", "N1")
    constraints = build_b5_constraints(attrs, 3)
    rng = np.random.default_rng(77)

    for _ in range(5):
        sep = MultiSepIndex(attrs, constraints)
        g = nx.Graph()
        g.add_nodes_from(attrs)
        for _step in range(15):
            sz = int(rng.choice([2, 3]))
            sc = tuple(attrs[i] for i in rng.choice(len(attrs), size=sz, replace=False))
            expected = sep.admits(sc)
            actual = _legacy_path_admits(g, sc, constraints)
            assert actual == expected
            if expected and rng.random() < 0.6:
                sep.commit(sc)
                for i in range(len(sc)):
                    for j in range(i + 1, len(sc)):
                        g.add_edge(sc[i], sc[j])


def test_b5_synthesizers_multi_ci_bounded_dp_and_determinism() -> None:
    """Structural synthesizers obey Bounded DP, exact_model_cmi <= 1e-8 across |C|=3, and determinism on d=20."""
    spec = B5Spec(d=20, k=2, n=500, n_constraints=3, sweep="constraints")
    b5 = generate_b5_dataset(spec, seed=7)
    rho = 1.0

    factories = [
        lambda: PrivCIMST(md_iters_select=80, md_iters_final=120),
        lambda: PrivCIAIM(degree=2, rounds=24, max_model_size=25.0, max_iters=60, final_iters=60),
        lambda: PrivCIPrivBayes(admission_mode="dsep", degree=1),
    ]

    for factory in factories:
        res1 = factory().fit(b5.train, b5.domain, b5.spec.constraints, rho=rho, seed=3)
        res2 = factory().fit(b5.train, b5.domain, b5.spec.constraints, rho=rho, seed=3)

        res1.ledger.assert_within_budget()
        assert res1.ledger.spent <= rho + 1e-12
        for entry in res1.ledger.entries:
            if entry.mechanism == "gaussian":
                assert math.isclose(
                    entry.params["sensitivity"], math.sqrt(2.0), rel_tol=1e-12
                )

        for c in b5.spec.constraints:
            assert exact_model_cmi(res1.model, c) <= 1e-8

        assert res1.ledger.as_tuples() == res2.ledger.as_tuples()
        pd.testing.assert_frame_equal(res1.sample(80), res2.sample(80))


def test_journal_configs_e5_e9_schema_and_guards() -> None:
    """fast.yaml and base.yaml enforce canonical e5:/e9: grids, track_memory=False in e9, and degree_by_dim."""
    privci_root = resolve_privci_root()
    for fname in ("fast.yaml", "base.yaml"):
        cfg = load_journal_config(privci_root / "config" / "journal" / fname)
        assert "e5" in cfg and "e9" in cfg

        e5_cfg = cfg["e5"]
        assert "mst+repair" in e5_cfg["methods"]
        assert "mst+repair_c3" in e5_cfg["methods"]
        assert "aim+repair" in e5_cfg["methods"]
        assert "aim+repair_c3" in e5_cfg["methods"]
        assert "privbayes+repair" in e5_cfg["methods"]
        assert "privbayes+repair_c3" in e5_cfg["methods"]

        e9_cfg = cfg["e9"]
        assert e9_cfg["track_memory"] is False
        assert e9_cfg["privbayes"]["degree_by_dim"] == {50: 1}
        parsed = [parse_b5_spec(s) for s in e9_cfg["scenarios"]]
        assert len(parsed) >= 8
        assert len({b5_scenario_name(s) for s in parsed}) == len(parsed)


def test_unconstrained_admission_time_exact_zero() -> None:
    """Unconstrained MST, AIM, and PrivBayes report exact 0.0 admission time."""
    spec = B5Spec(d=6, k=2, n=300, n_constraints=1, sweep="dim")
    b5 = generate_b5_dataset(spec, seed=0)
    rho = eps_delta_to_rho(1.0, 1e-9)

    unconstrained = [
        MST(md_iters_select=100, md_iters_final=100),
        AIM(degree=2, rounds=10, max_iters=30, final_iters=30),
        PrivBayes(degree=2),
    ]
    for method in unconstrained:
        res = method.fit(
            b5.train,
            b5.domain,
            b5.spec.constraints,
            rho=rho,
            seed=0,
        )
        assert res.timings["admission"] == 0.0, f"{method.name} leaked admission time"
        res.ledger.assert_within_budget()

    constrained = [
        PrivCIMST(md_iters_select=100, md_iters_final=100),
        PrivCIAIM(degree=2, rounds=10, max_iters=30, final_iters=30),
        PrivCIPrivBayes(degree=2),
    ]
    for method in constrained:
        res = method.fit(
            b5.train,
            b5.domain,
            b5.spec.constraints,
            rho=rho,
            seed=0,
        )
        assert res.timings["admission"] > 0.0, f"{method.name} missing admission time"
        res.ledger.assert_within_budget()


def test_privci_mst_d50_fast_and_exact_zero_cmi() -> None:
    """PrivCI-MST at d=50 fits in < 30s with message_passing_stable and exact 0 CMI."""
    spec = B5Spec(d=50, k=2, n=5000, n_constraints=1, sweep="dim")
    b5 = generate_b5_dataset(spec, seed=0)
    rho = eps_delta_to_rho(1.0, 1e-9)

    t0 = time.perf_counter()
    res = PrivCIMST(md_iters_select=500, md_iters_final=2000).fit(
        b5.train,
        b5.domain,
        b5.spec.constraints,
        rho=rho,
        seed=0,
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 30.0, f"PrivCIMST d=50 too slow: {elapsed:.2f}s"
    assert res.timings["admission"] > 0.0
    res.ledger.assert_within_budget()
    gaussian_entries = [e for e in res.ledger.entries if e.mechanism == "gaussian"]
    assert gaussian_entries
    for entry in gaussian_entries:
        assert entry.params["sensitivity"] == pytest.approx(math.sqrt(2.0))
    for c in b5.spec.constraints:
        assert exact_model_cmi(res.model, c) <= 1e-8
