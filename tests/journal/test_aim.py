"""Tests for AIM, PrivCIAIM, wrong-graph ablations, ledger accounting, and determinism."""

from __future__ import annotations

import math
from pathlib import Path

from mbi import Dataset, Domain, LinearMeasurement, estimation
from mbi.clique_utils import maximal_subset
import numpy as np
import pandas as pd
import pytest

from privci_j.admission import MultiSepIndex, brute_force_separates
from privci_j.constraints import CISpec, load_constraints, load_journal_config
from privci_j.ledger import eps_delta_to_rho
from privci_j.methods import AIM, PrivCIAIM, aim as aim_module
from privci_j.models import PGMModel, exact_model_cmi


def _make_proxy_correlated_dataset(
    n: int = 1200,
    seed: int = 42,
    *,
    direct_weight: float = 0.7,
) -> tuple[Dataset, Domain]:
    """Synthetic (S, O, A, W) dataset with both direct S->O and proxy S->W->O dependence."""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    # Strong proxy W ~= S
    w = np.where(rng.random(n) < 0.92, s, 1 - s)
    # O depends on both S (direct) and W (proxy) plus A
    logit = direct_weight * (2 * s - 1) + 1.8 * (2 * w - 1) + 0.5 * (2 * a - 1)
    p_o = 1.0 / (1.0 + np.exp(-logit))
    o = (rng.random(n) < p_o).astype(int)

    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 2])
    return Dataset(df, dom), dom


def _make_proxy_only_dataset(n: int = 2000, seed: int = 17) -> tuple[Dataset, Domain]:
    """Synthetic (S, W, O, A) dataset where dependence flows strongly via proxy S->W->O."""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = np.where(rng.random(n) < 0.95, s, 1 - s)
    o = np.where(rng.random(n) < 0.95, w, 1 - w)
    df = pd.DataFrame({"S": s, "W": w, "O": o, "A": a})
    dom = Domain(["S", "W", "O", "A"], [2, 2, 2, 2])
    return Dataset(df, dom), dom


def test_privci_aim_exact_model_cmi_zero_and_unconstrained_sensitivity() -> None:
    """E0.3: PrivCIAIM guarantees model_cmi <= 1e-8 while unconstrained AIM violates CI."""
    ds, dom = _make_proxy_correlated_dataset(n=1200, seed=101, direct_weight=1.5)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    unc = AIM(degree=2, rounds=12, max_iters=250, final_iters=250, max_model_size=5.0)
    res_unc = unc.fit(ds, dom, [c], rho=2.0, seed=7)
    assert isinstance(res_unc.model, PGMModel)
    assert exact_model_cmi(res_unc.model, c) > 0.01

    priv = PrivCIAIM(degree=3, rounds=12, max_iters=250, final_iters=250, max_model_size=5.0)
    res_priv = priv.fit(ds, dom, [c], rho=2.0, seed=7)
    assert isinstance(res_priv.model, PGMModel)
    assert exact_model_cmi(res_priv.model, c) <= 1e-8
    assert res_priv.structure["n_rejected_total"] > 0
    assert res_priv.structure["admission_mode"] == "sep"
    assert res_priv.structure["side"]["W"] in {"L", "R", "isolated"}

    # No forbidden clique or unseparated scope graph in fitted MRF
    fitted_cliques = [tuple(cl) for cl in res_priv.model.est.cliques]
    assert brute_force_separates(dom.attrs, fitted_cliques, c)


def test_privci_aim_wrong_graph_ablations_direct_only_and_triangulated() -> None:
    """Wrong-graph ablations: direct_only leaks via proxy W; triangulated rejects >= sep."""
    ds, dom = _make_proxy_only_dataset(n=2000, seed=17)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    #direct_only blocks (S, O) but allows (S, W) and (W, O), creating a proxy bridge.
    direct = PrivCIAIM(
        admission_mode="direct_only",
        degree=2,
        rounds=10,
        max_iters=250,
        final_iters=250,
        max_model_size=5.0,
    )
    res_direct = direct.fit(ds, dom, [c], rho=5.0, seed=3)
    assert direct.name == "privci_aim_direct_only"
    assert res_direct.structure["admission_mode"] == "direct_only"
    assert exact_model_cmi(res_direct.model, c) > 0.01

    sep = PrivCIAIM(
        admission_mode="sep",
        degree=2,
        rounds=10,
        max_iters=250,
        final_iters=250,
        max_model_size=5.0,
    )
    res_sep = sep.fit(ds, dom, [c], rho=5.0, seed=3)
    assert exact_model_cmi(res_sep.model, c) <= 1e-8

    tri = PrivCIAIM(
        admission_mode="triangulated",
        degree=2,
        rounds=10,
        max_iters=250,
        final_iters=250,
        max_model_size=5.0,
    )
    res_tri = tri.fit(ds, dom, [c], rho=5.0, seed=3)
    assert tri.name == "privci_aim_triangulated"
    assert res_tri.structure["admission_mode"] == "triangulated"
    assert exact_model_cmi(res_tri.model, c) <= 1e-8

    # Direct check that triangulated is strictly more restrictive on a 4-cycle fill-in:
    # X - Z1 - Y - Z2 - X has no X-Y path in scope_graph \ Z, yet triangulation of the
    # 4-cycle with high-cardinality Z1, Z2 forces fill-in edge (X, Y) in a maximal clique.
    cycle_dom = Domain(["X", "Y", "Z1", "Z2"], [2, 2, 6, 6])
    cycle_c = CISpec(name="cycle", X=["X"], Y=["Y"], Z=["Z1", "Z2"])
    existing = [("X", "Z1"), ("Z1", "Y"), ("Y", "Z2")]
    sep_gate = aim_module._CIAdmission(cycle_dom, [cycle_c], mode="sep")
    tri_gate = aim_module._CIAdmission(cycle_dom, [cycle_c], mode="triangulated")
    committed: list[tuple[str, ...]] = []
    for cl in existing:
        sep_gate.commit(cl, committed)
        tri_gate.commit(cl, committed)
        committed.append(cl)
    assert sep_gate.admits(("X", "Z2"), committed) is True
    assert tri_gate.admits(("X", "Z2"), committed) is False


def test_privci_aim_empty_z_compas_style() -> None:
    """Empty conditioning set Z=[] (COMPAS-style) enforces marginal independence X _|_ Y."""
    rng = np.random.default_rng(55)
    n = 1000
    race = rng.integers(0, 3, size=n)
    age = rng.integers(0, 3, size=n)
    priors = np.where(race == 2, rng.integers(1, 3, size=n), rng.integers(0, 2, size=n))
    recid = ((priors >= 1) | ((race == 2) & (rng.random(n) < 0.7))).astype(int)
    df = pd.DataFrame({"race": race, "age": age, "priors": priors, "is_recid": recid})
    dom = Domain(["race", "age", "priors", "is_recid"], [3, 3, 3, 2])
    c = CISpec(name="main", X=["race"], Y=["is_recid"], Z=[])

    res = PrivCIAIM(degree=3, rounds=10, max_iters=200, final_iters=200).fit(
        Dataset(df, dom), dom, [c], rho=1.5, seed=11
    )
    assert exact_model_cmi(res.model, c) <= 1e-8
    assert res.structure["side"]["age"] in {"L", "R", "isolated"}
    assert res.structure["side"]["priors"] in {"L", "R", "isolated"}
    fitted_cliques = [tuple(cl) for cl in res.model.est.cliques]
    assert brute_force_separates(dom.attrs, fitted_cliques, c)


def test_privci_aim_multiple_constraints() -> None:
    """Multiple CI constraints are enforced simultaneously via MultiSepIndex."""
    rng = np.random.default_rng(88)
    n = 1200
    s = rng.integers(0, 2, size=n)
    r = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = ((s + r + rng.integers(0, 2, size=n)) % 2).astype(int)
    y = ((s | r | w | a) & rng.integers(0, 2, size=n)).astype(int)
    df = pd.DataFrame({"S": s, "R": r, "A": a, "W": w, "Y": y})
    dom = Domain(["S", "R", "A", "W", "Y"], [2, 2, 2, 2, 2])

    c1 = CISpec(name="gender_ci", X=["S"], Y=["Y"], Z=["A"])
    c2 = CISpec(name="race_ci", X=["R"], Y=["Y"], Z=["A"])

    res = PrivCIAIM(degree=3, rounds=12, max_iters=200, final_iters=200).fit(
        Dataset(df, dom), dom, [c1, c2], rho=2.0, seed=19
    )
    assert exact_model_cmi(res.model, c1) <= 1e-8
    assert exact_model_cmi(res.model, c2) <= 1e-8
    assert set(res.structure["side_assignments"].keys()) == {"gender_ci", "race_ci"}

    # Zero constraints degrades cleanly to full admissibility
    res_empty = PrivCIAIM(degree=2, rounds=6, max_iters=100, final_iters=100).fit(
        Dataset(df, dom), dom, [], rho=1.0, seed=19
    )
    assert res_empty.structure["n_rejected_total"] == 0
    assert res_empty.structure["side_assignments"] == {}


def test_privci_aim_empty_admissible_candidates_graceful_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty candidate pool stops cleanly before charging the skipped round."""
    # (1) Real 2-attribute domain with Z=[] where the only 2-way clique is forbidden
    rng = np.random.default_rng(5)
    df2 = pd.DataFrame(
        {"X": rng.integers(0, 2, size=200), "Y": rng.integers(0, 2, size=200)}
    )
    dom2 = Domain(["X", "Y"], [2, 2])
    c2 = CISpec(name="xy", X=["X"], Y=["Y"], Z=[])
    res2 = PrivCIAIM(degree=2, rounds=4, max_iters=100, final_iters=100).fit(
        Dataset(df2, dom2), dom2, [c2], rho=0.5, seed=1
    )
    assert exact_model_cmi(res2.model, c2) <= 1e-8
    assert res2.ledger.spent <= 0.5 + 1e-12

    # (2) Force filter_candidates to return an empty pool on round 1
    ds, dom = _make_proxy_correlated_dataset(n=300, seed=12)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    def _empty_filter(*args, **kwargs):
        return {}, 4

    monkeypatch.setattr(aim_module, "filter_candidates", _empty_filter)
    res = PrivCIAIM(degree=2, rounds=8, max_iters=50, final_iters=50).fit(
        ds, dom, [c], rho=1.0, seed=4
    )
    assert res.structure["stopped_early_reason"] == "no_admissible_candidates"
    assert res.structure["rounds_completed"] == 0
    assert res.structure["n_rejected_per_round"] == [4]
    assert exact_model_cmi(res.model, c) <= 1e-8
    # Only the 4 initial 1-way measurements should appear in the ledger
    assert len(res.ledger) == len(dom.attrs)
    res.ledger.assert_within_budget()


@pytest.mark.parametrize("anneal_factor", [4.0, 2.0])
@pytest.mark.parametrize("rho", [0.02, 0.25, 2.0])
def test_aim_and_privci_aim_ledger_budget_compliance(
    rho: float,
    anneal_factor: float,
) -> None:
    """E0.5: Every step matches zCDP formulas and total spend <= rho + tol."""
    ds, dom = _make_proxy_correlated_dataset(n=400, seed=9)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    for cls in (AIM, PrivCIAIM):
        synth = cls(
            degree=2,
            rounds=10,
            max_iters=80,
            final_iters=80,
            anneal_rho_factor=anneal_factor,
        )
        res = synth.fit(ds, dom, [c], rho=rho, seed=31)
        res.ledger.assert_within_budget()
        assert res.ledger.spent <= rho + 1e-12

        # Verify every ledger entry cost matches exact Bounded-DP zCDP formula
        for entry in res.ledger.entries:
            if entry.mechanism == "gaussian":
                sigma = entry.params["sigma"]
                sens = entry.params["sensitivity"]
                assert math.isclose(sens, math.sqrt(2.0), rel_tol=1e-12)
                assert math.isclose(entry.rho_cost, 1.0 / (sigma * sigma), rel_tol=1e-12)
            elif entry.mechanism == "exponential":
                eps = entry.params["eps"]
                assert math.isclose(entry.rho_cost, (eps * eps) / 8.0, rel_tol=1e-12)
            else:
                pytest.fail(f"Unexpected mechanism {entry.mechanism!r} in AIM ledger.")

    # Custom rounds too small for initial 1-way measurements must fail loudly
    with pytest.raises(ValueError, match="Initial"):
        PrivCIAIM(rounds=2).fit(ds, dom, [c], rho=0.5, seed=0)


def test_aim_and_privci_aim_bounded_dp_em_sensitivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AIM and PrivCIAIM pass bounded-DP EM sensitivity 2.0 * max_weight."""
    ds, dom = _make_proxy_correlated_dataset(n=300, seed=15)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    orig_em = aim_module.exponential_mechanism
    seen: list[tuple[float, float]] = []

    def _spy_em(qualities, eps, sensitivity, rng):
        seen.append((float(eps), float(sensitivity)))
        return orig_em(qualities, eps, sensitivity, rng)

    monkeypatch.setattr(aim_module, "exponential_mechanism", _spy_em)

    # Custom weighted workload: compiled downward-closure max weight is 2.5 * 2 = 5.0 on ("S", "A").
    custom_wl = [(("S", "A"), 2.5), (("O", "W"), 1.5)]
    expected_max_w = max(aim_module.compile_workload(custom_wl, domain=dom).values())
    assert math.isclose(expected_max_w, 2.5 * 2.0, rel_tol=1e-12)

    for cls in (AIM, PrivCIAIM):
        seen.clear()
        cls(
            workload=custom_wl,
            rounds=8,
            max_iters=60,
            final_iters=60,
        ).fit(ds, dom, [c], rho=1.0, seed=5)
        assert len(seen) >= 1
        assert all(
            math.isclose(sens, 2.0 * expected_max_w, rel_tol=1e-12)
            for _, sens in seen
        )


def test_aim_and_privci_aim_determinism_fixed_seed() -> None:
    """E0.6: Identical seed gives bit-for-bit identical scopes, ledger, marginals, and samples."""
    ds, dom = _make_proxy_correlated_dataset(n=500, seed=21)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    for synth_factory in (
        lambda: AIM(degree=3, rounds=8, max_iters=100, final_iters=100),
        lambda: PrivCIAIM(degree=3, rounds=8, max_iters=100, final_iters=100),
    ):
        res1 = synth_factory().fit(ds, dom, [c], rho=1.0, seed=1234)
        res2 = synth_factory().fit(ds, dom, [c], rho=1.0, seed=1234)
        res_diff = synth_factory().fit(ds, dom, [c], rho=1.0, seed=1235)

        assert res1.structure["round_scopes"] == res2.structure["round_scopes"]
        assert res1.structure["scopes"] == res2.structure["scopes"]
        assert res1.ledger.as_tuples() == res2.ledger.as_tuples()
        assert np.array_equal(
            res1.model.marginal(dom.attrs),
            res2.model.marginal(dom.attrs),
        )

        # Interleaved sampling still produces identical DataFrames
        df1 = res1.sample(150)
        df2 = res2.sample(150)
        pd.testing.assert_frame_equal(df1, df2)

        df_diff = res_diff.sample(150)
        assert not df1.equals(df_diff)


def test_aim_privci_aim_fast_yaml_smoke() -> None:
    """Smoke check on config/journal/fast.yaml datasets (Adult and COMPAS fold 1)."""
    privci_root = Path(__file__).resolve().parents[2]
    cfg = load_journal_config(privci_root / "config" / "journal" / "fast.yaml")

    eps = float(cfg["experiment"]["eps"][0])
    delta = float(cfg["experiment"]["delta"])
    seed = int(cfg["experiment"]["seeds"][0])
    rho = eps_delta_to_rho(eps, delta)

    for ds_name in cfg["experiment"]["datasets"]:
        ds_dir = privci_root / cfg["datasets"][ds_name]["data_dir"]
        train_path = ds_dir / f"{ds_name}-1-train.csv"
        domain_path = ds_dir / "domain.json"
        if not train_path.exists() or not domain_path.exists():
            pytest.skip(f"Missing preprocessed data at {train_path}")

        ds = Dataset.load(str(train_path), str(domain_path))
        constraints = load_constraints(cfg, ds_name, ds.domain.attrs)

        res_unc = AIM(
            degree=2,
            rounds=8,
            max_iters=120,
            final_iters=120,
            max_model_size=5.0,
        ).fit(ds, ds.domain, constraints, rho=rho, seed=seed)
        res_unc.ledger.assert_within_budget()

        res_priv = PrivCIAIM(
            degree=2,
            rounds=8,
            max_iters=120,
            final_iters=120,
            max_model_size=5.0,
        ).fit(ds, ds.domain, constraints, rho=rho, seed=seed)

        assert isinstance(res_priv.model, PGMModel)
        res_priv.ledger.assert_within_budget()
        assert res_priv.ledger.spent <= rho + 1e-12

        for c in constraints:
            assert exact_model_cmi(res_priv.model, c) <= 1e-8

        synth_df = res_priv.sample(200)
        assert list(synth_df.columns) == list(ds.domain.attrs)
        assert len(synth_df) == 200
        for col in ds.domain.attrs:
            assert synth_df[col].min() >= 0
            assert synth_df[col].max() < ds.domain[col]


def test_merge_duplicate_measurements_equivalence_and_guards() -> None:
    """_merge_duplicate_measurements preserves order, skips custom queries, and matches mbi L2 MLE."""
    dom = Domain(["A", "B", "C"], [2, 2, 2])
    y_a1 = np.array([60.0, 40.0])
    y_a2 = np.array([50.0, 50.0])
    y_ab = np.array([30.0, 25.0, 20.0, 25.0])
    custom_q = lambda f: f.datavector() * 1.0
    m_custom = LinearMeasurement(np.array([10.0, 90.0]), ("A",), stddev=2.0, query=custom_q)
    m_b = LinearMeasurement(np.array([55.0, 45.0]), ("B",), stddev=4.0)
    m_c = LinearMeasurement(np.array([48.0, 52.0]), ("C",), stddev=4.0)

    raw = [
        LinearMeasurement(y_a1, ("A",), stddev=4.0),
        m_custom,
        m_b,
        LinearMeasurement(y_a2, ("A",), stddev=2.0),
        LinearMeasurement(y_ab, ("A", "B"), stddev=3.0),
        m_c,
    ]
    merged = aim_module._merge_duplicate_measurements(raw)

    # First-seen order preserved; custom query untouched; identical identity cliques merged
    assert len(merged) == 5
    assert [m.clique for m in merged] == [("A",), ("A",), ("B",), ("A", "B"), ("C",)]
    assert merged[0].query == aim_module.Factor.datavector
    assert merged[1] is m_custom

    # Algebraically identical mbi solution vs unmerged mirror_descent
    m_unmerged = estimation.mirror_descent(dom, raw, iters=500, callback_fn=lambda *_: None)
    m_merged = aim_module._fit_mrf(dom, raw, iters=500)
    p_unmerged = PGMModel(m_unmerged).marginal(dom.attrs)
    p_merged = PGMModel(m_merged).marginal(dom.attrs)
    assert np.allclose(p_unmerged, p_merged, atol=1e-6)

    # Known-total clamp guard for extreme low-eps negative noisy sums
    neg_raw = [
        LinearMeasurement(np.array([-50.0, -40.0]), ("A",), stddev=10.0),
        LinearMeasurement(np.array([-30.0, -20.0]), ("A",), stddev=10.0),
    ]
    m_neg = aim_module._fit_mrf(dom, neg_raw, iters=50)
    assert float(m_neg.total) >= 1.0


def test_aim_warm_start_clique_pruning_and_dense_d6_no_stall() -> None:
    """Warm-start retains maximal_subset clique pruning and dense B4 d=6 completes quickly."""
    from privci_j.benchmarks.synthetic import B4Spec, generate_b4_dataset

    spec = B4Spec(a=0.0, b=0.0, c=0.0, m=1, k=2, d=6)
    b4 = generate_b4_dataset(spec, n=10000, seed=0)
    rho = eps_delta_to_rho(5.0, 1e-9)

    res = AIM(degree=3, max_cells=10000, max_iters=500).fit(b4.train, b4.domain, [], rho, seed=0)
    res.ledger.assert_within_budget()

    raw_scopes = [tuple(s) for s in res.structure["scopes"]]
    expected_maximal = set(maximal_subset(raw_scopes))
    fitted_cliques = set(tuple(cl) for cl in res.model.est.cliques)
    assert fitted_cliques == expected_maximal
    assert len(fitted_cliques) < len(raw_scopes)
    assert res.timings["fit"] < 30.0


def test_aim_lazy_answers_skips_ci_rejected_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    """AIM.fit projects candidate answers lazily so CI-rejected scopes are never projected."""
    ds, dom = _make_proxy_correlated_dataset(n=300, seed=19)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    projected_cliques: list[tuple[str, ...]] = []
    orig_project = Dataset.project

    def _spy_project(self_ds, attrs):
        if isinstance(attrs, str):
            projected_cliques.append((attrs,))
        else:
            projected_cliques.append(tuple(attrs))
        return orig_project(self_ds, attrs)

    monkeypatch.setattr(Dataset, "project", _spy_project)
    res = PrivCIAIM(degree=2, rounds=6, max_iters=50, final_iters=50).fit(
        ds, dom, [c], rho=1.0, seed=0
    )
    assert res.structure["n_rejected_total"] > 0
    assert ("S", "O") not in projected_cliques
    assert ("O", "S") not in projected_cliques
