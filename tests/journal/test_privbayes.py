"""Tests for BNModel, PrivBayes, PrivCI-PrivBayes (d-sep & moral ablation), E0.3/E0.5/E0.6."""

from __future__ import annotations

import math
from pathlib import Path

from mbi import Dataset, Domain
import numpy as np
import pandas as pd
import pytest

from privci_j.admission import DSepIndex, pgmpy_d_separates
from privci_j.constraints import CISpec, load_constraints, load_journal_config
from privci_j.ledger import eps_delta_to_rho
from privci_j.methods.privbayes import (
    PrivBayes,
    PrivCIPrivBayes,
    _MoralAdmission,
    empirical_mi_parent_set,
    mi_sensitivity,
)
from privci_j.models import (
    ArrayModel,
    BNModel,
    empirical_marginal,
    exact_model_cmi,
)


def _make_proxy_correlated_dataset(
    n: int = 1500,
    seed: int = 42,
    *,
    direct_weight: float = 1.4,
) -> tuple[Dataset, Domain]:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = np.where(rng.random(n) < 0.92, s, 1 - s)
    logit = direct_weight * (2 * s - 1) + 1.6 * (2 * w - 1) + 0.5 * (2 * a - 1)
    p_o = 1.0 / (1.0 + np.exp(-logit))
    o = (rng.random(n) < p_o).astype(int)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 2])
    return Dataset(df, dom), dom


def _make_collider_dataset(n: int = 3000, seed: int = 101) -> tuple[Dataset, Domain]:
    """Dataset with independent X, Y given Z and strong collider W = (X ^ Y) noisy copy."""
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, size=n)
    p_x = np.where(z == 0, 0.75, 0.25)
    p_y = np.where(z == 0, 0.30, 0.70)
    x = (rng.random(n) < p_x).astype(int)
    y = (rng.random(n) < p_y).astype(int)
    # Collider W depends jointly on X and Y (XOR + noise) -> I(W; (X, Y)) is very large
    xor_xy = x ^ y
    w = np.where(rng.random(n) < 0.95, xor_xy, 1 - xor_xy)
    df = pd.DataFrame({"X": x, "Y": y, "Z": z, "W": w})
    dom = Domain(["X", "Y", "Z", "W"], [2, 2, 2, 2])
    return Dataset(df, dom), dom


def test_bn_model_exact_marginals_ordering_and_sampling() -> None:
    """BNModel.marginal matches exact joint tensor across permuted attrs and scales with barren pruning."""
    rng = np.random.default_rng(123)
    dom = Domain(["X", "Y", "Z", "W", "U"], [2, 3, 2, 2, 2])
    parents = {
        "Z": (),
        "X": ("Z",),
        "Y": ("Z",),
        "W": ("X", "Y"),
        "U": ("W",),
    }

    cpts: dict[str, np.ndarray] = {}
    for attr in dom.attrs:
        shape = tuple(dom[p] for p in parents[attr]) + (dom[attr],)
        raw = rng.dirichlet(np.ones(dom[attr]), size=int(np.prod(shape[:-1]) if shape[:-1] else 1))
        cpts[attr] = raw.reshape(shape)

    bn = BNModel(dom, parents, cpts)
    assert bn.order == ("Z", "X", "Y", "W", "U")

    # Build exact full joint manually in dom.attrs order to cross-check BNModel.marginal
    joint = np.ones(dom.shape, dtype=np.float64)
    idx_map = {a: i for i, a in enumerate(dom.attrs)}
    for attr in dom.attrs:
        pa = parents[attr]
        scope = pa + (attr,)
        b_shape = [1] * len(dom.attrs)
        for ax_local, var in enumerate(scope):
            b_shape[idx_map[var]] = dom[var]
        perm = [scope.index(a) for a in dom.attrs if a in scope]
        arr_reordered = np.transpose(bn.cpt(attr), perm).reshape(b_shape)
        joint = joint * arr_reordered
    exact = ArrayModel(dom, joint)

    # Empty query
    m_empty = bn.marginal([])
    assert m_empty.shape == ()
    assert math.isclose(float(m_empty), 1.0, rel_tol=1e-12)

    # Permuted subset queries must match exact axis ordering and probabilities
    for query in (["W", "X", "Y"], ["U", "Z", "X"], ["Y", "Z", "X"], ["U", "W", "Z", "Y", "X"]):
        m_bn = bn.marginal(query)
        m_ex = exact.marginal(query)
        assert m_bn.shape == tuple(dom[a] for a in query)
        assert math.isclose(float(m_bn.sum()), 1.0, rel_tol=1e-12)
        assert np.allclose(m_bn, m_ex, atol=1e-12)

    # Collider d-separation holds: X _|_ Y | Z even with X -> W <- Y -> U
    c = CISpec(name="main", X=["X"], Y=["Y"], Z=["Z"])
    assert exact_model_cmi(bn, c) <= 1e-12

    # Barren-node pruning handles d=12 cardinality-10 domain (10^12 full cells) without OOM
    big_attrs = [f"A{i}" for i in range(12)]
    big_dom = Domain(big_attrs, [10] * 12)
    big_pa = {a: (() if i == 0 else (big_attrs[i - 1],)) for i, a in enumerate(big_attrs)}
    big_cpts = {}
    for a in big_attrs:
        sh = tuple(big_dom[p] for p in big_pa[a]) + (big_dom[a],)
        n_rows = int(np.prod(sh[:-1])) if sh[:-1] else 1
        big_cpts[a] = rng.dirichlet(np.ones(10), size=n_rows).reshape(sh)
    big_bn = BNModel(big_dom, big_pa, big_cpts)
    m_small = big_bn.marginal(["A2", "A0"])
    assert m_small.shape == (10, 10)
    assert math.isclose(float(m_small.sum()), 1.0, rel_tol=1e-12)

    # Deterministic ancestral sampling + empirical convergence
    s1 = bn.sample(200, rng=np.random.default_rng(7))
    s2 = bn.sample(200, rng=np.random.default_rng(7))
    pd.testing.assert_frame_equal(s1, s2)
    big_sample = bn.sample(25_000, rng=np.random.default_rng(8))
    emp_xyw = empirical_marginal(big_sample, dom, ["X", "Y", "W"])
    assert np.max(np.abs(emp_xyw - bn.marginal(["X", "Y", "W"]))) < 0.02


def test_mi_sensitivity_and_empirical_mi_in_nats() -> None:
    """mi_sensitivity and empirical_mi_parent_set use nats and match exact CMI(c; pa | empty)."""
    assert mi_sensitivity(1000, 2, 4) < mi_sensitivity(1000, 3, 4)
    assert mi_sensitivity(1000, 2, 4) == mi_sensitivity(1000, 4, 2)
    assert mi_sensitivity(1000, 1, 4) == 0.0

    # Perfect deterministic binary copy => MI = ln(2) nats
    dom = Domain(["X", "Y"], [2, 2])
    codes = {"X": np.array([0, 1] * 100), "Y": np.array([0, 1] * 100)}
    mi = empirical_mi_parent_set(codes, dom, "Y", ("X",))
    assert math.isclose(mi, math.log(2.0), rel_tol=1e-12)


def test_privci_privbayes_exact_model_cmi_and_unconstrained_sensitivity() -> None:
    """E0.3: PrivCIPrivBayes (dsep & moral) guarantee model_cmi <= 1e-8 while unconstrained violates."""
    ds, dom = _make_proxy_correlated_dataset(n=1500, seed=101, direct_weight=1.5)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    unc = PrivBayes(degree=2)
    res_unc = unc.fit(ds, dom, [c], rho=2.0, seed=7)
    assert isinstance(res_unc.model, BNModel)
    assert exact_model_cmi(res_unc.model, c) > 0.01

    for mode in ("dsep", "moral"):
        priv = PrivCIPrivBayes(admission_mode=mode, degree=2)
        res = priv.fit(ds, dom, [c], rho=2.0, seed=7)
        assert isinstance(res.model, BNModel)
        assert exact_model_cmi(res.model, c) <= 1e-8
        assert res.structure["admission_mode"] == mode
        assert isinstance(res.structure["cpt_uniform_fallback_count"], int)
        assert res.structure["cpt_uniform_fallback_count"] >= 0
        assert 0.0 <= res.structure["cpt_uniform_fallback_rate"] <= 1.0

        edges = [(p, v) for p, v in res.structure["directed_edges"]]
        assert pgmpy_d_separates(edges, dom.attrs, c)


def test_privbayes_cpt_uniform_fallback_telemetry_and_moral_parent_marriage() -> None:
    """Log nonzero CPT uniform fallbacks on sparse/low-rho tables and verify _MoralAdmission parent union."""
    # Sparse/low-rho binary dataset triggers CPT uniform fallbacks (6 of 15 parent rows)
    rng = np.random.default_rng(7)
    n = 4
    df = pd.DataFrame({f"A{i}": rng.integers(0, 2, size=n) for i in range(5)})
    dom = Domain([f"A{i}" for i in range(5)], [2] * 5)
    res_low = PrivBayes(degree=2, noise_mechanism="gaussian").fit(
        Dataset(df, dom), dom, [], rho=1e-6, seed=0
    )
    assert res_low.structure["cpt_uniform_fallback_count"] > 0
    assert 0.0 < res_low.structure["cpt_uniform_fallback_rate"] <= 1.0

    # _MoralAdmission must union existing and new parents of child before committing
    dom_m = Domain(["X", "Y", "Z"], [2, 2, 2])
    c_m = CISpec(name="main", X=["X"], Y=["Y"], Z=["Z"])
    moral = _MoralAdmission(dom_m, [c_m])
    moral.commit(("Z", ("X",)))
    # Adding Y -> Z creates collider X -> Z <- Y whose moral graph marries X and Y, connecting X and Y outside Z.
    assert moral.admits(("Z", ("Y",))) is False
    with pytest.raises(ValueError, match="moral-graph"):
        moral.commit(("Z", ("Y",)))


def test_privci_privbayes_collider_retention_vs_moral_rejection() -> None:
    """DSepIndex legally retains proxy collider X -> W <- Y while moral ablation rejects it."""
    attrs = ["X", "Y", "Z", "W"]
    dom = Domain(attrs, [2, 2, 2, 2])
    c = CISpec(name="main", X=["X"], Y=["Y"], Z=["Z"])

    # Direct gate check: X -> W <- Y is admitted by DSepIndex and rejected by _MoralAdmission
    dsep_gate = DSepIndex(attrs, [c])
    moral_gate = _MoralAdmission(dom, [c])
    for gate in (dsep_gate, moral_gate):
        gate.commit(("Z", ()))
        gate.commit(("X", ("Z",)))
        gate.commit(("Y", ("Z",)))
    assert dsep_gate.admits(("W", ("X", "Y"))) is True
    assert moral_gate.admits(("W", ("X", "Y"))) is False

    # End-to-end synthesizer check on collider dataset
    ds, dom = _make_collider_dataset(n=3000, seed=101)
    retained_seed = None
    for seed in range(25):
        res_dsep = PrivCIPrivBayes(admission_mode="dsep", degree=2).fit(
            ds, dom, [c], rho=3.0, seed=seed
        )
        assert exact_model_cmi(res_dsep.model, c) <= 1e-8
        pa_w = set(res_dsep.structure["dag_parents"]["W"])
        if {"X", "Y"}.issubset(pa_w):
            retained_seed = seed
            assert "W" in res_dsep.structure["proxy_colliders"]

            res_moral = PrivCIPrivBayes(admission_mode="moral", degree=2).fit(
                ds, dom, [c], rho=3.0, seed=seed
            )
            assert exact_model_cmi(res_moral.model, c) <= 1e-8
            pa_w_moral = set(res_moral.structure["dag_parents"]["W"])
            assert not {"X", "Y"}.issubset(pa_w_moral)
            assert res_moral.structure["n_rejected_total"] > 0
            assert set(res_moral.structure["side"].keys()) == {"W"}
            break

    assert retained_seed is not None, "Expected dsep PrivCI-PrivBayes to retain collider X->W<-Y."


def test_privci_privbayes_ci_endpoints_ordering_discovers_b4_proxy_collider() -> None:
    """Default ci_endpoints ordering lets d-sep discover W1 collider on B4 while moral blocks it."""
    from privci_j.benchmarks.synthetic import B4Spec, generate_b4_dataset

    b4 = generate_b4_dataset(B4Spec(a=0.8, b=0.8, c=0.0, m=1, k=2, d=6), n=2000, seed=0)
    c = b4.spec.constraints[0]
    rho = eps_delta_to_rho(5.0, 1e-9)

    res_dsep = PrivCIPrivBayes(admission_mode="dsep", degree=2).fit(
        b4.train, b4.domain, [c], rho=rho, seed=0
    )
    res_moral = PrivCIPrivBayes(admission_mode="moral", degree=2).fit(
        b4.train, b4.domain, [c], rho=rho, seed=0
    )

    assert res_dsep.structure["ordering_mode"] == "ci_endpoints"
    assert res_moral.structure["ordering_mode"] == "ci_endpoints"
    assert res_dsep.ledger.spent <= rho + 1e-12
    assert res_moral.ledger.spent <= rho + 1e-12
    assert exact_model_cmi(res_dsep.model, c) <= 1e-8
    assert exact_model_cmi(res_moral.model, c) <= 1e-8
    assert "W1" in res_dsep.structure["proxy_colliders"]
    assert res_moral.structure["proxy_colliders"] == []
    assert res_moral.structure["n_rejected_total"] > res_dsep.structure["n_rejected_total"]


def test_privci_privbayes_empty_z_and_multiple_constraints() -> None:
    """Supports empty Z=[], zero-sensitivity fallback, multiple constraints, and zero constraints."""
    rng = np.random.default_rng(88)
    n = 1200
    s = rng.integers(0, 2, size=n)
    r = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = ((s + r + rng.integers(0, 2, size=n)) % 2).astype(int)
    y = ((s | r | w | a) & rng.integers(0, 2, size=n)).astype(int)
    df = pd.DataFrame({"S": s, "R": r, "A": a, "W": w, "Y": y})
    dom = Domain(["S", "R", "A", "W", "Y"], [2, 2, 2, 2, 2])
    ds = Dataset(df, dom)

    # Empty Z (COMPAS-style)
    c_no_z = CISpec(name="no_z", X=["S"], Y=["Y"], Z=[])
    for mode in ("dsep", "moral"):
        res_nz = PrivCIPrivBayes(admission_mode=mode, degree=2).fit(
            ds, dom, [c_no_z], rho=1.5, seed=11
        )
        assert exact_model_cmi(res_nz.model, c_no_z) <= 1e-8

    # 2-attribute empty-Z domain exercises singleton / zero-sensitivity fallback cleanly
    dom2 = Domain(["X", "Y"], [2, 2])
    df2 = pd.DataFrame({"X": s[:300], "Y": y[:300]})
    res2 = PrivCIPrivBayes(admission_mode="dsep", degree=2).fit(
        Dataset(df2, dom2), dom2, [CISpec(name="xy", X=["X"], Y=["Y"], Z=[])], rho=1.0, seed=0
    )
    assert exact_model_cmi(res2.model, CISpec(name="xy", X=["X"], Y=["Y"], Z=[])) <= 1e-8
    assert res2.ledger.spent <= 1.0 + 1e-12

    # Multiple constraints simultaneously
    c1 = CISpec(name="gender_ci", X=["S"], Y=["Y"], Z=["A"])
    c2 = CISpec(name="race_ci", X=["R"], Y=["Y"], Z=["A"])
    res_multi = PrivCIPrivBayes(admission_mode="dsep", degree=2).fit(
        ds, dom, [c1, c2], rho=2.0, seed=19
    )
    assert exact_model_cmi(res_multi.model, c1) <= 1e-8
    assert exact_model_cmi(res_multi.model, c2) <= 1e-8

    # Zero constraints degrades cleanly
    res_empty = PrivCIPrivBayes(admission_mode="dsep", degree=2).fit(
        ds, dom, [], rho=1.0, seed=19
    )
    assert res_empty.structure["n_rejected_total"] == 0


@pytest.mark.parametrize("noise_mech", ["gaussian", "laplace"])
@pytest.mark.parametrize("rho", [0.02, 0.25, 2.0])
def test_privbayes_ledger_budget_compliance(
    rho: float,
    noise_mech: str,
) -> None:
    """E0.5: Every EM & CPT charge matches exact zCDP formulas and total spend <= rho."""
    ds, dom = _make_proxy_correlated_dataset(n=400, seed=9)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    for factory in (
        lambda: PrivBayes(degree=2, noise_mechanism=noise_mech),
        lambda: PrivCIPrivBayes(admission_mode="dsep", degree=2, noise_mechanism=noise_mech),
        lambda: PrivCIPrivBayes(admission_mode="moral", degree=2, noise_mechanism=noise_mech),
    ):
        res = factory().fit(ds, dom, [c], rho=rho, seed=31)
        res.ledger.assert_within_budget()
        assert res.ledger.spent <= rho + 1e-12

        for entry in res.ledger.entries:
            if entry.mechanism == "gaussian":
                sigma = entry.params["sigma"]
                sens = entry.params["sensitivity"]
                assert math.isclose(sens, math.sqrt(2.0), rel_tol=1e-12)
                assert math.isclose(
                    entry.rho_cost, (sens ** 2) / (2.0 * sigma * sigma), rel_tol=1e-12
                )
            elif entry.mechanism == "pure_dp":
                eps = entry.params["eps"]
                assert math.isclose(entry.rho_cost, (eps * eps) / 2.0, rel_tol=1e-12)
            elif entry.mechanism == "exponential":
                eps = entry.params["eps"]
                assert math.isclose(entry.rho_cost, (eps * eps) / 8.0, rel_tol=1e-12)
            elif entry.mechanism == "post_processing":
                assert entry.rho_cost == 0.0
            else:
                pytest.fail(f"Unexpected mechanism {entry.mechanism!r}.")


def test_privbayes_determinism_fixed_seed() -> None:
    """E0.6: Same seed yields identical DAG, scopes, ledger, marginals, and sampled DataFrames."""
    ds, dom = _make_proxy_correlated_dataset(n=500, seed=21)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    for factory in (
        lambda: PrivBayes(degree=2),
        lambda: PrivCIPrivBayes(admission_mode="dsep", degree=2),
        lambda: PrivCIPrivBayes(admission_mode="moral", degree=2),
    ):
        res1 = factory().fit(ds, dom, [c], rho=1.0, seed=1234)
        res2 = factory().fit(ds, dom, [c], rho=1.0, seed=1234)
        res_diff = factory().fit(ds, dom, [c], rho=1.0, seed=1235)

        assert res1.structure["dag_parents"] == res2.structure["dag_parents"]
        assert res1.structure["dag_order"] == res2.structure["dag_order"]
        assert res1.structure["scopes"] == res2.structure["scopes"]
        assert res1.ledger.as_tuples() == res2.ledger.as_tuples()
        assert np.array_equal(
            res1.model.marginal(dom.attrs),
            res2.model.marginal(dom.attrs),
        )

        df1 = res1.sample(150)
        df2 = res2.sample(150)
        pd.testing.assert_frame_equal(df1, df2)
        assert not df1.equals(res_diff.sample(150))


def test_privbayes_fast_yaml_smoke() -> None:
    """Smoke check on config/journal/fast.yaml Adult and COMPAS fold 1."""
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

        res_unc = PrivBayes(degree=2).fit(ds, ds.domain, constraints, rho=rho, seed=seed)
        res_unc.ledger.assert_within_budget()

        for mode in ("dsep", "moral"):
            res_priv = PrivCIPrivBayes(admission_mode=mode, degree=2).fit(
                ds, ds.domain, constraints, rho=rho, seed=seed
            )
            res_priv.ledger.assert_within_budget()
            assert res_priv.ledger.spent <= rho + 1e-12
            for c in constraints:
                assert exact_model_cmi(res_priv.model, c) <= 1e-8

            synth = res_priv.sample(200)
            assert list(synth.columns) == list(ds.domain.attrs)
            assert len(synth) == 200
            for col in ds.domain.attrs:
                assert synth[col].min() >= 0 and synth[col].max() < ds.domain[col]
