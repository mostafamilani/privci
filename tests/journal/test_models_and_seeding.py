"""E0.3, E0.4 (exact identity), E0.6 (seeding), and dual-MBI duck-typing unit tests."""

from __future__ import annotations

import math
import random
import warnings

import jax
import mbi
from mbi import estimation as mbi_est
import numpy as np
import pandas as pd
import pytest

from privci.ppgm.src import mbi as vendored_mbi
from privci_j.constraints import CISpec
from privci_j.ledger import PrivacyLedger
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.models import (
    ArrayModel,
    PGMModel,
    ProbModel,
    cmi_sampling_floor,
    empirical_cmi,
    empirical_marginal,
    exact_model_cmi,
    kl_divergence,
)
from privci_j.seeding import set_global_seed


def _make_correlated_dataset(n: int = 800, seed: int = 123) -> tuple[pd.DataFrame, dict[str, int]]:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    # O strongly depends on both S and A
    p_o = np.where((s == 1) & (a == 1), 0.9, np.where(s == 1, 0.75, 0.15))
    o = (rng.random(n) < p_o).astype(int)
    w = ((s + rng.integers(0, 2, size=n)) % 3).astype(int)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom_dict = {"S": 2, "O": 2, "A": 2, "W": 3}
    return df, dom_dict


def _fit_installed_mbi(df: pd.DataFrame, dom_dict: dict[str, int], cliques: list[tuple[str, ...]]):
    dom = mbi.Domain(list(dom_dict.keys()), list(dom_dict.values()))
    ds = mbi.Dataset(df, dom)
    measurements = [
        mbi.LinearMeasurement(ds.project(cl).datavector(), cl, 1.0)
        for cl in cliques
    ]
    return mbi_est.mirror_descent(dom, measurements, iters=500)


def _fit_vendored_mbi(df: pd.DataFrame, dom_dict: dict[str, int], cliques: list[tuple[str, ...]]):
    dom = vendored_mbi.Domain(list(dom_dict.keys()), list(dom_dict.values()))
    ds = vendored_mbi.Dataset(df, dom)
    measurements = [
        vendored_mbi.LinearMeasurement(ds.project(cl).datavector(), cl, 1.0)
        for cl in cliques
    ]
    return vendored_mbi.estimation.mirror_descent(dom, measurements, iters=500)


@pytest.mark.parametrize("backend", ["installed_mbi_1_0", "vendored_graphical_model"])
def test_pgm_model_duck_typing_both_mbi_backends(backend: str) -> None:
    """Verify PGMModel works identically with mbi 1.0.0 MarkovRandomField and vendored GraphicalModel."""
    df, dom_dict = _make_correlated_dataset(n=800, seed=42)
    constraint = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    separated_cliques = [("S", "A"), ("A", "O"), ("S", "W")]
    unseparated_cliques = [("S", "O"), ("S", "A"), ("A", "O"), ("S", "W")]

    if backend == "installed_mbi_1_0":
        est_sep = _fit_installed_mbi(df, dom_dict, separated_cliques)
        est_unsep = _fit_installed_mbi(df, dom_dict, unseparated_cliques)
        assert isinstance(est_sep, mbi.MarkovRandomField)
    else:
        est_sep = _fit_vendored_mbi(df, dom_dict, separated_cliques)
        est_unsep = _fit_vendored_mbi(df, dom_dict, unseparated_cliques)
        assert isinstance(est_sep, vendored_mbi.estimation.GraphicalModel)

    model_sep = PGMModel(est_sep)
    model_unsep = PGMModel(est_unsep)
    assert isinstance(model_sep, ProbModel)

    # Check normalized marginal shapes
    marg_sa = model_sep.marginal(["S", "A"])
    assert marg_sa.dtype == np.float64
    assert marg_sa.shape == (2, 2)
    assert math.isclose(float(marg_sa.sum()), 1.0, rel_tol=1e-12)

    # Separated model satisfies S _|_ O | A to <= 1e-8 (E0.3)
    cmi_sep = exact_model_cmi(model_sep, constraint)
    assert cmi_sep <= 1e-8

    # Unseparated model detects dependence > 0 (E0.3 sensitivity)
    cmi_unsep = exact_model_cmi(model_unsep, constraint)
    assert cmi_unsep > 0.05

    # Sampling works on both backends
    sampled = model_sep.sample(200)
    assert list(sampled.columns) == ["S", "O", "A", "W"]
    assert len(sampled) == 200
    for col, card in dom_dict.items():
        assert sampled[col].min() >= 0 and sampled[col].max() < card


def test_pgm_model_unary_compression_preserves_ci() -> None:
    """Verify PGMModel decompresses collapsed 'other' buckets uniformly and preserves CMI == 0."""
    orig_dom = mbi.Domain(["S", "O", "A", "W"], [2, 2, 2, 4])
    comp_dom = mbi.Domain(["S", "O", "A", "W"], [2, 2, 2, 3])
    # W has 4 categories; categories [0, 2] kept, [1, 3] collapsed into bucket index 2
    supports = {
        "S": np.array([True, True]),
        "O": np.array([True, True]),
        "A": np.array([True, True]),
        "W": np.array([True, False, True, False]),
    }

    rng = np.random.default_rng(7)
    df_comp = pd.DataFrame(
        {
            "S": rng.integers(0, 2, size=300),
            "O": rng.integers(0, 2, size=300),
            "A": rng.integers(0, 2, size=300),
            "W": rng.integers(0, 3, size=300),
        }
    )
    ds_comp = mbi.Dataset(df_comp, comp_dom)
    cliques = [("S", "A"), ("A", "O"), ("S", "W")]
    meas = [mbi.LinearMeasurement(ds_comp.project(cl).datavector(), cl, 1.0) for cl in cliques]
    est = mbi_est.mirror_descent(comp_dom, meas, iters=300)

    wrapped = PGMModel(est, original_domain=orig_dom, supports=supports)
    marg_w = wrapped.marginal(["W"])
    assert marg_w.shape == (4,)
    assert math.isclose(float(marg_w.sum()), 1.0, rel_tol=1e-12)
    assert math.isclose(float(marg_w[1]), float(marg_w[3]), rel_tol=1e-12)

    c_main = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])
    assert exact_model_cmi(wrapped, c_main) <= 1e-12

    sampled = wrapped.sample(150, rng=rng)
    assert set(sampled.columns) == {"S", "O", "A", "W"}
    assert sampled["W"].isin([0, 1, 2, 3]).all()


def test_exact_cmi_kl_optimal_repair_identity_and_empty_z() -> None:
    """Verify KL(P || Q*) == CMI(P) and CMI(Q*) == 0 on random joint distributions, plus empty Z."""
    rng = np.random.default_rng(99)
    dom = mbi.Domain(["X", "Y", "Z", "W"], [3, 2, 2, 2])

    for _ in range(10):
        raw = rng.dirichlet(np.ones(dom.size())).reshape(dom.shape)
        p_model = ArrayModel(dom, raw)
        c = CISpec(name="c", X=["X"], Y=["Y"], Z=["Z"])

        p_xyz = p_model.marginal(["X", "Y", "Z"])
        p_z = p_xyz.sum(axis=(0, 1), keepdims=True)
        p_xz = p_xyz.sum(axis=1, keepdims=True)
        p_yz = p_xyz.sum(axis=0, keepdims=True)
        # Q*(x, y, z, w) = P(z) P(x|z) P(y|z) P(w|x,y,z)
        q_xyz = (p_xz / p_z) * (p_yz / p_z) * p_z
        p_w_given_xyz = raw / np.where(p_xyz[..., None] > 0, p_xyz[..., None], 1.0)
        q_full = q_xyz[..., None] * p_w_given_xyz
        q_model = ArrayModel(dom, q_full)

        assert exact_model_cmi(q_model, c) <= 1e-12
        assert math.isclose(
            kl_divergence(raw, q_full),
            exact_model_cmi(p_model, c),
            rel_tol=1e-9,
            abs_tol=1e-11,
        )

    # Empty Z (COMPAS-style)
    c_no_z = CISpec(name="compas_like", X=["X"], Y=["Y"], Z=[])
    p_xy = np.outer([0.3, 0.5, 0.2], [0.4, 0.6])
    p_zw = np.ones((2, 2)) / 4.0
    prod_joint = p_xy[:, :, None, None] * p_zw[None, None, :, :]
    indep_model = ArrayModel(dom, prod_joint)
    assert exact_model_cmi(indep_model, c_no_z) <= 1e-12

    # Empirical CMI matches exact CMI on large sample and with/without domain
    sample_df = p_model.sample(20000, rng=rng)
    emp_with_dom = empirical_cmi(sample_df, c, domain=dom)
    emp_no_dom = empirical_cmi(sample_df, c, domain=None)
    assert math.isclose(emp_with_dom, emp_no_dom, rel_tol=1e-12, abs_tol=1e-12)
    assert abs(emp_with_dom - exact_model_cmi(p_model, c)) < 0.01

    emp_no_z_dom = empirical_cmi(sample_df, c_no_z, domain=dom)
    emp_no_z_raw = empirical_cmi(sample_df, c_no_z, domain=None)
    assert math.isclose(emp_no_z_dom, emp_no_z_raw, rel_tol=1e-12, abs_tol=1e-12)

    emp_marg = empirical_marginal(sample_df, dom, ["X", "Z"])
    assert emp_marg.shape == (3, 2)
    assert math.isclose(float(emp_marg.sum()), 1.0, rel_tol=1e-12)

    # CMI floor formula
    floor_with_z = cmi_sampling_floor(dom, c, n=1000)
    assert math.isclose(floor_with_z, (3 - 1) * (2 - 1) * 2 / 2000.0, rel_tol=1e-12)
    floor_no_z = cmi_sampling_floor(dom, c_no_z, n=1000)
    assert math.isclose(floor_no_z, (3 - 1) * (2 - 1) * 1 / 2000.0, rel_tol=1e-12)


def test_fit_result_and_synthesizer_interface() -> None:
    class DummySynth(Synthesizer):
        name = "dummy"

        def fit(self, data, domain, constraints, rho, seed):
            state = set_global_seed(seed)
            ledger = PrivacyLedger(rho)
            ledger.record_post_processing("noop")
            probs = np.ones(domain.shape, dtype=np.float64) / float(domain.size())
            model = ArrayModel(domain, probs)
            return FitResult(
                model=model,
                sample_fn=lambda n: model.sample(n, rng=state.np_rng),
                structure={"scopes": []},
                ledger=ledger,
                timings={"total": 0.0},
            )

    dom = mbi.Domain(["X", "Y"], [2, 2])
    df = pd.DataFrame({"X": [0, 1], "Y": [1, 0]})
    ds = mbi.Dataset(df, dom)
    c = CISpec(name="main", X=["X"], Y=["Y"], Z=[])
    res = DummySynth().fit(ds, dom, [c], rho=1.0, seed=42)
    assert res.model is not None
    assert exact_model_cmi(res.model, c) <= 1e-12
    assert len(res.ledger) == 1
    assert res.sample(10).shape == (10, 2)


def test_deterministic_seeding_across_all_generators() -> None:
    """E0.6 foundation: same seed produces identical streams across random, numpy, jax, DataSynthesizer."""
    from DataSynthesizer.lib import PrivBayes as ds_pb

    def draw_all(seed: int):
        state = set_global_seed(seed)
        py_global = [random.random() for _ in range(4)]
        py_local = [state.py_rng.random() for _ in range(4)]
        np_global = np.random.normal(size=4)
        np_local = state.np_rng.normal(size=4)
        jax_draws = np.asarray(jax.random.uniform(state.split_jax_key(), shape=(4,)))
        ds_draws = [ds_pb.random.random() for _ in range(3)]
        return py_global, py_local, np_global, np_local, jax_draws, ds_draws

    run1 = draw_all(2026)
    run2 = draw_all(2026)
    run3 = draw_all(2027)

    assert run1[0] == run2[0]
    assert run1[1] == run2[1]
    assert np.array_equal(run1[2], run2[2])
    assert np.array_equal(run1[3], run2[3])
    assert np.array_equal(run1[4], run2[4])
    assert run1[5] == run2[5]
    assert run1[0] != run3[0]


def test_pgm_model_sample_silences_mbi_groupby_future_warning() -> None:
    """PGMModel.sample() suppresses the harmless FutureWarning from mbi.markov_random_field."""
    df, dom_dict = _make_correlated_dataset(n=200, seed=11)
    est = _fit_installed_mbi(df, dom_dict, [("S", "A"), ("A", "O"), ("S", "W")])
    model = PGMModel(est)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sampled = model.sample(50, method="sample")

    assert len(sampled) == 50
    future_msgs = [
        str(w.message) for w in caught if issubclass(w.category, FutureWarning)
    ]
    assert not any("DataFrameGroupBy.apply" in msg for msg in future_msgs)


@pytest.mark.parametrize("backend", ["installed_mbi_1_0", "vendored_graphical_model"])
def test_pgm_model_sample_indirect_path_eliminated_proxy(backend: str) -> None:
    """PGMModel.sample() preserves indirect path X-W-Y when proxy W is eliminated before X and Y."""
    rng = np.random.default_rng(77)
    n_fit = 4000
    a = rng.integers(0, 5, size=n_fit)
    x = np.where(rng.random(n_fit) < 0.75, a % 2, 1 - (a % 2))
    w = np.where(rng.random(n_fit) < 0.90, x, 1 - x)
    y = np.where(rng.random(n_fit) < 0.90, w, 1 - w)
    b = np.where(y == 1, rng.integers(2, 5, size=n_fit), rng.integers(0, 3, size=n_fit))
    df = pd.DataFrame({"A": a, "X": x, "W": w, "Y": y, "B": b})
    dom_dict = {"A": 5, "X": 2, "W": 2, "Y": 2, "B": 5}
    dom = mbi.Domain(list(dom_dict.keys()), list(dom_dict.values()))
    cliques = [("A", "X"), ("X", "W"), ("W", "Y"), ("Y", "B")]

    _, elim_order = mbi.junction_tree.make_junction_tree(dom, cliques)
    assert elim_order.index("W") < min(elim_order.index("X"), elim_order.index("Y"))

    est = (
        _fit_installed_mbi(df, dom_dict, cliques)
        if backend == "installed_mbi_1_0"
        else _fit_vendored_mbi(df, dom_dict, cliques)
    )
    model = PGMModel(est)
    c_xy = CISpec(name="xy", X=["X"], Y=["Y"], Z=[])
    mod_cmi = exact_model_cmi(model, c_xy)
    assert mod_cmi > 0.15

    n_samp = 30_000
    sampled = model.sample(n_samp, rng=np.random.default_rng(123))
    p_mod = model.marginal(dom.attrs)
    p_emp = empirical_marginal(sampled, dom, dom.attrs)
    tvd_full = 0.5 * float(np.abs(p_mod - p_emp).sum())
    assert tvd_full < 0.025

    emp_cmi = empirical_cmi(sampled, c_xy, domain=dom)
    assert emp_cmi > 0.15
    assert abs(emp_cmi - mod_cmi) < 0.02


@pytest.mark.parametrize("backend", ["installed_mbi_1_0", "vendored_graphical_model"])
def test_pgm_model_sample_no_berkson_collider_leak_and_negative_clip(backend: str) -> None:
    """Verify no Berkson collider leak (X -> Z <- Y), conditional CI sampling, and -1e-16 clipping."""
    dom = mbi.Domain(["X", "Y", "Z"], [4, 4, 2])
    p_xyz = np.zeros((4, 4, 2), dtype=np.float64)
    for xv in range(4):
        for yv in range(4):
            z_main = (xv + yv) % 2
            p_xyz[xv, yv, z_main] = 0.92 / 16.0
            p_xyz[xv, yv, 1 - z_main] = 0.08 / 16.0
    counts_xyz = p_xyz.ravel() * 10_000.0

    if backend == "installed_mbi_1_0":
        est_col = mbi_est.mirror_descent(
            dom, [mbi.LinearMeasurement(counts_xyz, ("X", "Y", "Z"), 1.0)], iters=500
        )
    else:
        v_dom = vendored_mbi.Domain(list(dom.attrs), list(dom.shape))
        est_col = vendored_mbi.estimation.mirror_descent(
            v_dom,
            [vendored_mbi.LinearMeasurement(counts_xyz, ("X", "Y", "Z"), 1.0)],
            iters=500,
        )

    collider_model = PGMModel(est_col)
    c_xy = CISpec(name="xy", X=["X"], Y=["Y"], Z=[])
    c_xy_z = CISpec(name="xy_z", X=["X"], Y=["Y"], Z=["Z"])
    assert exact_model_cmi(collider_model, c_xy) <= 1e-10
    assert exact_model_cmi(collider_model, c_xy_z) > 0.2

    n_samp = 30_000
    sampled_col = collider_model.sample(n_samp, rng=np.random.default_rng(321))
    assert empirical_cmi(sampled_col, c_xy, domain=dom) < 5.0 * cmi_sampling_floor(dom, c_xy, n_samp)
    tvd_col = 0.5 * float(
        np.abs(collider_model.marginal(dom.attrs) - empirical_marginal(sampled_col, dom, dom.attrs)).sum()
    )
    assert tvd_col < 0.02

    # Conditional CI MRF (X - Z - Y) with low-cardinality Z also samples cleanly without round() distortion
    counts_xz = (p_xyz.sum(axis=1) * 10_000.0).ravel()
    counts_yz = (p_xyz.sum(axis=0) * 10_000.0).ravel()
    if backend == "installed_mbi_1_0":
        est_ci = mbi_est.mirror_descent(
            dom,
            [
                mbi.LinearMeasurement(counts_xz, ("X", "Z"), 1.0),
                mbi.LinearMeasurement(counts_yz, ("Y", "Z"), 1.0),
            ],
            iters=500,
        )
    else:
        v_dom = vendored_mbi.Domain(list(dom.attrs), list(dom.shape))
        est_ci = vendored_mbi.estimation.mirror_descent(
            v_dom,
            [
                vendored_mbi.LinearMeasurement(counts_xz, ("X", "Z"), 1.0),
                vendored_mbi.LinearMeasurement(counts_yz, ("Y", "Z"), 1.0),
            ],
            iters=500,
        )
    ci_model = PGMModel(est_ci)
    assert exact_model_cmi(ci_model, c_xy_z) <= 1e-10
    sampled_ci = ci_model.sample(n_samp, rng=np.random.default_rng(654))
    assert empirical_cmi(sampled_ci, c_xy_z, domain=dom) < 5.0 * cmi_sampling_floor(
        dom, c_xy_z, n_samp
    )


def test_pgm_model_sample_clips_tiny_negatives_and_uniform_fallback() -> None:
    """PGMModel.sample() clips -1e-16 entries and falls back to uniform on zero slices."""

    class _MockFactor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def datavector(self, flatten: bool = False) -> np.ndarray:
            return self._arr.ravel() if flatten else self._arr

    class _MockEst:
        domain = mbi.Domain(["X", "Y"], [2, 2])
        cliques = [("X", "Y")]

        def project(self, attrs: tuple[str, ...]) -> _MockFactor:
            if tuple(attrs) == ("X",):
                return _MockFactor(np.array([0.5, 0.5]))
            if tuple(attrs) == ("Y",):
                return _MockFactor(np.array([0.5, 0.5]))
            if tuple(attrs) == ("X", "Y"):
                return _MockFactor(np.array([[-1e-16, 0.5], [0.5, -1e-16]]))
            if tuple(attrs) == ("Y", "X"):
                return _MockFactor(np.array([[-1e-16, 0.5], [0.5, -1e-16]]))
            raise AssertionError(f"Unexpected attrs {attrs}")

    model = PGMModel(_MockEst())
    sampled = model.sample(400, rng=np.random.default_rng(0))
    assert sampled.shape == (400, 2)
    assert ((sampled["X"] + sampled["Y"]) == 1).all()


def test_seeding_64bit_seed_mask() -> None:
    """set_global_seed accepts >32-bit and negative seeds without numpy legacy seed ValueError."""
    big_seed = (1 << 40) + 12345
    s1 = set_global_seed(big_seed)
    d1 = np.random.random(4)
    s2 = set_global_seed(big_seed)
    d2 = np.random.random(4)
    assert np.array_equal(d1, d2)
    assert np.array_equal(s1.np_rng.random(4), s2.np_rng.random(4))

    s_neg = set_global_seed(-42)
    assert np.isfinite(s_neg.np_rng.random())
