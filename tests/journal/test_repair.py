"""Tests for post-release repair (E0.4 exact Q*, decoupling, multi-CI, wrapper)."""

from __future__ import annotations

import math

from mbi import Dataset, Domain, LinearMeasurement, estimation
import numpy as np
import pandas as pd
import pytest

from privci_j.constraints import CISpec
from privci_j.methods import AIM, MST
from privci_j.models import (
    ArrayModel,
    PGMModel,
    cmi_sampling_floor,
    empirical_cmi,
    exact_model_cmi,
    kl_divergence,
)
from privci_j.repair import (
    PostRepairSynthesizer,
    optimal_repair_distribution,
    optimal_repair_model,
    optimal_repair_table,
    sequential_repair_table,
    simple_decouple_table,
)


@pytest.mark.parametrize(
    "attrs,shape,x,y,z,sparse",
    [
        (["X", "Y", "Z", "W"], [3, 2, 2, 2], ["X"], ["Y"], ["Z"], False),
        (["X", "Y", "Z", "W"], [2, 3, 2, 2], ["X"], ["Y"], ["Z"], True),
        (["X", "Y", "W"], [3, 3, 2], ["X"], ["Y"], [], False),
        (["X", "Y", "Z"], [2, 2, 3], ["X"], ["Y"], ["Z"], False),
    ],
)
def test_optimal_repair_distribution_e04_exact_identities(
    attrs: list[str],
    shape: list[int],
    x: list[str],
    y: list[str],
    z: list[str],
    sparse: bool,
) -> None:
    """E0.4: CMI(Q*) == 0 and KL(P || Q*) == CMI(P) in nats on random distributions."""
    rng = np.random.default_rng(42 + len(attrs) + int(sparse))
    dom = Domain(attrs, shape)
    c = CISpec(name="c", X=x, Y=y, Z=z)

    for _ in range(5):
        raw = rng.dirichlet(np.ones(dom.size())).reshape(dom.shape)
        if sparse:
            mask = rng.random(dom.shape) > 0.35
            if mask.any():
                raw = np.where(mask, raw, 0.0)
            if raw.sum() == 0.0:
                raw.flat[0] = 1.0
        p_model = ArrayModel(dom, raw)
        q_model = optimal_repair_distribution(raw, dom, c)

        assert exact_model_cmi(q_model, c) <= 1e-12
        kl_pq = kl_divergence(p_model.marginal(dom.attrs), q_model.marginal(dom.attrs))
        cmi_p = exact_model_cmi(p_model, c)
        assert math.isclose(kl_pq, cmi_p, rel_tol=1e-9, abs_tol=1e-10)


def test_optimal_repair_model_on_fitted_pgm() -> None:
    """optimal_repair_model repairs an unconstrained PGMModel to CMI == 0."""
    rng = np.random.default_rng(8)
    n = 600
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    o = np.where(rng.random(n) < 0.85, s, 1 - s)
    w = np.where(rng.random(n) < 0.8, s, a)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 2])
    ds = Dataset(df, dom)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    meas = [
        LinearMeasurement(ds.project(cl).datavector(), cl, 1.0)
        for cl in [("S", "O"), ("S", "A"), ("A", "O"), ("S", "W")]
    ]
    est = estimation.mirror_descent(dom, meas, iters=300)
    pgm = PGMModel(est, original_domain=dom)
    assert exact_model_cmi(pgm, c) > 0.05

    repaired = optimal_repair_model(pgm, c)
    assert exact_model_cmi(repaired, c) <= 1e-12
    assert math.isclose(
        kl_divergence(pgm.marginal(dom.attrs), repaired.marginal(dom.attrs)),
        exact_model_cmi(pgm, c),
        rel_tol=1e-9,
        abs_tol=1e-10,
    )


@pytest.mark.parametrize("with_z", [True, False])
def test_optimal_repair_table_and_simple_decouple(with_z: bool) -> None:
    """Table-based repair & decoupling reduce CMI toward floor, log stats, and respect seeds."""
    rng = np.random.default_rng(123 if with_z else 456)
    n = 4000
    z = rng.integers(0, 2, size=n)
    x = np.where(rng.random(n) < 0.75, z, 1 - z)
    w = np.where(rng.random(n) < 0.9, x, 1 - x)
    y = np.where(rng.random(n) < 0.9, w, z)
    df = pd.DataFrame({"X": x, "Y": y, "Z": z, "W": w})
    dom = Domain(["X", "Y", "Z", "W"], [2, 2, 2, 2])
    c = CISpec(name="c", X=["X"], Y=["Y"], Z=["Z"] if with_z else [])

    cmi_before = empirical_cmi(df, c, dom)
    assert cmi_before > 0.1

    rep1, stats1 = optimal_repair_table(df, c, seed=77)
    rep2, _ = optimal_repair_table(df, c, seed=77)
    pd.testing.assert_frame_equal(rep1, rep2)
    assert list(rep1.columns) == list(df.columns)
    assert (
        stats1.exact_matches + stats1.fallback_xz + stats1.fallback_z + stats1.fallback_global
        == len(df)
    )
    floor = cmi_sampling_floor(dom, c, n)
    assert empirical_cmi(rep1, c, dom) < max(5.0 * floor, 0.01)

    dec_df = simple_decouple_table(df, c, domain=dom, seed=77)
    assert list(dec_df.columns) == list(df.columns)
    assert empirical_cmi(dec_df, c, dom) < max(5.0 * floor, 0.01)


def test_sequential_repair_multi_ci() -> None:
    """Sequential repair handles multiple constraints and logs per-step metadata."""
    rng = np.random.default_rng(31)
    n = 800
    s = rng.integers(0, 2, size=n)
    w = np.where(rng.random(n) < 0.85, s, 1 - s)
    y = np.where(rng.random(n) < 0.85, w, 1 - w)
    z = rng.integers(0, 2, size=n)
    df = pd.DataFrame({"S": s, "W": w, "Y": y, "Z": z})
    c1 = CISpec(name="c1", X=["S"], Y=["Y"], Z=["Z"])
    c2 = CISpec(name="c2", X=["W"], Y=["Y"], Z=["Z", "S"])

    out_opt, logs_opt = sequential_repair_table(
        df, [c1, c2], method="optimal", cycles=2, seed=9
    )
    assert len(out_opt) == n
    assert list(out_opt.columns) == list(df.columns)
    assert len(logs_opt) == 4
    assert [entry["constraint"] for entry in logs_opt] == ["c1", "c2", "c1", "c2"]
    for entry in logs_opt:
        assert math.isfinite(entry["post_repair_cmi"]) and entry["post_repair_cmi"] >= 0.0
        assert set(entry["residual_cmi"].keys()) == {"c1", "c2"}
        assert all(math.isfinite(v) and v >= 0.0 for v in entry["residual_cmi"].values())
        assert entry["post_repair_cmi"] == entry["residual_cmi"][entry["constraint"]]

    out_dec, logs_dec = sequential_repair_table(
        df, [c1, c2], method="decouple", cycles=1, seed=9
    )
    assert len(out_dec) == n
    assert len(logs_dec) == 2
    for entry in logs_dec:
        assert math.isfinite(entry["post_repair_cmi"]) and entry["post_repair_cmi"] >= 0.0
        assert set(entry["residual_cmi"].keys()) == {"c1", "c2"}
        assert all(math.isfinite(v) and v >= 0.0 for v in entry["residual_cmi"].values())
        assert entry["post_repair_cmi"] == entry["residual_cmi"][entry["constraint"]]


def test_post_repair_synthesizer_wrapper_zero_privacy_cost() -> None:
    """PostRepairSynthesizer wraps MST/AIM at zero extra privacy cost and is deterministic."""
    rng = np.random.default_rng(19)
    n = 500
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = np.where(rng.random(n) < 0.9, s, 1 - s)
    o = np.where(rng.random(n) < 0.85, w, a)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 2])
    ds = Dataset(df, dom)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    mst_base = MST(md_iters_select=100, md_iters_final=150)
    mst_unc = mst_base.fit(ds, dom, [], rho=1.0, seed=5)

    mst_rep = PostRepairSynthesizer(
        MST(md_iters_select=100, md_iters_final=150),
        method="optimal",
        exact_model=True,
    )
    assert mst_rep.name == "mst+repair"
    res_rep = mst_rep.fit(ds, dom, [c], rho=1.0, seed=5)
    assert math.isclose(res_rep.ledger.spent, mst_unc.ledger.spent, rel_tol=1e-12)
    assert res_rep.ledger.entries[-1].operation == "post_optimal"
    assert res_rep.ledger.entries[-1].rho_cost == 0.0
    assert res_rep.model is not None
    assert exact_model_cmi(res_rep.model, c) <= 1e-12

    aim_dec = PostRepairSynthesizer(
        AIM(degree=2, rounds=4, max_iters=60, final_iters=60),
        method="decouple",
    )
    assert aim_dec.name == "aim+decouple"
    res1 = aim_dec.fit(ds, dom, [c], rho=1.0, seed=5)
    res2 = aim_dec.fit(ds, dom, [c], rho=1.0, seed=5)
    assert res1.model is None
    assert res1.ledger.entries[-1].rho_cost == 0.0
    df1 = res1.sample(200)
    df2 = res2.sample(200)
    pd.testing.assert_frame_equal(df1, df2)
    assert list(df1.columns) == list(dom.attrs)
