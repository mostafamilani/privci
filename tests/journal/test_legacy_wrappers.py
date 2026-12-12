"""Tests for legacy PrivCIR and PreFairG wrappers and Week 6 method registry."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mbi import Dataset, Domain

from privci_j.constraints import CISpec
from privci_j.experiments.common import build_synthesizer
from privci_j.methods import mst as mst_module
from privci_j.methods import privcir as privcir_module
from privci_j.methods.mst import MST, PrivCIMST
from privci_j.methods.prefair import PreFairG
from privci_j.methods.privbayes import PrivBayes, PrivCIPrivBayes
from privci_j.methods.privcir import PrivCIR
from privci_j.models import PGMModel, exact_model_cmi
from privci_j.repair import PostRepairSynthesizer


def _make_proxy_dataset(n: int = 1200, seed: int = 42) -> tuple[Dataset, Domain]:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = np.where(rng.random(n) < 0.90, s, 1 - s)
    logit = 1.6 * (2 * s - 1) + 1.4 * (2 * w - 1) + 0.4 * (2 * a - 1)
    o = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 2])
    return Dataset(df, dom), dom


def test_prefair_g_exact_model_cmi_ledger_and_determinism() -> None:
    """PreFairG guarantees exact_model_cmi <= 1e-8, forbids Y->non-Z edges, obeys ledger, and is deterministic."""
    ds, dom = _make_proxy_dataset(n=1200, seed=10)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    pf = PreFairG(md_iters_select=150, md_iters_final=300)
    res1 = pf.fit(ds, dom, [c], rho=1.5, seed=7)
    res2 = pf.fit(ds, dom, [c], rho=1.5, seed=7)

    assert isinstance(res1.model, PGMModel)
    assert exact_model_cmi(res1.model, c) <= 1e-8
    res1.ledger.assert_within_budget()
    assert res1.ledger.spent <= 1.5 + 1e-12

    # No edge may connect Y ('O') to a non-Z attribute ('S' or 'W')
    for u, v in res1.structure["edges"]:
        assert not ((u == "O" and v != "A") or (v == "O" and u != "A"))

    # E0.6 determinism
    assert res1.structure["edges"] == res2.structure["edges"]
    assert res1.ledger.as_tuples() == res2.ledger.as_tuples()
    assert np.array_equal(res1.model.marginal(dom.attrs), res2.model.marginal(dom.attrs))
    pd.testing.assert_frame_equal(res1.sample(100), res2.sample(100))

    # Empty Z=[] (COMPAS-style) also guarantees exact_model_cmi <= 1e-8
    c_nz = CISpec(name="compas_like", X=["S"], Y=["O"], Z=[])
    res_nz = PreFairG(md_iters_select=150, md_iters_final=300).fit(
        ds, dom, [c_nz], rho=1.5, seed=7
    )
    assert exact_model_cmi(res_nz.model, c_nz) <= 1e-8
    assert all("O" not in e for e in res_nz.structure["edges"])


def test_privcir_ledger_determinism_variant_and_cmi_reduction() -> None:
    """PrivCIR enforces single-pass rho ledger, deterministic sampling, soft variant, and CMI reduction."""
    ds, dom = _make_proxy_dataset(n=1200, seed=11)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    res_unreg = PrivCIR(
        md_iters_select=150, pmd_iters=600, lambda_max=0.0, cmi_ratio=0.1, degree=250
    ).fit(ds, dom, [c], rho=2.0, seed=5)
    res_reg1 = PrivCIR(
        md_iters_select=150, pmd_iters=600, lambda_max=1.0, cmi_ratio=0.1, degree=250
    ).fit(ds, dom, [c], rho=2.0, seed=5)
    res_reg2 = PrivCIR(
        md_iters_select=150, pmd_iters=600, lambda_max=1.0, cmi_ratio=0.1, degree=250
    ).fit(ds, dom, [c], rho=2.0, seed=5)

    assert isinstance(res_reg1.model, PGMModel)
    assert res_reg1.structure["variant"] == "soft"
    assert res_reg1.structure["enforcement"] == "soft"

    # Single-pass zCDP budget <= rho (fixes legacy 5/3 * rho overspend)
    res_reg1.ledger.assert_within_budget()
    assert res_reg1.ledger.spent <= 2.0 + 1e-12

    # Regularization drives model_cmi down substantially relative to lambda_max=0
    cmi_unreg = exact_model_cmi(res_unreg.model, c)
    cmi_reg = exact_model_cmi(res_reg1.model, c)
    assert cmi_unreg > 0.01
    assert cmi_reg < cmi_unreg

    # Determinism (E0.6)
    assert res_reg1.structure["edges"] == res_reg2.structure["edges"]
    assert res_reg1.ledger.as_tuples() == res_reg2.ledger.as_tuples()
    assert np.array_equal(res_reg1.model.marginal(dom.attrs), res_reg2.model.marginal(dom.attrs))
    pd.testing.assert_frame_equal(res_reg1.sample(120), res_reg2.sample(120))

    # Empty Z=[] (COMPAS-style) works cleanly
    c_nz = CISpec(name="compas_like", X=["S"], Y=["O"], Z=[])
    res_nz = PrivCIR(
        md_iters_select=150, pmd_iters=500, lambda_max=1.0, cmi_ratio=0.1, degree=250
    ).fit(ds, dom, [c_nz], rho=2.0, seed=5)
    res_nz.ledger.assert_within_budget()
    assert exact_model_cmi(res_nz.model, c_nz) < exact_model_cmi(
        PrivCIR(md_iters_select=150, pmd_iters=500, lambda_max=0.0).fit(
            ds, dom, [c_nz], rho=2.0, seed=5
        ).model,
        c_nz,
    )

    # Multi-constraint unsupported check fails loudly
    c2 = CISpec(name="c2", X=["W"], Y=["O"], Z=["A"])
    with pytest.raises(ValueError, match="at most 1 CI constraint"):
        PrivCIR(pmd_iters=100).fit(ds, dom, [c, c2], rho=1.0, seed=0)


def test_privcir_collapsed_constraint_column_guard() -> None:
    """PrivCIR handles domain compression collapsing a constraint column (and other columns) safely."""
    rng = np.random.default_rng(99)
    n = 400
    # Rare category in S and rare categories in W collapse under low rho
    s = rng.choice([0, 1, 2, 3], size=n, p=[0.94, 0.02, 0.02, 0.02])
    a = rng.integers(0, 2, size=n)
    w = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.90, 0.03, 0.03, 0.02, 0.02])
    o = ((s > 0) | (w > 0) | (rng.random(n) < 0.3)).astype(int)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [4, 2, 2, 5])
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    # Tiny rho forces high threshold_std * sigma so S and W compress (S collapses to card <= 2 or 1)
    res = PrivCIR(
        compress_domain=True, md_iters_select=100, pmd_iters=200, lambda_max=1.0
    ).fit(Dataset(df, dom), dom, [c], rho=0.005, seed=3)
    res.ledger.assert_within_budget()
    assert res.ledger.spent <= 0.005 + 1e-12
    assert "W" in res.structure["compressed_columns"]
    marg = res.model.marginal(["S", "O", "A", "W"])
    assert marg.shape == (4, 2, 2, 5)
    assert np.all(np.isfinite(marg))
    synth = res.sample(100)
    assert synth.shape == (100, 4)


def test_common_registry_week6_methods() -> None:
    """build_synthesizer instantiates all Week 6 methods cleanly."""
    assert isinstance(build_synthesizer("privbayes"), PrivBayes)
    pb_dsep = build_synthesizer("privci_privbayes")
    assert isinstance(pb_dsep, PrivCIPrivBayes) and pb_dsep.admission_mode == "dsep"
    pb_moral = build_synthesizer("privci_privbayes_moral")
    assert isinstance(pb_moral, PrivCIPrivBayes) and pb_moral.admission_mode == "moral"
    assert isinstance(build_synthesizer("privbayes+repair"), PostRepairSynthesizer)
    assert isinstance(build_synthesizer("privbayes+decouple"), PostRepairSynthesizer)
    assert isinstance(build_synthesizer("privcir"), PrivCIR)
    assert isinstance(build_synthesizer("prefair_g"), PreFairG)
    assert isinstance(build_synthesizer("mst"), MST)
    assert isinstance(build_synthesizer("privci_mst"), PrivCIMST)


def test_prefair_and_privcir_bounded_dp_sensitivities_and_threshold_std(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreFairG & PrivCIR record Bounded-DP Gaussian sqrt(2) & EM 2.0, and PrivCIR wires threshold_std."""
    ds, dom = _make_proxy_dataset(n=400, seed=21)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    em_sens_mst: list[float] = []
    em_sens_cir: list[float] = []
    orig_mst_em = mst_module.exponential_mechanism
    orig_cir_em = privcir_module.exponential_mechanism

    def _spy_mst_em(qualities, eps, sensitivity, rng):
        em_sens_mst.append(float(sensitivity))
        return orig_mst_em(qualities, eps, sensitivity, rng)

    def _spy_cir_em(qualities, eps, sensitivity, rng):
        em_sens_cir.append(float(sensitivity))
        return orig_cir_em(qualities, eps, sensitivity, rng)

    monkeypatch.setattr(mst_module, "exponential_mechanism", _spy_mst_em)
    monkeypatch.setattr(privcir_module, "exponential_mechanism", _spy_cir_em)

    res_pf = PreFairG(md_iters_select=80, md_iters_final=120).fit(
        ds, dom, [c], rho=1.0, seed=7
    )
    res_cir = PrivCIR(md_iters_select=80, pmd_iters=120).fit(
        ds, dom, [c], rho=1.0, seed=7
    )

    assert len(em_sens_mst) >= 1 and all(math.isclose(s, 2.0) for s in em_sens_mst)
    assert len(em_sens_cir) >= 1 and all(math.isclose(s, 2.0) for s in em_sens_cir)

    for res in (res_pf, res_cir):
        res.ledger.assert_within_budget()
        for entry in res.ledger.entries:
            if entry.mechanism == "gaussian":
                sigma = entry.params["sigma"]
                assert math.isclose(
                    entry.params["sensitivity"], math.sqrt(2.0), rel_tol=1e-12
                )
                assert math.isclose(
                    entry.rho_cost, 1.0 / (sigma * sigma), rel_tol=1e-12
                )

    seen_thresholds: list[float] = []
    orig_compress = privcir_module.compress_domain

    def _spy_compress(data, unary_measurements, threshold_std=3.0):
        seen_thresholds.append(float(threshold_std))
        return orig_compress(data, unary_measurements, threshold_std=threshold_std)

    monkeypatch.setattr(privcir_module, "compress_domain", _spy_compress)
    PrivCIR(
        compress_domain=True, threshold_std=1.75, md_iters_select=80, pmd_iters=120
    ).fit(ds, dom, [c], rho=1.0, seed=7)
    assert seen_thresholds == [1.75]


def test_privcir_tvd_regularizer_smoke() -> None:
    """PrivCIR(reg_method='TVD') fits cleanly, reduces CMI, obeys budget, and samples deterministically."""
    ds, dom = _make_proxy_dataset(n=800, seed=17)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    res_unreg = PrivCIR(
        md_iters_select=100, pmd_iters=300, lambda_max=0.0, reg_method="TVD"
    ).fit(ds, dom, [c], rho=1.5, seed=7)
    res_tvd1 = PrivCIR(
        md_iters_select=100, pmd_iters=300, lambda_max=1.0, reg_method="TVD"
    ).fit(ds, dom, [c], rho=1.5, seed=7)
    res_tvd2 = PrivCIR(
        md_iters_select=100, pmd_iters=300, lambda_max=1.0, reg_method="TVD"
    ).fit(ds, dom, [c], rho=1.5, seed=7)

    assert res_tvd1.structure["reg_method"] == "TVD"
    res_tvd1.ledger.assert_within_budget()
    assert res_tvd1.ledger.spent <= 1.5 + 1e-12
    assert exact_model_cmi(res_tvd1.model, c) < exact_model_cmi(res_unreg.model, c)

    s1 = res_tvd1.sample(120)
    s2 = res_tvd2.sample(120)
    assert s1.shape == (120, 4)
    pd.testing.assert_frame_equal(s1, s2)
    for col in dom.attrs:
        assert s1[col].min() >= 0 and s1[col].max() < dom[col]
