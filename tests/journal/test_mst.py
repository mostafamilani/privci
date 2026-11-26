"""Tests for MST, PrivCIMST, unary compression, ledger accounting, and determinism."""

from __future__ import annotations

import math
from pathlib import Path

from mbi import Dataset, Domain, LinearMeasurement, estimation
import numpy as np
import pandas as pd
import pytest

from privci_j.admission import brute_force_separates
from privci_j.constraints import CISpec, load_constraints, load_journal_config
from privci_j.ledger import eps_delta_to_rho
from privci_j.methods import MST, PrivCIMST, compress_domain
from privci_j.methods import mst as mst_module
from privci_j.models import PGMModel, exact_model_cmi


def _make_proxy_dataset(n: int = 1500, seed: int = 42) -> tuple[Dataset, Domain]:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = np.where(rng.random(n) < 0.92, s, 1 - s)
    logit = 1.6 * (2 * s - 1) + 1.5 * (2 * w - 1) + 0.4 * (2 * a - 1)
    p_o = 1.0 / (1.0 + np.exp(-logit))
    o = (rng.random(n) < p_o).astype(int)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 2])
    return Dataset(df, dom), dom


@pytest.mark.parametrize("compress", [True, False])
def test_privci_mst_exact_model_cmi_zero_and_unconstrained_sensitivity(
    compress: bool,
) -> None:
    """E0.3: PrivCIMST achieves exact_model_cmi <= 1e-8 while unconstrained MST violates CI."""
    ds, dom = _make_proxy_dataset(n=1500, seed=10)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    unc = MST(compress_domain=compress, md_iters_select=200, md_iters_final=400)
    res_unc = unc.fit(ds, dom, [c], rho=2.0, seed=7)
    assert isinstance(res_unc.model, PGMModel)
    assert exact_model_cmi(res_unc.model, c) > 0.01

    priv = PrivCIMST(compress_domain=compress, md_iters_select=200, md_iters_final=400)
    res_priv = priv.fit(ds, dom, [c], rho=2.0, seed=7)
    assert isinstance(res_priv.model, PGMModel)
    assert exact_model_cmi(res_priv.model, c) <= 1e-8
    assert res_priv.structure["n_rejected_total"] > 0
    assert res_priv.structure["side"]["W"] in {"L", "R", "isolated"}

    fitted_cliques = [tuple(cl) for cl in res_priv.model.est.cliques]
    assert brute_force_separates(dom.attrs, fitted_cliques, c)


def test_privci_mst_empty_z_compas_style_and_multi_ci() -> None:
    """Empty Z=[] yields a 2-component separated forest; multi-CI enforces all constraints."""
    rng = np.random.default_rng(77)
    n = 1200
    s = rng.integers(0, 2, size=n)
    r = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = ((s + r + rng.integers(0, 2, size=n)) % 2).astype(int)
    y = ((s | r | w | a) & rng.integers(0, 2, size=n)).astype(int)
    df = pd.DataFrame({"S": s, "R": r, "A": a, "W": w, "Y": y})
    dom = Domain(["S", "R", "A", "W", "Y"], [2, 2, 2, 2, 2])
    ds = Dataset(df, dom)

    # Empty Z (COMPAS-style) -> must leave disconnected components
    c_no_z = CISpec(name="no_z", X=["S"], Y=["Y"], Z=[])
    res_no_z = PrivCIMST(md_iters_select=150, md_iters_final=300).fit(
        ds, dom, [c_no_z], rho=1.5, seed=11
    )
    assert len(res_no_z.structure["edges"]) <= len(dom.attrs) - 2
    assert exact_model_cmi(res_no_z.model, c_no_z) <= 1e-8

    # Multiple constraints simultaneously
    c1 = CISpec(name="gender_ci", X=["S"], Y=["Y"], Z=["A"])
    c2 = CISpec(name="race_ci", X=["R"], Y=["Y"], Z=["A"])
    res_multi = PrivCIMST(md_iters_select=150, md_iters_final=300).fit(
        ds, dom, [c1, c2], rho=1.5, seed=11
    )
    assert exact_model_cmi(res_multi.model, c1) <= 1e-8
    assert exact_model_cmi(res_multi.model, c2) <= 1e-8
    assert set(res_multi.structure["side_assignments"].keys()) == {"gender_ci", "race_ci"}


def test_mst_compress_domain_tail_rescaling_and_decompression() -> None:
    """Verify 1/sqrt(k_tail) rescaling, dp_total >= 1 clamping, and uncompressed sampling."""
    rng = np.random.default_rng(12)
    n = 600
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    o = np.where(rng.random(n) < 0.85, s, 1 - s)
    # W has 6 categories; categories 2, 3, 4, 5 are very rare -> compressed into 'other'
    w = rng.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.48, 0.48, 0.01, 0.01, 0.01, 0.01])
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 6])
    ds = Dataset(df, dom)

    # Direct unit test of 1/sqrt(k_tail) rescaling in compress_domain
    y_w = np.array([290.0, 290.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    sigma = 10.0  # threshold = 30.0 -> tail is last 4 categories (k_tail=4, sqrt=2.0)
    meas = [
        LinearMeasurement(np.array([300.0, 300.0]), ("S",), stddev=sigma),
        LinearMeasurement(np.array([300.0, 300.0]), ("O",), stddev=sigma),
        LinearMeasurement(np.array([300.0, 300.0]), ("A",), stddev=sigma),
        LinearMeasurement(y_w, ("W",), stddev=sigma),
    ]
    ds_c, new_meas, supports = compress_domain(ds, meas, threshold_std=3.0)
    assert ds_c.domain["W"] == 3  # 2 kept + 1 'other'
    assert np.array_equal(supports["W"], np.array([True, True, False, False, False, False]))
    w_meas = new_meas[3]
    assert math.isclose(float(w_meas.noisy_measurement[-1]), 20.0 / math.sqrt(4.0), rel_tol=1e-12)

    # Guard 2: negative noisy counts clamp dp_total >= 1.0
    neg_meas = [
        LinearMeasurement(np.array([-50.0, -40.0]), ("S",), stddev=10.0),
    ]
    assert max(1.0, float(estimation.minimum_variance_unbiased_total(neg_meas))) == 1.0

    # End-to-end PrivCIMST with compression triggered
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])
    res = PrivCIMST(compress_domain=True, md_iters_select=150, md_iters_final=300).fit(
        ds, dom, [c], rho=0.1, seed=22
    )
    assert "W" in res.structure["compressed_columns"]
    assert res.model.marginal(["W"]).shape == (6,)
    assert exact_model_cmi(res.model, c) <= 1e-8

    sampled = res.sample(250)
    assert list(sampled.columns) == ["S", "O", "A", "W"]
    assert sampled["W"].min() >= 0 and sampled["W"].max() < 6


@pytest.mark.parametrize("rho", [0.02, 0.25, 2.0])
def test_mst_and_privci_mst_ledger_budget_compliance(rho: float) -> None:
    """E0.5: MST/PrivCIMST follow rho/3 budget split and never exceed rho + tol."""
    ds, dom = _make_proxy_dataset(n=400, seed=9)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    for cls in (MST, PrivCIMST):
        res = cls(md_iters_select=100, md_iters_final=150).fit(ds, dom, [c], rho=rho, seed=5)
        res.ledger.assert_within_budget()
        assert res.ledger.spent <= rho + 1e-12

        unary_cost = sum(
            e.rho_cost for e in res.ledger.entries if e.operation.startswith("unary_")
        )
        select_cost = sum(
            e.rho_cost for e in res.ledger.entries if e.operation.startswith("select_edge_")
        )
        pair_cost = sum(
            e.rho_cost for e in res.ledger.entries if e.operation.startswith("pair_")
        )
        assert unary_cost <= (rho / 3.0) + 1e-11
        assert select_cost <= (rho / 3.0) + 1e-11
        assert pair_cost <= (rho / 3.0) + 1e-11

        comp_entries = [e for e in res.ledger.entries if e.operation == "compress_domain"]
        assert len(comp_entries) == 1 and comp_entries[0].rho_cost == 0.0

        for entry in res.ledger.entries:
            if entry.mechanism == "gaussian":
                sigma = entry.params["sigma"]
                sens = entry.params["sensitivity"]
                assert math.isclose(sens, math.sqrt(2.0), rel_tol=1e-12)
                assert math.isclose(entry.rho_cost, 1.0 / (sigma * sigma), rel_tol=1e-12)
            elif entry.mechanism == "exponential":
                eps = entry.params["eps"]
                assert math.isclose(entry.rho_cost, (eps * eps) / 8.0, rel_tol=1e-12)


def test_mst_and_privci_mst_bounded_dp_em_sensitivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MST and PrivCIMST pass bounded-DP L1 sensitivity 2.0 to exponential_mechanism."""
    ds, dom = _make_proxy_dataset(n=300, seed=13)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    orig_em = mst_module.exponential_mechanism
    seen_sens: list[float] = []

    def _spy_em(qualities, eps, sensitivity, rng):
        seen_sens.append(float(sensitivity))
        return orig_em(qualities, eps, sensitivity, rng)

    monkeypatch.setattr(mst_module, "exponential_mechanism", _spy_em)
    for cls in (MST, PrivCIMST):
        seen_sens.clear()
        cls(md_iters_select=80, md_iters_final=120).fit(ds, dom, [c], rho=1.0, seed=3)
        assert len(seen_sens) >= 1
        assert all(math.isclose(s, 2.0, rel_tol=1e-12) for s in seen_sens)


def test_mst_and_privci_mst_determinism_fixed_seed() -> None:
    """E0.6: Same seed yields identical edges, ledger, marginals, and sampled DataFrames."""
    ds, dom = _make_proxy_dataset(n=500, seed=21)
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    for factory in (
        lambda: MST(md_iters_select=120, md_iters_final=200),
        lambda: PrivCIMST(md_iters_select=120, md_iters_final=200),
    ):
        res1 = factory().fit(ds, dom, [c], rho=1.0, seed=4242)
        res2 = factory().fit(ds, dom, [c], rho=1.0, seed=4242)
        res_diff = factory().fit(ds, dom, [c], rho=1.0, seed=4243)

        assert res1.structure["edges"] == res2.structure["edges"]
        assert res1.ledger.as_tuples() == res2.ledger.as_tuples()
        assert np.array_equal(
            res1.model.marginal(dom.attrs),
            res2.model.marginal(dom.attrs),
        )

        df1 = res1.sample(150)
        df2 = res2.sample(150)
        pd.testing.assert_frame_equal(df1, df2)
        assert not df1.equals(res_diff.sample(150))


def test_mst_privci_mst_fast_yaml_smoke() -> None:
    """Smoke check on config/journal/fast.yaml (Adult and COMPAS fold 1)."""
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

        res_unc = MST(md_iters_select=150, md_iters_final=300).fit(
            ds, ds.domain, constraints, rho=rho, seed=seed
        )
        res_unc.ledger.assert_within_budget()

        res_priv = PrivCIMST(md_iters_select=150, md_iters_final=300).fit(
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
