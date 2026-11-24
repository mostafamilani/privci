"""Tests for ChowLiu, ChowLiuCI, TreeModel, BestSplit, and structural_cost."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

from mbi import Dataset, Domain
import numpy as np
import pandas as pd
import pytest

from privci.generate import optimal_fair_tree
from privci_j.admission import brute_force_separates
from privci_j.constraints import CISpec, load_constraints, load_journal_config
from privci_j.methods import ChowLiu, ChowLiuCI, TreeModel, pairwise_mi_matrix
from privci_j.metrics import BestSplit, compute_best_split, structural_cost
from privci_j.models import (
    empirical_cmi,
    empirical_marginal,
    exact_model_cmi,
    kl_divergence,
)


def _make_proxy_table(n: int = 1500, seed: int = 7) -> tuple[pd.DataFrame, Domain]:
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, size=n)
    x = np.where(rng.random(n) < 0.7, z, 1 - z)
    w = np.where(rng.random(n) < 0.9, x, 1 - x)
    y = np.where(rng.random(n) < 0.85, w, z)
    u = np.where(rng.random(n) < 0.8, x, rng.integers(0, 2, size=n))  # one-sided attr
    df = pd.DataFrame({"X": x, "Y": y, "Z": z, "W": w, "U": u})
    dom = Domain(["X", "Y", "Z", "W", "U"], [2, 2, 2, 2, 2])
    return df, dom


def test_chow_liu_ci_exact_model_cmi_and_zero_ledger() -> None:
    """E0.3 for ChowLiuCI: exact_model_cmi <= 1e-8 across Z!=(), Z=(), and multi-CI."""
    df, dom = _make_proxy_table(n=1200, seed=11)
    ds = Dataset(df, dom)
    c_main = CISpec(name="main", X=["X"], Y=["Y"], Z=["Z"])

    cl_unc = ChowLiu().fit(ds, dom, [c_main], rho=0.0, seed=0)
    assert cl_unc.ledger.spent == 0.0
    assert isinstance(cl_unc.model, TreeModel)
    assert exact_model_cmi(cl_unc.model, c_main) > 0.01

    cl_ci = ChowLiuCI().fit(ds, dom, [c_main], rho=0.0, seed=0)
    assert cl_ci.ledger.spent == 0.0
    assert cl_ci.structure["solver_mode"] == "exact_split_mst"
    assert exact_model_cmi(cl_ci.model, c_main) <= 1e-12
    assert cl_ci.structure["mi_sum"] <= cl_unc.structure["mi_sum"] + 1e-12

    # Empty Z (COMPAS-style) -> 2-component forest
    c_no_z = CISpec(name="no_z", X=["X"], Y=["Y"], Z=[])
    cl_no_z = ChowLiuCI().fit(ds, dom, [c_no_z], rho=0.0, seed=0)
    assert len(cl_no_z.structure["edges"]) == len(dom.attrs) - 2
    assert exact_model_cmi(cl_no_z.model, c_no_z) <= 1e-12

    # Multi-CI greedy fallback
    c_proxy = CISpec(name="proxy", X=["W"], Y=["Y"], Z=["Z", "X"])
    cl_multi = ChowLiuCI().fit(ds, dom, [c_main, c_proxy], rho=0.0, seed=0)
    assert cl_multi.structure["solver_mode"] == "greedy"
    assert exact_model_cmi(cl_multi.model, c_main) <= 1e-12
    assert exact_model_cmi(cl_multi.model, c_proxy) <= 1e-12

    # TreeModel marginal vs full joint & sampling
    p_full = cl_ci.model.marginal(dom.attrs)
    assert math.isclose(float(p_full.sum()), 1.0, rel_tol=1e-12)
    p_xy = cl_ci.model.marginal(["X", "Y"])
    assert p_xy.shape == (2, 2)
    sample_df = cl_ci.sample(300)
    assert list(sample_df.columns) == list(dom.attrs)
    assert len(sample_df) == 300


def test_chow_liu_ci_matches_brute_force_prufer_trees() -> None:
    """Verify ChowLiuCI exact_split_mst matches legacy Prüfer tree enumeration for d=5,6."""
    rng = np.random.default_rng(2026)
    for d in (5, 6):
        attrs = [f"A{i}" for i in range(d)]
        c = CISpec(name="c", X=["A0"], Y=["A1"], Z=["A2"])
        solver = ChowLiuCI()

        for _ in range(5):
            raw = rng.uniform(0.0, 2.0, size=(d, d))
            mi_mat = 0.5 * (raw + raw.T)
            np.fill_diagonal(mi_mat, 0.0)

            edges_split, mi_split, mode, _ = solver._select_edges(attrs, mi_mat, [c])
            assert mode == "exact_split_mst"
            assert brute_force_separates(attrs, edges_split, c)

            # Reference Prüfer enumeration from legacy generate.py
            edges_bf, mi_bf, bf_mode = optimal_fair_tree(
                attrs, mi_mat, ["A0"], "A1", ["A2"], exact_max_n=8
            )
            assert bf_mode == "exact"
            assert math.isclose(mi_split, mi_bf, rel_tol=1e-12, abs_tol=1e-12)


def test_best_split_price_and_structural_cost() -> None:
    """Verify BestSplit price = 0 without proxy, > 0 with proxy, and structural_cost."""
    rng = np.random.default_rng(99)
    n = 2000

    # Case 1: Exact one-sided distribution (U depends only on X; X _|_ Y | Z) -> price == 0
    rows1: list[tuple[int, int, int, int]] = []
    c_xz = [[3, 1], [1, 3]]
    c_yz = [[3, 1], [1, 3]]
    c_ux = [[4, 1], [1, 4]]
    for z_val in (0, 1):
        for x_val in (0, 1):
            for y_val in (0, 1):
                for u_val in (0, 1):
                    cnt = c_xz[z_val][x_val] * c_yz[z_val][y_val] * c_ux[x_val][u_val]
                    rows1.extend([(x_val, y_val, z_val, u_val)] * cnt)
    df1 = pd.DataFrame(rows1, columns=["X", "Y", "Z", "U"])
    dom1 = Domain(["X", "Y", "Z", "U"], [2, 2, 2, 2])
    c1 = CISpec(name="c1", X=["X"], Y=["Y"], Z=["Z"])

    bs1 = BestSplit().fit(df1, dom1, c1)
    assert bs1.side["U"] == "L"
    assert bs1.price <= 1e-12
    assert bs1.per_attr_delta["U"] > 0.05

    # Case 2: Strong proxy W (X -> W -> Y) creates large structural price
    df2, dom2 = _make_proxy_table(n=2000, seed=13)
    c2 = CISpec(name="c2", X=["X"], Y=["Y"], Z=["Z"])
    bs2 = compute_best_split(df2, dom2, c2)
    assert math.isclose(bs2.repair_cost, empirical_cmi(df2, c2, dom2), rel_tol=1e-12)
    assert bs2.price > 0.05
    assert bs2.per_attr_delta["W"] > 0.05
    assert all(delta >= 0.0 for delta in bs2.per_attr_delta.values())

    # structural_cost on full scope converges near 0 on strictly positive df1,
    # and on ChowLiu tree scopes matches exact KL(P || P_tree) on df2.
    sc_full_df1 = structural_cost(df1, dom1, [list(dom1.attrs)], iters=800)
    assert sc_full_df1 < 1e-4

    sc_full_df2 = structural_cost(df2, dom2, [list(dom2.attrs)], iters=1500)
    cl_res = ChowLiu().fit(Dataset(df2, dom2), dom2, [], rho=0.0, seed=0)
    p_real = empirical_marginal(df2, dom2, dom2.attrs)
    kl_tree = kl_divergence(p_real, cl_res.model.marginal(dom2.attrs))
    sc_tree = structural_cost(df2, dom2, cl_res.structure["edges"], iters=1500)
    assert sc_full_df2 < 0.005
    assert sc_full_df2 < sc_tree
    assert math.isclose(sc_tree, kl_tree, rel_tol=1e-5, abs_tol=1e-5)


def test_references_fast_yaml_smoke() -> None:
    """Smoke check ChowLiu, ChowLiuCI, and BestSplit on fast.yaml Adult & COMPAS fold 1."""
    privci_root = Path(__file__).resolve().parents[2]
    cfg = load_journal_config(privci_root / "config" / "journal" / "fast.yaml")

    for ds_name in cfg["experiment"]["datasets"]:
        ds_dir = privci_root / cfg["datasets"][ds_name]["data_dir"]
        train_path = ds_dir / f"{ds_name}-1-train.csv"
        domain_path = ds_dir / "domain.json"
        if not train_path.exists() or not domain_path.exists():
            pytest.skip(f"Missing preprocessed data at {train_path}")

        ds = Dataset.load(str(train_path), str(domain_path))
        constraints = load_constraints(cfg, ds_name, ds.domain.attrs)
        c = constraints[0]

        res_cl = ChowLiu().fit(ds, ds.domain, constraints, rho=0.0, seed=0)
        res_ci = ChowLiuCI().fit(ds, ds.domain, constraints, rho=0.0, seed=0)
        assert res_ci.structure["solver_mode"] == "exact_split_mst"
        assert res_ci.structure["mi_sum"] <= res_cl.structure["mi_sum"] + 1e-12
        assert exact_model_cmi(res_ci.model, c) <= 1e-8

        bs = BestSplit().fit(ds, ds.domain, c)
        assert bs.bestsplit_cost >= bs.repair_cost - 1e-12
        assert bs.price >= 0.0
