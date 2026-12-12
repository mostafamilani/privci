"""Unit tests for privci_j/metrics/ (constraint, fidelity, downstream, structure)."""

from __future__ import annotations

import math

from mbi import Domain
import numpy as np
import pandas as pd
import pytest

from privci_j.constraints import CISpec, DatasetSpec
from privci_j.metrics.constraint import (
    ci_test_pvalue,
    cmi_floor_asymptotic,
    cmi_floor_simulated,
    evaluate_constraints,
    model_cmi,
    table_cmi,
)
from privci_j.metrics.downstream import evaluate_downstream
from privci_j.metrics.fidelity import (
    build_opt_repair_reference,
    kl_exact,
    sample_kway_scopes,
    tvd,
    tvd_k,
    tvd_to_clean,
    tvd_to_opt,
    workload_error,
)
from privci_j.metrics.structure import (
    edges_from_structure,
    jaccard_edges,
    summarize_structure,
    tree_mi_sum,
)
from privci_j.models import ArrayModel, empirical_cmi


def test_fidelity_metrics_and_opt_ref() -> None:
    dom = Domain(["X", "Y", "Z", "W"], [2, 2, 2, 2])
    c = CISpec(name="main", X=("X",), Y=("Y",), Z=("Z",))

    assert math.isclose(tvd([0.5, 0.5], [0.5, 0.5]), 0.0, abs_tol=1e-12)
    assert math.isclose(tvd([1.0, 0.0], [0.0, 1.0]), 1.0, abs_tol=1e-12)

    # sample_kway_scopes deterministic subsampling when C(d, k) > max_scopes
    attrs_12 = [f"A{i}" for i in range(12)]
    s1 = sample_kway_scopes(attrs_12, 3, max_scopes=50, seed=9)
    s2 = sample_kway_scopes(attrs_12, 3, max_scopes=50, seed=9)
    assert len(s1) == 50
    assert s1 == s2
    assert len(set(s1)) == 50

    rng = np.random.default_rng(7)
    n = 1500
    z = rng.integers(0, 2, size=n)
    x = np.where(rng.random(n) < 0.7, z, 1 - z)
    w = np.where(rng.random(n) < 0.85, x, 1 - x)
    y = np.where(rng.random(n) < 0.85, w, z)
    df = pd.DataFrame({"X": x, "Y": y, "Z": z, "W": w})

    assert math.isclose(tvd_k(df, df, dom, k=2), 0.0, abs_tol=1e-12)
    assert math.isclose(tvd_to_clean(df, df, dom, k=2), 0.0, abs_tol=1e-12)

    wl = [(("X", "Y"), 2.0), (("Z", "W"), 1.0)]
    assert math.isclose(workload_error(df, df, dom, wl), 0.0, abs_tol=1e-12)

    uniform_model = ArrayModel(dom, np.ones(dom.shape, dtype=np.float64))
    assert kl_exact(df, None, dom) is None
    assert kl_exact(df, uniform_model, dom, max_cells=8) is None
    kl_val = kl_exact(df, uniform_model, dom)
    assert kl_val is not None and kl_val > 0.0

    opt_ref = build_opt_repair_reference(df, dom, c, exact_model=uniform_model)
    assert isinstance(opt_ref, ArrayModel)
    assert tvd_to_opt(opt_ref, df, dom, k=2) >= 0.0

    opt_table_ref = build_opt_repair_reference(df, dom, c, n_multiplier=5, seed=3)
    assert isinstance(opt_table_ref, pd.DataFrame)
    assert len(opt_table_ref) == 5 * len(df)


def test_constraint_metrics_cmi_floor_and_ci_tests() -> None:
    dom = Domain(["X1", "X2", "Y", "Z1", "Z2"], [2, 2, 2, 2, 2])
    c_multi = CISpec(name="multi", X=("X1", "X2"), Y=("Y",), Z=("Z1", "Z2"))
    c_empty_z = CISpec(name="no_z", X=("X1",), Y=("Y",), Z=())

    rng = np.random.default_rng(42)
    n = 3000
    z1 = rng.integers(0, 2, size=n)
    z2 = rng.integers(0, 2, size=n)
    x1 = z1.copy()
    x2 = rng.integers(0, 2, size=n)
    # Independent of (X1, X2) given (Z1, Z2)
    y_ind = np.where(rng.random(n) < 0.7, z1 ^ z2, rng.integers(0, 2, size=n))
    df_ind = pd.DataFrame({"X1": x1, "X2": x2, "Y": y_ind, "Z1": z1, "Z2": z2})

    _, dof_ind, pval_ind = ci_test_pvalue(df_ind, c_multi, method="g_test")
    assert dof_ind > 0
    assert pval_ind > 0.01

    # Dependent Y = X2 (multi-col X=(X1, X2), and X2 _|_ Y | ())
    df_dep = df_ind.copy()
    df_dep["Y"] = df_dep["X2"]
    stat_dep, dof_dep, pval_dep = ci_test_pvalue(df_dep, c_multi, method="g_test")
    assert dof_dep > 0 and stat_dep > 50.0 and pval_dep < 1e-8
    c_x2_y = CISpec(name="x2_y", X=("X2",), Y=("Y",), Z=())
    _, _, pval_chi2 = ci_test_pvalue(df_dep, c_x2_y, method="chi2")
    assert pval_chi2 < 1e-8

    # Exact identity G = 2 * n * CMI_nats on full-support binary empty-Z table
    df_g = pd.DataFrame({
        "X1": [0] * 30 + [0] * 10 + [1] * 10 + [1] * 30,
        "Y":  [0] * 30 + [1] * 10 + [0] * 10 + [1] * 30,
    })
    c_g = CISpec(name="g", X=("X1",), Y=("Y",), Z=())
    g_stat, g_dof, _ = ci_test_pvalue(df_g, c_g, method="g_test")
    assert g_dof == 1
    assert math.isclose(
        g_stat,
        2.0 * len(df_g) * empirical_cmi(df_g, c_g),
        rel_tol=1e-10,
        abs_tol=1e-10,
    )

    # CMI floor asymptotic vs simulated on exact independent model
    p_ind = np.zeros(dom.shape, dtype=np.float64)
    p_ind[:] = 1.0 / float(dom.size())
    ind_model = ArrayModel(dom, p_ind)
    assert model_cmi(None, c_multi) is None
    assert math.isclose(model_cmi(ind_model, c_multi) or 0.0, 0.0, abs_tol=1e-12)

    asymp = cmi_floor_asymptotic(dom, c_multi, 1000)
    sim = cmi_floor_simulated(ind_model, dom, c_multi, 1000, n_sims=20, seed=5)
    assert 0.5 * asymp < sim < 2.0 * asymp

    ev = evaluate_constraints(
        [c_multi, c_empty_z],
        synth_df=df_dep,
        domain=dom,
        model=ind_model,
    )
    assert ev["max_table_cmi"] >= table_cmi(df_dep, c_empty_z, domain=dom) - 1e-12
    assert math.isclose(ev["max_model_cmi"], 0.0, abs_tol=1e-12)


def test_downstream_ml_and_degenerate_fallback() -> None:
    dom = Domain(["S", "A", "W", "Y"], [3, 4, 2, 2])
    spec = DatasetSpec(
        name="toy_ml",
        roles={"protected": ("S",), "outcome": ("Y",), "admissible": ("A",)},
        constraints=(CISpec(name="main", X=("S",), Y=("Y",), Z=("A",)),),
        ml={"inputs": ["S", "A", "W"], "label": "Y", "protected": "S"},
    )
    rng = np.random.default_rng(123)
    n_tr, n_te = 400, 200
    s_tr = rng.integers(0, 2, size=n_tr)  # category 2 absent in synthetic train!
    a_tr = rng.integers(0, 4, size=n_tr)
    w_tr = rng.integers(0, 2, size=n_tr)
    y_tr = ((a_tr >= 2) ^ (rng.random(n_tr) < 0.15)).astype(np.int64)
    tr = pd.DataFrame({"S": s_tr, "A": a_tr, "W": w_tr, "Y": y_tr})

    s_te = rng.integers(0, 3, size=n_te)
    a_te = rng.integers(0, 4, size=n_te)
    w_te = rng.integers(0, 2, size=n_te)
    y_te = ((a_te >= 2) ^ (rng.random(n_te) < 0.15)).astype(np.int64)
    te = pd.DataFrame({"S": s_te, "A": a_te, "W": w_te, "Y": y_te})

    res1 = evaluate_downstream(tr, te, dom, spec, classifiers=("lr", "xgb"), seed=0)
    res2 = evaluate_downstream(tr, te, dom, spec, classifiers=("lr", "xgb"), seed=0)
    for clf_name in ("lr", "xgb"):
        r1, r2 = res1[clf_name], res2[clf_name]
        assert not r1.degenerate_train_label
        assert r1.auc > 0.7 and r1.acc > 0.7
        assert 0.0 <= r1.dp_gap <= 1.0
        assert 0.0 <= r1.eo_gap <= 1.0
        assert math.isclose(r1.auc, r2.auc, abs_tol=1e-12)

    # Single-class synthetic label fallback
    tr_deg = tr.copy()
    tr_deg["Y"] = 0
    res_deg = evaluate_downstream(tr_deg, te, dom, spec, classifiers=("lr", "xgb"), seed=0)
    for clf_name in ("lr", "xgb"):
        assert res_deg[clf_name].degenerate_train_label
        assert res_deg[clf_name].auc == 0.5
        assert res_deg[clf_name].dp_gap == 0.0
        assert res_deg[clf_name].eo_gap == 0.0


def test_structure_metrics() -> None:
    dom = Domain(["A", "B", "C", "D"], [2, 2, 2, 2])
    df = pd.DataFrame({
        "A": [0, 0, 1, 1, 0, 1],
        "B": [0, 0, 1, 1, 0, 1],
        "C": [0, 1, 0, 1, 1, 0],
        "D": [0, 1, 0, 1, 0, 1],
    })
    s1 = {"scopes": [["A", "B", "C"], ["D"]], "edges": [["A", "B"], ["B", "C"]], "side": {"C": "L", "D": "R"}, "n_rejected_total": 3}
    s2 = {"edges": [["B", "A"], ["C", "D"]]}
    assert edges_from_structure(s2) == {("A", "B"), ("C", "D")}
    assert math.isclose(jaccard_edges([("A", "B"), ("B", "C")], [("B", "A"), ("C", "D")]), 1.0 / 3.0)
    assert math.isclose(jaccard_edges([], []), 1.0)
    mi_sum = tree_mi_sum(df, dom, [("A", "B"), ("B", "C")])
    assert mi_sum > 0.5
    summ = summarize_structure(s1, unconstrained_structure=s2, real_df=df, domain=dom)
    assert summ["n_rejected_total"] == 3
    assert summ["n_side_L"] == 1 and summ["n_side_R"] == 1
    assert math.isclose(summ["jaccard_vs_unconstrained"], 1.0 / 3.0)
    assert math.isclose(summ["mi_sum"], mi_sum)

    # 0-edge forest emits mi_sum = 0.0 instead of omitting the key
    s_empty = {"scopes": [["A"], ["B"], ["C"], ["D"]], "edges": []}
    summ_empty = summarize_structure(s_empty, real_df=df, domain=dom)
    assert summ_empty["n_edges"] == 0
    assert summ_empty["mi_sum"] == 0.0


def test_batch1_metric_base_eo_and_sparse_entropy_guards() -> None:
    """Verify base scaling in evaluate_constraints, empty-(Y,S) EO guard, and _sparse_entropy bounds."""
    from privci_j.metrics.theory import _sparse_entropy

    dom = Domain(["X", "Y", "Z"], [3, 2, 2])
    c = CISpec(name="c", X=("X",), Y=("Y",), Z=("Z",))
    rng = np.random.default_rng(5)
    df_c = pd.DataFrame(
        {
            "X": rng.integers(0, 3, size=200),
            "Y": rng.integers(0, 2, size=200),
            "Z": rng.integers(0, 2, size=200),
        }
    )
    ev_bits = evaluate_constraints([c], synth_df=df_c, domain=dom, base=2.0)
    assert math.isclose(
        ev_bits["per_constraint"]["c"]["cmi_floor"],
        cmi_floor_asymptotic(dom, c, len(df_c), base=2.0),
        rel_tol=1e-12,
    )
    assert math.isclose(
        ev_bits["per_constraint"]["c"]["cmi_floor"],
        cmi_floor_asymptotic(dom, c, len(df_c), base=math.e) / math.log(2.0),
        rel_tol=1e-12,
    )

    # Empty (Y=1, S=1) subgroup in test_df must yield finite EO gap without NaN
    dom_ml = Domain(["S", "A", "Y"], [2, 2, 2])
    spec_ml = DatasetSpec(
        name="empty_subgroup",
        roles={"protected": ("S",), "outcome": ("Y",), "admissible": ("A",)},
        constraints=(CISpec(name="main", X=("S",), Y=("Y",), Z=("A",)),),
        ml={"inputs": ["S", "A"], "label": "Y", "protected": "S"},
    )
    tr_df = pd.DataFrame(
        {
            "S": [0, 0, 1, 1] * 25,
            "A": [0, 1, 0, 1] * 25,
            "Y": [0, 1, 0, 1] * 25,
        }
    )
    # In test_df, subgroup (S=1, Y=1) is completely absent, while S=0 has both Y=0 and Y=1
    te_df = pd.DataFrame(
        {
            "S": [0] * 20 + [1] * 20,
            "A": [0, 1] * 20,
            "Y": ([0, 1] * 10) + ([0] * 20),
        }
    )
    ds_res = evaluate_downstream(tr_df, te_df, dom_ml, spec_ml, classifiers=("lr",), seed=0)
    assert math.isfinite(ds_res["lr"].eo_gap)
    assert 0.0 <= ds_res["lr"].eo_gap <= 1.0

    # _sparse_entropy handles arr.max() >= domain[col] without radix overflow/collision
    small_dom = Domain(["A", "B"], [2, 2])
    df_oob = pd.DataFrame({"A": [0, 0, 2, 2], "B": [0, 1, 0, 1]})
    h_oob = _sparse_entropy(df_oob, ["A", "B"], domain=small_dom)
    assert math.isclose(h_oob, math.log(4.0), rel_tol=1e-12)
