"""Unit and end-to-end integration tests for E1 (benchmarks/real, theory, runner, plots)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from mbi import Dataset, Domain
import numpy as np
import pandas as pd
import pytest

from privci_j.benchmarks.real import load_real_fold, resolve_privci_root
from privci_j.constraints import CISpec, load_journal_config
from privci_j.experiments.e1 import E1_CSV_COLUMNS, run_e1
from privci_j.methods.references import ChowLiu
from privci_j.metrics.theory import (
    BestSplit,
    bestsplit_permutation_null,
    bestsplit_waterfall,
    structural_cost,
    tree_structural_cost,
)
from privci_j.models import empirical_marginal, kl_divergence
from privci_j.plots.plot_price import main as plot_price_main
from privci_j.run import main as run_cli_main


def test_real_loader_fast_datasets_and_missing_fold_error(tmp_path: Path) -> None:
    """Load adult/compas fold 1, check deterministic subsampling, missing errors, and Dutch domain."""
    privci_root = resolve_privci_root()
    cfg = load_journal_config(privci_root / "config" / "journal" / "fast.yaml")

    for ds_name in ("adult", "compas"):
        fold1 = load_real_fold(cfg, ds_name, fold=1, repo_root=privci_root)
        assert fold1.dataset == ds_name
        assert fold1.fold == 1
        assert fold1.domain_adjustments == {}
        assert len(fold1.train.df) > 0
        assert len(fold1.test.df) > 0
        assert list(fold1.train.df.columns) == list(fold1.domain.attrs)

        sub_a = load_real_fold(cfg, ds_name, fold=1, n_frac=0.5, seed=7, repo_root=privci_root)
        sub_b = load_real_fold(cfg, ds_name, fold=1, n_frac=0.5, seed=7, repo_root=privci_root)
        assert sub_a.domain == fold1.domain
        assert len(sub_a.train.df) == max(1, int(round(len(fold1.train.df) * 0.5)))
        pd.testing.assert_frame_equal(sub_a.train.df, sub_b.train.df)

    # Missing preprocessed files fail loudly without falling back to legacy config.
    bad_cfg = {
        "datasets": {
            "adult": {
                "data_dir": str(tmp_path / "missing_adult"),
                "roles": cfg["datasets"]["adult"]["roles"],
                "constraints": cfg["datasets"]["adult"]["constraints"],
            }
        }
    }
    with pytest.raises(FileNotFoundError, match="privci\\.preprocess"):
        load_real_fold(bad_cfg, "adult", fold=1, repo_root=privci_root)

    # Missing fold CSV inside an existing dataset dir also fails loudly.
    partial_dir = tmp_path / "partial_compas"
    partial_dir.mkdir()
    (partial_dir / "domain.json").write_text('{"race": 4, "is_recid": 2}', encoding="utf-8")
    partial_cfg = {
        "datasets": {
            "compas": {
                "data_dir": str(partial_dir),
                "roles": cfg["datasets"]["compas"]["roles"],
                "constraints": cfg["datasets"]["compas"]["constraints"],
            }
        }
    }
    with pytest.raises(FileNotFoundError, match="compas-1-train\\.csv"):
        load_real_fold(partial_cfg, "compas", fold=1, repo_root=privci_root)

    # All 5 B1 datasets load cleanly under default strict_domain=True;
    # Dutch reconciles public column_mappings.json (4->6, 3->6) uniformly across n_frac.
    base_cfg = load_journal_config(privci_root / "config" / "journal" / "base.yaml")
    for ds_name in ("adult", "compas", "german", "law"):
        fd = load_real_fold(base_cfg, ds_name, fold=1, repo_root=privci_root)
        assert fd.dataset == ds_name
        assert fd.domain_adjustments == {}

    with pytest.warns(UserWarning, match="column_mappings\\.json"):
        dutch_full = load_real_fold(base_cfg, "dutch", fold=1, repo_root=privci_root)
    with pytest.warns(UserWarning, match="column_mappings\\.json"):
        dutch_sub = load_real_fold(
            base_cfg, "dutch", fold=1, n_frac=0.2, seed=3, repo_root=privci_root
        )
    assert dutch_full.domain == dutch_sub.domain
    assert dutch_full.domain["cur_eco_activity"] == 6
    assert dutch_full.domain["household_position"] == 6
    assert dutch_full.domain_adjustments == {
        "cur_eco_activity": (4, 6),
        "household_position": (3, 6),
    }

    # Private out-of-range values exceeding public domain/column_mappings fail under default strict_domain=True
    strict_dir = tmp_path / "strict_fail"
    strict_dir.mkdir()
    (strict_dir / "domain.json").write_text('{"race": 2, "is_recid": 2}', encoding="utf-8")
    pd.DataFrame({"race": [0, 3], "is_recid": [0, 1]}).to_csv(
        strict_dir / "compas-1-train.csv", index=False
    )
    pd.DataFrame({"race": [0, 1], "is_recid": [0, 1]}).to_csv(
        strict_dir / "compas-1-test.csv", index=False
    )
    strict_cfg = {
        "datasets": {
            "compas": {
                "data_dir": str(strict_dir),
                "roles": cfg["datasets"]["compas"]["roles"],
                "constraints": cfg["datasets"]["compas"]["constraints"],
            }
        }
    }
    with pytest.raises(ValueError, match="strict_domain=True"):
        load_real_fold(strict_cfg, "compas", fold=1, repo_root=privci_root)
    with pytest.warns(UserWarning, match="falling back to 4"):
        relaxed = load_real_fold(
            strict_cfg, "compas", fold=1, repo_root=privci_root, strict_domain=False
        )
    assert relaxed.domain["race"] == 4


def test_tree_structural_cost_matches_pgm_and_scales() -> None:
    """Verify tree_structural_cost matches exact tree KL, clamps FP noise, and scales >1e6."""
    rng = np.random.default_rng(17)
    n = 1200
    z = rng.integers(0, 2, size=n)
    x = np.where(rng.random(n) < 0.75, z, 1 - z)
    w = np.where(rng.random(n) < 0.85, x, 1 - x)
    y = np.where(rng.random(n) < 0.80, w, z)
    df = pd.DataFrame({"X": x, "Y": y, "Z": z, "W": w})
    dom = Domain(["X", "Y", "Z", "W"], [2, 2, 2, 2])

    cl = ChowLiu().fit(Dataset(df, dom), dom, [], rho=0.0, seed=0)
    edges = [tuple(e) for e in cl.structure["edges"]]

    p_real = empirical_marginal(df, dom, dom.attrs)
    kl_exact_tree = kl_divergence(p_real, cl.model.marginal(dom.attrs))
    kl_closed = tree_structural_cost(df, dom, edges)
    kl_dispatch = structural_cost(df, dom, cl.structure["scopes"])

    assert math.isclose(kl_closed, kl_exact_tree, rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(kl_dispatch, kl_exact_tree, rel_tol=1e-10, abs_tol=1e-10)

    # Exact chain X - W - Y has zero structural cost on a Markov chain X -> W -> Y -> Z?
    # Even simpler: 2-column table with edge (A, B) has exact KL == 0.0 (clamped if -1e-16).
    df2 = pd.DataFrame({"A": [0, 0, 1, 1, 0, 1], "B": [0, 1, 0, 1, 0, 1]})
    dom2 = Domain(["A", "B"], [2, 2])
    assert tree_structural_cost(df2, dom2, [("A", "B")]) == 0.0

    # Cycles must be rejected.
    with pytest.raises(ValueError, match="cycle"):
        tree_structural_cost(df, dom, [("X", "Y"), ("Y", "W"), ("W", "X")])

    # Large domain > 1,000,000 cells works via forest fast-path without OOM/error.
    n_big = 200
    big_cols = {f"C{i}": rng.integers(0, 10, size=n_big) for i in range(7)}  # 10^7 cells
    big_df = pd.DataFrame(big_cols)
    big_dom = Domain(list(big_cols.keys()), [10] * 7)
    big_edges = [(f"C{i}", f"C{i+1}") for i in range(6)]
    sc_big = structural_cost(big_df, big_dom, [(c,) for c in big_dom.attrs] + big_edges)
    assert math.isfinite(sc_big) and sc_big >= 0.0


def test_bestsplit_waterfall_telescopes_and_tiebreaks() -> None:
    """Verify waterfall increments are >= 0, sum to price, and tie-break lexicographically."""
    rng = np.random.default_rng(101)
    n = 2000
    z = rng.integers(0, 2, size=n)
    x = np.where(rng.random(n) < 0.7, z, 1 - z)
    w = np.where(rng.random(n) < 0.9, x, 1 - x)
    y = np.where(rng.random(n) < 0.85, w, z)
    u = np.where(rng.random(n) < 0.8, x, rng.integers(0, 2, size=n))  # one-sided
    df = pd.DataFrame({"X": x, "Y": y, "Z": z, "W": w, "U": u})
    dom = Domain(["X", "Y", "Z", "W", "U"], [2, 2, 2, 2, 2])
    c = CISpec(name="main", X=["X"], Y=["Y"], Z=["Z"])

    bs = BestSplit().fit(df, dom, c)
    wf = bestsplit_waterfall(df, dom, bs)

    assert set(wf.keys()) == {"W", "U"}
    assert all(v >= 0.0 for v in wf.values())
    assert wf["W"] > 0.05
    assert wf["U"] < 0.01
    assert math.isclose(
        bs.repair_cost + sum(wf.values()),
        bs.bestsplit_cost,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # Identical symmetric columns W_b and W_a must tie-break lexicographically: W_a before W_b.
    df_tie = pd.DataFrame({"X": x, "Y": y, "Z": z, "W_b": w, "W_a": w})
    dom_tie = Domain(["X", "Y", "Z", "W_b", "W_a"], [2, 2, 2, 2, 2])
    bs_tie = BestSplit().fit(df_tie, dom_tie, c)
    wf_tie = bestsplit_waterfall(df_tie, dom_tie, bs_tie)
    assert list(wf_tie.keys()) == ["W_a", "W_b"]
    assert math.isclose(
        bs_tie.repair_cost + sum(wf_tie.values()),
        bs_tie.bestsplit_cost,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # 0 free attributes edge case
    df_nofree = df[["X", "Y", "Z"]]
    dom_nofree = Domain(["X", "Y", "Z"], [2, 2, 2])
    bs_nofree = BestSplit().fit(df_nofree, dom_nofree, c)
    assert bestsplit_waterfall(df_nofree, dom_nofree, bs_nofree) == {}


def test_e1_end_to_end_fast_yaml(tmp_path: Path) -> None:
    """Run E1 CLI end-to-end on fast.yaml into tmp_path and verify CSV, JSONs, cache, and plots."""
    privci_root = resolve_privci_root()
    fast_cfg = privci_root / "config" / "journal" / "fast.yaml"

    run_cli_main(
        [
            "--experiment",
            "e1",
            "--config",
            str(fast_cfg),
            "--out-dir",
            str(tmp_path),
        ]
    )

    csv_path = tmp_path / "e1.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)

    assert tuple(df.columns) == E1_CSV_COLUMNS
    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    assert np.all(np.isinf(df["eps"].to_numpy(dtype=np.float64)))
    assert np.all(np.isinf(df["rho"].to_numpy(dtype=np.float64)))
    assert np.all(df["delta"].to_numpy(dtype=np.float64) == 0.0)
    assert np.all(df["seed"].to_numpy(dtype=np.int64) == 0)
    assert np.all(np.isfinite(df["value"].to_numpy(dtype=np.float64)))

    assert set(df["dataset"]) == {"adult", "compas"}
    assert set(df["method"]) == {"best_split", "chow_liu", "chow_liu_ci"}

    for ds_name in ("adult", "compas"):
        sub_bs = df[(df["dataset"] == ds_name) & (df["method"] == "best_split")]
        repair_cost = float(sub_bs[sub_bs["metric"] == "repair_cost"]["value"].iloc[0])
        bestsplit_cost = float(sub_bs[sub_bs["metric"] == "bestsplit_cost"]["value"].iloc[0])
        price = float(sub_bs[sub_bs["metric"] == "price"]["value"].iloc[0])
        wf_sum = float(sub_bs[sub_bs["metric"] == "waterfall_delta"]["value"].sum())

        assert bestsplit_cost >= repair_cost - 1e-12
        assert price >= 0.0
        assert math.isclose(bestsplit_cost - repair_cost, price, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(repair_cost + wf_sum, bestsplit_cost, rel_tol=1e-10, abs_tol=1e-10)

        sub_cl = df[(df["dataset"] == ds_name) & (df["method"] == "chow_liu")]
        sub_ci = df[(df["dataset"] == ds_name) & (df["method"] == "chow_liu_ci")]
        mi_cl = float(sub_cl[sub_cl["metric"] == "mi_sum"]["value"].iloc[0])
        mi_ci = float(sub_ci[sub_ci["metric"] == "mi_sum"]["value"].iloc[0])
        sc_cl = float(sub_cl[sub_cl["metric"] == "structural_cost"]["value"].iloc[0])
        sc_ci = float(sub_ci[sub_ci["metric"] == "structural_cost"]["value"].iloc[0])
        cmi_ci = float(sub_ci[sub_ci["metric"] == "model_cmi"]["value"].iloc[0])

        assert mi_ci <= mi_cl + 1e-12
        assert cmi_ci <= 1e-8
        assert sc_ci >= sc_cl - 1e-9

    # Structure JSON verification
    required_json_keys = {
        "run_id",
        "experiment",
        "benchmark",
        "dataset",
        "constraint_set",
        "constraints",
        "method",
        "variant",
        "fold",
        "n_frac",
        "n_train",
        "seed",
        "eps",
        "delta",
        "rho",
        "scopes",
        "edges",
        "dag_parents",
        "side",
        "side_assignments",
        "n_rejected_per_round",
        "n_rejected_total",
        "ledger",
        "timings",
        "metrics_summary",
        "config_hash",
        "git_commit",
    }
    run_ids = sorted(df["run_id"].astype(str).unique())
    assert len(run_ids) == 6
    for rid in run_ids:
        jpath = tmp_path / "structures" / f"{rid}.json"
        assert jpath.is_file()
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        assert required_json_keys.issubset(payload.keys())
        assert payload["eps"] is None
        assert payload["rho"] is None
        assert payload["delta"] == 0.0
        assert payload["ledger"]["spent"] == 0.0
        assert payload["config_hash"]
        assert payload["git_commit"]

    # Cache hit idempotency
    n_rows_initial = len(df)
    run_e1(fast_cfg, out_dir=tmp_path)
    df_cached = pd.read_csv(csv_path)
    assert len(df_cached) == n_rows_initial

    # Subset overwrite preserves unrelated rows (compas) without duplicating adult
    run_e1(fast_cfg, out_dir=tmp_path, datasets=["adult"], overwrite=True)
    df_subset = pd.read_csv(csv_path)
    assert len(df_subset) == n_rows_initial
    assert set(df_subset["dataset"]) == {"adult", "compas"}

    # Generate plots
    plot_price_main(["--results-dir", str(tmp_path)])
    fig_dir = tmp_path / "figures" / "price"
    for stem in ("price_waterfall_adult", "price_waterfall_compas", "price_summary"):
        for ext in ("pdf", "png"):
            fp = fig_dir / f"{stem}.{ext}"
            assert fp.is_file() and fp.stat().st_size > 0
    assert {"bestsplit_null", "price_debiased"}.issubset(set(df["metric"]))


def test_bestsplit_permutation_null_properties() -> None:
    """Permutation null isolates finite-sample bias on independent data while preserving strong proxy price."""
    rng = np.random.default_rng(123)
    n = 600
    z = rng.integers(0, 2, size=n)
    x = rng.integers(0, 2, size=n)
    y = rng.integers(0, 2, size=n)
    w_indep = rng.integers(0, 4, size=n)
    df_ind = pd.DataFrame({"X": x, "Y": y, "Z": z, "W": w_indep})
    dom_ind = Domain(["X", "Y", "Z", "W"], [2, 2, 2, 4])
    c = CISpec(name="main", X=["X"], Y=["Y"], Z=["Z"])
    bs_ind = BestSplit().fit(df_ind, dom_ind, c)
    n1 = bestsplit_permutation_null(df_ind, dom_ind, bs_ind, n_perms=20, seed=0)
    n2 = bestsplit_permutation_null(df_ind, dom_ind, bs_ind, n_perms=20, seed=0)
    assert n1 == n2
    assert n1["price_debiased"] <= bs_ind.price + 1e-12
    assert n1["price_debiased"] < 0.02

    w_proxy = np.where(rng.random(n) < 0.9, x, 1 - x)
    y_proxy = np.where(rng.random(n) < 0.9, w_proxy, 1 - w_proxy)
    df_prx = pd.DataFrame({"X": x, "Y": y_proxy, "Z": z, "W": w_proxy})
    dom_prx = Domain(["X", "Y", "Z", "W"], [2, 2, 2, 2])
    bs_prx = BestSplit().fit(df_prx, dom_prx, c)
    n_prx = bestsplit_permutation_null(df_prx, dom_prx, bs_prx, n_perms=20, seed=0)
    assert n_prx["price_debiased"] > 0.05
