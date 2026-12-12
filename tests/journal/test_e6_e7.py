"""Tests for E6 (B1 statistical analysis & LaTeX) and B3 / E7 (data-quality scenarios)."""

from __future__ import annotations

import json
from pathlib import Path

from mbi import Domain
import numpy as np
import pandas as pd
import pytest
import yaml

from privci_j.benchmarks.data_quality import (
    B3_CORRUPTIONS,
    classify_severity,
    inject_default_imputation,
    inject_label_leakage,
    inject_selection_bias,
    load_b3_scenario,
)
from privci_j.benchmarks.real import resolve_privci_root
from privci_j.constraints import load_journal_config
from privci_j.experiments.common import CSV_COLUMNS, is_hard_structural, make_csv_row
from privci_j.experiments.e6 import (
    aggregate_e6_summary,
    compute_e6_wilcoxon,
    holm_bonferroni,
    paired_wilcoxon_test,
    run_e6,
)
from privci_j.experiments.e7 import E7_CSV_COLUMNS, run_e7
from privci_j.plots.plot_data_quality import generate_data_quality_plots
from privci_j.plots.plot_e6 import generate_e6_plots
from privci_j.run import main as run_cli_main


def test_holm_bonferroni_exact() -> None:
    p_vals = np.array([0.04, 0.01, 0.03, 0.50])
    adj = holm_bonferroni(p_vals)
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> monotonic max=0.09), 0.50 (*1=0.50)
    expected = np.array([0.09, 0.04, 0.09, 0.50])
    np.testing.assert_allclose(adj, expected, rtol=1e-12, atol=1e-12)
    assert holm_bonferroni([]).size == 0


def test_paired_wilcoxon_direction_ties_and_empty() -> None:
    a = np.array([0.10, 0.12, 0.11, 0.09, 0.13, 0.10])
    b = np.array([0.20, 0.22, 0.21, 0.19, 0.23, 0.20])
    res_low = paired_wilcoxon_test(a, b, direction="lower")
    assert res_low is not None
    assert res_low["wins"] == 6.0
    assert res_low["ties"] == 0.0
    assert res_low["losses"] == 0.0
    assert res_low["p_better"] < 0.05
    assert res_low["p_worse"] > 0.95
    assert res_low["r_rb"] == pytest.approx(1.0)

    res_high = paired_wilcoxon_test(a, b, direction="higher")
    assert res_high is not None
    assert res_high["losses"] == 6.0
    assert res_high["r_rb"] == pytest.approx(-1.0)

    # Exact all-zero and within-tol near-ties must use Pratt zero_method cleanly
    tied = paired_wilcoxon_test(np.ones(5), np.ones(5), direction="lower")
    assert tied is not None
    assert tied["ties"] == 5.0
    assert tied["p_better"] == 1.0
    assert tied["r_rb"] == 0.0

    a_near = np.array([0.10, 0.10 + 1e-13, 0.11, 0.09, 0.13, 0.10])
    b_near = np.array([0.20, 0.10, 0.21, 0.19, 0.23, 0.20])
    res_pratt = paired_wilcoxon_test(a_near, b_near, direction="lower", tie_tol=1e-12)
    assert res_pratt is not None
    assert res_pratt["ties"] == 1.0
    assert res_pratt["n_nonzero"] == 5.0
    assert res_pratt["wins"] == 5.0
    assert res_pratt["p_better"] < 0.05

    # < 2 pairs returns None (clean omission)
    assert paired_wilcoxon_test([0.1], [0.2], direction="lower") is None
    assert paired_wilcoxon_test([], [], direction="lower") is None


def _build_synthetic_e3_csv(path: Path) -> Path:
    rows = []
    datasets = ("adult", "compas")
    eps_list = (0.5, 5.0)
    folds = (1, 2)
    seeds = (0, 1, 2)
    methods = (
        ("privci_mst", "sep"),
        ("mst+repair", "optimal"),
        ("mst", "unconstrained"),
        ("privci_aim", "sep"),
        ("aim+repair", "optimal"),
        ("prefair_g", "prefair"),
        ("privcir", "soft"),
    )
    rng = np.random.default_rng(123)
    for ds_idx, ds in enumerate(datasets):
        for e_idx, eps in enumerate(eps_list):
            for fold in folds:
                for seed in seeds:
                    for m_idx, (method, variant) in enumerate(methods):
                        rid = f"e3_B1_{ds}_f{fold}_nf1_e{eps:g}_s{seed}_{method}_{variant}"
                        jitter = float(rng.normal(0.0, 0.005))
                        tvd_val = 0.05 + 0.015 * m_idx + 0.02 * (1 - e_idx) + 0.005 * ds_idx + jitter
                        auc_val = 0.80 - 0.01 * m_idx + 0.01 * e_idx + jitter
                        cmi_val = 1e-4 if is_hard_structural(method) or method.endswith("+repair") else 0.05
                        metric_vals = [
                            ("tvd_k", "2", max(0.001, tvd_val)),
                            ("tvd_to_opt", "2", max(0.001, tvd_val * 0.9)),
                            ("table_cmi", "main", max(1e-6, cmi_val + abs(jitter) * 0.01)),
                            ("auc", "lr", min(0.99, max(0.5, auc_val))),
                            ("eo_gap", "lr", max(0.001, 0.03 + 0.005 * m_idx)),
                            ("runtime_s", "total", 1.0 + 0.2 * m_idx),
                        ]
                        if not method.endswith("+repair"):
                            mod_cmi = 1e-12 if is_hard_structural(method) else 0.04
                            metric_vals.append(("model_cmi", "main", mod_cmi))
                        for m_name, m_key, val in metric_vals:
                            rows.append(
                                make_csv_row(
                                    experiment="e3",
                                    benchmark="B1",
                                    dataset=ds,
                                    constraint_set="main",
                                    method=method,
                                    variant=variant,
                                    eps=eps,
                                    delta=1e-9,
                                    rho=0.1,
                                    n_frac=1.0,
                                    n_train=1000,
                                    seed=seed,
                                    fold=fold,
                                    metric=m_name,
                                    metric_key=m_key,
                                    value=val,
                                    run_id=rid,
                                )
                            )
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(path, index=False)
    return path


def test_e6_end_to_end_synthetic_and_plots(tmp_path: Path) -> None:
    e3_csv = _build_synthetic_e3_csv(tmp_path / "e3.csv")
    cfg = {"e6": {"n_frac": 1.0, "alpha": 0.05}}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_dir = tmp_path / "out"
    wil_path = run_e6(cfg_path, out_dir=out_dir, e3_csv=e3_csv)
    assert wil_path.is_file()

    sum_df = pd.read_csv(out_dir / "e6_summary.csv", encoding="utf-8")
    wil_df = pd.read_csv(out_dir / "e6_wilcoxon.csv", encoding="utf-8")
    pe_wil_df = pd.read_csv(out_dir / "e6_wilcoxon_per_eps.csv", encoding="utf-8")
    wtl_df = pd.read_csv(out_dir / "e6_win_tie_loss.csv", encoding="utf-8")

    assert not sum_df.empty and not sum_df.isna().any().any()
    assert {"n_folds", "fold_mean", "fold_std", "fold_ci95", "fold_mean_ci95_str"}.issubset(
        sum_df.columns
    )
    assert (sum_df["n_folds"] == 2).all()
    assert not wil_df.empty and not wil_df.isna().any().any()
    assert not pe_wil_df.empty and not pe_wil_df.isna().any().any()
    assert set(pe_wil_df["eps"].unique()) == {0.5, 5.0}
    assert not wtl_df.empty and not wtl_df.isna().any().any()

    assert set(wil_df["granularity"].unique()) == {
        "unit",
        "per_dataset_unit",
        "fold_agg",
        "cell_agg",
    }
    # 2 datasets * 2 eps * 2 folds = 8 fold_agg pairs; 2*2*2*3 = 24 unit pairs
    fold_rows = wil_df[wil_df["granularity"] == "fold_agg"]
    assert (fold_rows["n_pairs"] == 8).all()
    unit_rows = wil_df[wil_df["granularity"] == "unit"]
    assert (unit_rows["n_pairs"] == 24).all()

    # Repair methods have no model_cmi -> those comparisons must be cleanly omitted, not NaN
    assert wil_df[
        (wil_df["metric"] == "model_cmi")
        & (wil_df["method_b"].str.endswith("+repair"))
    ].empty

    # Verify LaTeX tables exported
    for tex_name in (
        "e6_main_results.tex",
        "e6_main_results_fold_ci.tex",
        "e6_wilcoxon_tests.tex",
        "e6_per_dataset_wilcoxon.tex",
        "e6_per_eps_wilcoxon.tex",
    ):
        tex_p = out_dir / "tables" / tex_name
        assert tex_p.is_file() and tex_p.stat().st_size > 100

    # Verify E6 plots generated (PDF + PNG)
    plot_paths = generate_e6_plots(out_dir)
    assert len(plot_paths) >= 4
    for p in plot_paths:
        assert p.is_file() and p.stat().st_size > 0


def test_e6_runs_on_existing_journal_e3_csv_if_present(tmp_path: Path) -> None:
    privci_root = resolve_privci_root()
    e3_csv = privci_root / "results" / "journal" / "e3.csv"
    if not e3_csv.is_file():
        pytest.skip("results/journal/e3.csv not present.")

    out_dir = tmp_path / "e6_from_real"
    run_cli_main(
        [
            "--experiment",
            "e6",
            "--config",
            str(privci_root / "config" / "journal" / "fast.yaml"),
            "--out-dir",
            str(out_dir),
            "--e3-csv",
            str(e3_csv),
        ]
    )
    wil_df = pd.read_csv(out_dir / "e6_wilcoxon.csv")
    sum_df = pd.read_csv(out_dir / "e6_summary.csv")
    assert not wil_df.empty and not wil_df.isna().any().any()
    assert not sum_df.empty and not sum_df.isna().any().any()
    assert "privci_aim" in set(sum_df["method"])
    assert "privci_privbayes" in set(sum_df["method"])


def test_b3_corruptions_strict_domain_and_monotonic_cmi() -> None:
    dom = Domain(["A", "B", "Z"], [2, 2, 3])
    rng = np.random.default_rng(7)
    n = 1500
    df = pd.DataFrame(
        {
            "A": rng.integers(0, 2, size=n, dtype=np.int64),
            "B": rng.integers(0, 2, size=n, dtype=np.int64),
            "Z": rng.integers(0, 3, size=n, dtype=np.int64),
        }
    )

    for corr, fn in (
        ("label_leakage", inject_label_leakage),
        ("default_imputation", inject_default_imputation),
        ("selection_bias", inject_selection_bias),
    ):
        corrupted = fn(df, dom, "A", "B", 0.5, rng=np.random.default_rng(11))
        assert not corrupted.isna().any().any()
        for col in dom.attrs:
            assert pd.api.types.is_integer_dtype(corrupted[col].dtype)
            assert int(corrupted[col].min()) >= 0
            assert int(corrupted[col].max()) < int(dom[col])

    assert classify_severity("label_leakage", 0.3) == "med"
    assert classify_severity("default_imputation", 0.5) == "med"
    assert classify_severity("selection_bias", 0.8) == "high"

    privci_root = resolve_privci_root()
    if not (privci_root / "data" / "adult" / "adult-1-train.csv").is_file():
        pytest.skip("Missing preprocessed Adult data.")
    cfg = load_journal_config(privci_root / "config" / "journal" / "base.yaml")
    for ds_name in ("adult", "law"):
        if not (privci_root / "data" / ds_name / f"{ds_name}-1-train.csv").is_file():
            continue
        for corr, strengths in (
            ("label_leakage", (0.1, 0.3, 0.5)),
            ("default_imputation", (0.2, 0.5, 0.8)),
            ("selection_bias", (0.2, 0.5, 0.8)),
        ):
            cmis = []
            for q in strengths:
                sc1 = load_b3_scenario(
                    cfg,
                    ds_name,
                    1,
                    corr,
                    q,
                    seed=0,
                    repo_root=privci_root,
                    strict_domain=True,
                    configured_levels=strengths,
                )
                sc2 = load_b3_scenario(
                    cfg,
                    ds_name,
                    1,
                    corr,
                    q,
                    seed=0,
                    repo_root=privci_root,
                    strict_domain=True,
                    configured_levels=strengths,
                )
                assert sc1.corrupt_train.df.equals(sc2.corrupt_train.df)
                if ds_name == "law" or corr != "selection_bias" or q >= 0.5:
                    assert sc1.corrupt_cmi > sc1.clean_cmi
                cmis.append(sc1.corrupt_cmi)
            assert cmis[0] < cmis[1] < cmis[2], (
                f"Expected monotonic CMI for {ds_name}/{corr}, got {cmis}"
            )


def test_e7_end_to_end_cli_shared_fits_and_plots(tmp_path: Path) -> None:
    privci_root = resolve_privci_root()
    if not (privci_root / "data" / "adult" / "adult-1-train.csv").is_file():
        pytest.skip("Missing preprocessed Adult data.")

    adult_dir = str((privci_root / "data" / "adult").resolve())
    cfg = {
        "datasets": {
            "adult": {
                "data_dir": adult_dir,
                "roles": {
                    "outcome": ["income"],
                    "protected": ["gender"],
                    "admissible": ["occupation", "educational-num", "hours-per-week"],
                },
                "constraints": [
                    {
                        "name": "main",
                        "X": ["gender"],
                        "Y": ["income"],
                        "Z": ["occupation", "educational-num", "hours-per-week"],
                    }
                ],
                "ml": {
                    "inputs": [
                        "gender",
                        "occupation",
                        "educational-num",
                        "hours-per-week",
                        "marital-status",
                        "age",
                    ],
                    "label": "income",
                    "protected": "gender",
                },
            }
        },
        "e7": {
            "methods": [
                "privci_mst",
                "mst+repair",
                "mst",
                "privci_aim",
                "aim+repair",
                "privci_privbayes",
                "privbayes+repair",
                "prefair_g",
                "privcir",
            ],
            "datasets": ["adult"],
            "corruptions": ["label_leakage", "selection_bias"],
            "strengths_by_corruption": {
                "label_leakage": [0.3],
                "selection_bias": [0.5],
            },
            "folds": [1],
            "eps": [1.0],
            "delta": 1.0e-9,
            "seeds": [0],
            "classifiers": ["lr"],
            "track_memory": False,
            "aim": {"degree": 2, "rounds": 8, "max_iters": 30, "max_model_size": 10.0},
            "mst": {"md_iters_select": 60, "md_iters_final": 120},
            "privbayes": {"degree": 2, "noise_mechanism": "gaussian"},
            "privcir": {
                "md_iters_select": 60,
                "pmd_iters": 80,
                "cmi_ratio": 0.1,
                "degree": 250,
                "lambda_max": 1.0,
            },
        },
    }
    cfg_path = tmp_path / "e7_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_dir = tmp_path / "results_e7"

    run_cli_main(
        [
            "--experiment",
            "e7",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    e7_csv = out_dir / "e7.csv"
    assert e7_csv.is_file()
    df = pd.read_csv(e7_csv)
    assert tuple(df.columns) == E7_CSV_COLUMNS
    assert not df.isna().any().any()

    # Check structural methods satisfy model_cmi <= 1e-8 and repair methods omit model_cmi
    for method in ("privci_mst", "privci_aim", "privci_privbayes", "prefair_g"):
        m_cmi = df[(df["method"] == method) & (df["metric"] == "model_cmi")]["value"]
        assert not m_cmi.empty
        assert (m_cmi <= 1e-8).all()
    for rep_m in ("mst+repair", "aim+repair", "privbayes+repair"):
        assert df[(df["method"] == rep_m) & (df["metric"] == "model_cmi")].empty
        assert not df[(df["method"] == rep_m) & (df["metric"] == "repair_fallback_rate")].empty

    # Budget invariant check
    for _, row in df[df["metric"] == "rho_spent"].iterrows():
        assert float(row["value"]) <= float(row["rho"]) + 1e-12

    # Reference baselines & clean-test metrics
    assert "clean_real" in set(df["method"])
    assert "corrupt_real" in set(df["method"])
    assert not df[df["metric"] == "tvd_to_clean"].empty
    assert not df[df["metric"] == "auc"].empty

    # Verify cache skip on second run without --overwrite
    mtime_before = e7_csv.stat().st_mtime_ns
    out_csv2 = run_e7(cfg_path, out_dir=out_dir)
    assert out_csv2 == e7_csv
    assert e7_csv.stat().st_mtime_ns == mtime_before

    # Verify E7 plots (PDF + PNG)
    plot_paths = generate_data_quality_plots(out_dir)
    assert len(plot_paths) >= 6
    for p in plot_paths:
        assert p.is_file() and p.stat().st_size > 0


def test_load_b3_scenario_aligns_ml_spec_with_ab(tmp_path: Path) -> None:
    """load_b3_scenario always sets ml.protected=attr_a, ml.label=attr_b, and excludes attr_b from inputs."""
    ds_dir = tmp_path / "toy_b3"
    ds_dir.mkdir()
    (ds_dir / "domain.json").write_text(
        json.dumps({"A1": 2, "A2": 2, "B": 2, "Z": 3}), encoding="utf-8"
    )
    rng = np.random.default_rng(19)
    for split in ("train", "test"):
        pd.DataFrame(
            {
                "A1": rng.integers(0, 2, size=80),
                "A2": rng.integers(0, 2, size=80),
                "B": rng.integers(0, 2, size=80),
                "Z": rng.integers(0, 3, size=80),
            }
        ).to_csv(ds_dir / f"toy_b3-1-{split}.csv", index=False)

    cfg_toy = {
        "datasets": {
            "toy_b3": {
                "data_dir": str(ds_dir),
                "roles": {"protected": ["A1"], "outcome": ["B"], "admissible": ["Z"]},
                "constraints": [{"name": "main", "X": ["A1"], "Y": ["B"], "Z": ["Z"]}],
                "ml": {"inputs": ["A1", "A2", "Z"], "label": "B", "protected": "A1"},
            }
        }
    }
    sc = load_b3_scenario(
        cfg_toy,
        "toy_b3",
        1,
        "label_leakage",
        0.3,
        seed=0,
        repo_root=tmp_path,
        attr_override={"A": "A2", "B": "B", "Z": ["Z"]},
    )
    assert sc.spec.ml["protected"] == "A2"
    assert sc.spec.ml["label"] == "B"
    assert "B" not in sc.spec.ml["inputs"]
    assert set(sc.spec.ml["inputs"]) == {"A1", "A2", "Z"}

    privci_root = resolve_privci_root()
    if (privci_root / "data" / "law" / "law-1-train.csv").is_file():
        base_cfg = load_journal_config(privci_root / "config" / "journal" / "base.yaml")
        law_sc = load_b3_scenario(
            base_cfg,
            "law",
            1,
            "label_leakage",
            0.3,
            seed=0,
            repo_root=privci_root,
        )
        assert law_sc.spec.ml["protected"] == law_sc.attr_a == "male"
        assert law_sc.spec.ml["label"] == law_sc.attr_b == "pass_bar"
        assert "pass_bar" not in law_sc.spec.ml["inputs"]
        assert "male" in law_sc.spec.ml["inputs"]
