"""End-to-end integration tests for E5 (B2 Multi-CI), E9 (B5 Scalability), CLI, and plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from privci_j.benchmarks.real import resolve_privci_root
from privci_j.experiments.common import is_hard_structural
from privci_j.experiments.e5 import E5_CSV_COLUMNS, run_e5
from privci_j.experiments.e9 import E9_CSV_COLUMNS, MICROBENCH_COLUMNS, run_e9
from privci_j.plots.plot_multi_ci import main as plot_multi_ci_main
from privci_j.plots.plot_runtime import main as plot_runtime_main
from privci_j.run import main as run_cli_main


def test_e5_end_to_end_cli_shared_fits_conflict_and_plots(tmp_path: Path) -> None:
    """Run E5 CLI on COMPAS + b2_syn, verifying skip logic, shared fits, multi-CI <= 1e-8, conflict telemetry, and plots."""
    privci_root = resolve_privci_root()
    if not (privci_root / "data" / "compas" / "compas-1-train.csv").is_file():
        pytest.skip("Missing preprocessed COMPAS data.")

    compas_dir = str((privci_root / "data" / "compas").resolve())
    cfg = {
        "datasets": {
            "compas": {
                "data_dir": compas_dir,
                "roles": {
                    "outcome": ["is_recid"],
                    "protected": ["race"],
                    "admissible": [],
                },
                "constraints": [
                    {"name": "main", "X": ["race"], "Y": ["is_recid"], "Z": []}
                ],
                "ml": {
                    "inputs": ["race", "c_charge_degree", "age_cat", "priors_count"],
                    "label": "is_recid",
                    "protected": "race",
                },
            }
        },
        "e5": {
            "methods": [
                "privci_mst",
                "mst+repair",
                "mst+repair_c3",
                "mst+decouple",
                "mst",
                "privci_aim",
                "aim+repair",
                "privci_privbayes",
                "privbayes+repair_c3",
                "prefair_g",
                "privcir",
            ],
            "datasets": ["compas", "b2_syn"],
            "folds": [1],
            "n_constraints": [1, 2, 5],
            "eps": [1.0],
            "delta": 1.0e-9,
            "seeds": [0],
            "classifiers": ["lr"],
            "b2_syn": {
                "n": 800,
                "n_test": 200,
                "k": 2,
                "n_protected": 5,
                "proxy_strength": 0.80,
                "corr_strength": 0.80,
            },
            "track_memory": False,
            "aim": {"degree": 2, "rounds": 12, "max_iters": 40, "max_model_size": 10.0},
            "mst": {"md_iters_select": 80, "md_iters_final": 150},
            "privbayes": {"degree": 2, "noise_mechanism": "gaussian"},
            "privcir": {"md_iters_select": 80, "pmd_iters": 150, "lambda_max": 1.0},
        },
        "output_dir": "results/journal",
    }
    cfg_path = tmp_path / "e5_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / "e5_out"

    with pytest.warns(UserWarning, match="Skipping privcir"):
        run_cli_main(
            [
                "--experiment",
                "e5",
                "--config",
                str(cfg_path),
                "--out-dir",
                str(out_dir),
            ]
        )

    csv_path = out_dir / "e5.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)
    assert tuple(df.columns) == E5_CSV_COLUMNS
    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    assert np.all(np.isfinite(df["value"].to_numpy(dtype=np.float64)))

    # COMPAS caps at 4 constraints -> k5 cleanly skipped; b2_syn has k1, k2, k5
    assert set(df[df["dataset"] == "compas"]["constraint_set"]) == {"k1", "k2"}
    assert set(df[df["dataset"] == "b2_syn"]["constraint_set"]) == {"k1", "k2", "k5"}

    # PrivCIR runs at k1 and is skipped at k2/k5
    assert set(df[df["method"] == "privcir"]["constraint_set"]) == {"k1"}

    # Bounded-DP budget invariant
    spent = df[df["metric"] == "rho_spent"]
    assert np.all(
        spent["value"].to_numpy(dtype=np.float64)
        <= spent["rho"].to_numpy(dtype=np.float64) + 1e-12
    )

    # Hard structural methods guarantee max_model_cmi <= 1e-8 across ALL constraints
    for m in ("privci_mst", "privci_aim", "privci_privbayes", "prefair_g"):
        cmi_rows = df[(df["method"] == m) & (df["metric"] == "max_model_cmi")]
        assert not cmi_rows.empty
        assert np.all(cmi_rows["value"].to_numpy(dtype=np.float64) <= 1e-8)

    # Repair methods omit model_cmi and emit per-cycle residual CMI telemetry
    for m in ("mst+repair", "mst+repair_c3", "mst+decouple", "aim+repair", "privbayes+repair_c3"):
        assert df[(df["method"] == m) & (df["metric"] == "model_cmi")].empty
        assert not df[(df["method"] == m) & (df["metric"] == "repair_cycle_max_cmi")].empty
        assert not df[(df["method"] == m) & (df["metric"] == "repair_cycle_cmi")].empty

    c3_cycles = df[
        (df["method"] == "mst+repair_c3")
        & (df["dataset"] == "b2_syn")
        & (df["constraint_set"] == "k5")
        & (df["metric"] == "repair_cycle_max_cmi")
    ]
    assert set(c3_cycles["metric_key"]) == {"cycle_1", "cycle_2", "cycle_3"}

    # Downstream LR AUC evaluated uniformly on both real compas and b2_syn
    for ds_name in ("compas", "b2_syn"):
        auc_rows = df[
            (df["dataset"] == ds_name)
            & (df["metric"] == "auc")
            & (df["metric_key"] == "lr")
        ]
        assert not auc_rows.empty

    # Cache hit idempotency
    n_initial = len(df)
    run_e5(cfg_path, out_dir=out_dir)
    assert len(pd.read_csv(csv_path)) == n_initial

    # Plots
    plot_multi_ci_main(["--results-dir", str(out_dir)])
    fig_dir = out_dir / "figures" / "multi_ci"
    pdfs = list(fig_dir.glob("*.pdf"))
    pngs = list(fig_dir.glob("*.png"))
    assert len(pdfs) >= 5 and len(pngs) >= 5
    assert all(p.stat().st_size > 0 for p in pdfs + pngs)


def test_e9_end_to_end_cli_microbench_and_plots(tmp_path: Path) -> None:
    """Run E9 CLI over d in {10, 20, 50}, verifying track_memory=false, degree_by_dim, microbench, and plots."""
    cfg = {
        "e9": {
            "methods": [
                "privci_mst",
                "mst",
                "privci_aim",
                "aim",
                "privci_privbayes",
                "privbayes",
            ],
            "eps": [1.0],
            "delta": 1.0e-9,
            "seeds": [0],
            "track_memory": False,
            "scenarios": [
                {"d": 10, "k": 2, "n": 300, "n_constraints": 1, "sweep": "dim"},
                {"d": 20, "k": 2, "n": 300, "n_constraints": 1, "sweep": "anchor"},
                {"d": 50, "k": 2, "n": 300, "n_constraints": 1, "sweep": "dim"},
                {"d": 20, "k": 2, "n": 300, "n_constraints": 3, "sweep": "constraints"},
                {"d": 10, "k": 4, "n": 300, "n_constraints": 1, "sweep": "card"},
                {"d": 20, "k": 2, "n": 600, "n_constraints": 1, "sweep": "n"},
            ],
            "admission_microbench": {
                "d_list": [10, 20, 50],
                "n_constraints_list": [1, 3],
                "n_queries": 20,
            },
            "aim": {
                "degree": 2,
                "rounds": 24,
                "max_dim": 20,
                "max_cells": 10000,
                "max_model_size": 25.0,
                "max_iters": 30,
            },
            "mst": {"md_iters_select": 60, "md_iters_final": 100},
            "privbayes": {
                "degree": 2,
                "degree_by_dim": {50: 1},
                "noise_mechanism": "gaussian",
            },
        },
        "output_dir": "results/journal",
    }
    cfg_path = tmp_path / "e9_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / "e9_out"

    with pytest.warns(UserWarning, match="Skipping.*max_dim"):
        run_cli_main(
            [
                "--experiment",
                "e9",
                "--config",
                str(cfg_path),
                "--out-dir",
                str(out_dir),
            ]
        )

    csv_path = out_dir / "e9.csv"
    micro_path = out_dir / "e9_admission_microbench.csv"
    assert csv_path.is_file()
    assert micro_path.is_file()

    df = pd.read_csv(csv_path)
    assert tuple(df.columns) == E9_CSV_COLUMNS
    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    assert np.all(np.isfinite(df["value"].to_numpy(dtype=np.float64)))

    micro_df = pd.read_csv(micro_path)
    assert tuple(micro_df.columns) == MICROBENCH_COLUMNS
    assert len(micro_df) == 6

    # track_memory=False omits peak_mem_mb rows from CSV while keeping 0.0 in JSON
    assert df[df["metric"] == "peak_mem_mb"].empty

    # Bounded-DP budget invariant
    spent = df[df["metric"] == "rho_spent"]
    assert np.all(
        spent["value"].to_numpy(dtype=np.float64)
        <= spent["rho"].to_numpy(dtype=np.float64) + 1e-12
    )

    # Structural methods maintain max_model_cmi <= 1e-8 across all constraints
    for m in df["method"].unique():
        if is_hard_structural(m):
            cmi_rows = df[(df["method"] == m) & (df["metric"] == "max_model_cmi")]
            assert not cmi_rows.empty
            assert np.all(cmi_rows["value"].to_numpy(dtype=np.float64) <= 1e-8)

    # Verify PrivBayes degree 2 -> 1 transition recorded at d=50
    deg_rows = df[df["metric"] == "privbayes_degree"]
    assert set(
        deg_rows[deg_rows["dataset"] == "b5_d20_k2_n300_c1"]["value"].astype(int)
    ) == {2}
    assert set(
        deg_rows[deg_rows["dataset"] == "b5_d50_k2_n300_c1"]["value"].astype(int)
    ) == {1}

    # Check structure JSON metadata
    sample_rid = str(
        df[(df["method"] == "privci_privbayes") & (df["dataset"] == "b5_d50_k2_n300_c1")][
            "run_id"
        ].iloc[0]
    )
    payload = json.loads(
        (out_dir / "structures" / f"{sample_rid}.json").read_text(encoding="utf-8")
    )
    assert payload["privbayes_degree"] == 1
    assert payload["peak_mem_mb"] == 0.0

    # Multiprocessing (--workers 2) on fresh directory for subset
    out_w2 = tmp_path / "e9_w2"
    run_e9(
        cfg_path,
        out_dir=out_w2,
        scenarios=["b5_d10_k2_n300_c1", "b5_d20_k2_n300_c3"],
        methods=["privci_mst", "privci_privbayes"],
        workers=2,
    )
    assert (out_w2 / "e9.csv").is_file()

    # Plots
    plot_runtime_main(["--results-dir", str(out_dir)])
    fig_dir = out_dir / "figures" / "runtime"
    pdfs = list(fig_dir.glob("*.pdf"))
    pngs = list(fig_dir.glob("*.png"))
    assert len(pdfs) >= 4 and len(pngs) >= 4
    assert all(p.stat().st_size > 0 for p in pdfs + pngs)


def test_config_hash_cache_isolation_and_e5_e9_batch2_invariants(tmp_path: Path) -> None:
    """Verify config_hash invalidates changed hyperparameters, E5 shares base fits, and E9 unc ignores constraints."""
    from privci_j.benchmarks.scalability import B5Spec, generate_b5_dataset
    from privci_j.experiments.common import is_run_cached, make_config_hash, resolve_privci_root
    from privci_j.experiments.e5 import run_e5
    from privci_j.experiments.e9 import run_e9_cell

    base_cfg = {
        "e2": {"delta": 1e-9, "seeds": [0], "aim": {"rounds": 16, "max_iters": 40}},
        "output_dir": "results/journal",
    }
    expanded_seeds_cfg = {
        "e2": {"delta": 1e-9, "seeds": [0, 1], "aim": {"rounds": 16, "max_iters": 40}},
        "output_dir": "results/journal_fast",
    }
    changed_hp_cfg = {
        "e2": {"delta": 1e-9, "seeds": [0], "aim": {"rounds": 32, "max_iters": 40}},
        "output_dir": "results/journal",
    }
    h_base = make_config_hash(base_cfg, experiment="e2")
    assert make_config_hash(expanded_seeds_cfg, experiment="e2") == h_base
    assert make_config_hash(changed_hp_cfg, experiment="e2") != h_base

    sdir = tmp_path / "structs"
    sdir.mkdir(parents=True, exist_ok=True)
    rid = "dummy_run"
    (sdir / f"{rid}.json").write_text(json.dumps({"config_hash": h_base}), encoding="utf-8")
    assert is_run_cached(rid, sdir, {rid}, False, expected_config_hash=h_base)
    assert not is_run_cached(
        rid,
        sdir,
        {rid},
        False,
        expected_config_hash=make_config_hash(changed_hp_cfg, experiment="e2"),
    )

    # E5 shares unconstrained MST fit across k=1,2 and records prefair_g jaccard_vs_unconstrained
    e5_cfg = {
        "e5": {
            "methods": ["mst", "privci_mst", "prefair_g"],
            "datasets": ["b2_syn"],
            "folds": [1],
            "n_constraints": [1, 2],
            "eps": [1.0],
            "delta": 1.0e-9,
            "seeds": [0],
            "classifiers": [],
            "b2_syn": {"n": 250, "n_test": 50, "k": 2, "n_protected": 3, "seed": 11},
            "track_memory": False,
            "mst": {"md_iters_select": 40, "md_iters_final": 60},
        },
        "output_dir": "results/journal_fast",
    }
    e5_cfg_path = tmp_path / "e5_shared.yaml"
    e5_cfg_path.write_text(yaml.safe_dump(e5_cfg), encoding="utf-8")
    e5_out = tmp_path / "e5_shared_out"
    e5_csv = run_e5(e5_cfg_path, out_dir=e5_out)
    e5_df = pd.read_csv(e5_csv, encoding="utf-8")
    pref_jac = e5_df[
        (e5_df["method"] == "prefair_g")
        & (e5_df["metric"] == "jaccard_vs_unconstrained")
    ]
    assert len(pref_jac) == 2

    # Unconstrained baselines in E5 b2_syn share identical sampled outputs across k1 vs k2
    mst_k1 = e5_df[
        (e5_df["method"] == "mst")
        & (e5_df["constraint_set"] == "k1")
        & (e5_df["metric"] == "tvd_k")
        & (e5_df["metric_key"] == "2")
    ]["value"].iloc[0]
    mst_k2 = e5_df[
        (e5_df["method"] == "mst")
        & (e5_df["constraint_set"] == "k2")
        & (e5_df["metric"] == "tvd_k")
        & (e5_df["metric_key"] == "2")
    ]["value"].iloc[0]
    assert np.isclose(float(mst_k1), float(mst_k2), atol=1e-12)

    # E9 unconstrained baseline receives [] constraints -> 0 rejected candidates
    sp = B5Spec(d=6, k=2, n=200, n_constraints=1)
    b5 = generate_b5_dataset(sp, seed=0)
    rows_e9, _ = run_e9_cell(
        b5,
        sp,
        methods=["mst", "privci_mst"],
        eps=1.0,
        delta=1e-9,
        seed=0,
        mst_kwargs={"md_iters_select": 40, "md_iters_final": 60},
        config_hash="h9",
        git_commit="g9",
        structures_dir=tmp_path / "e9_s",
        track_memory=False,
    )
    df_e9 = pd.DataFrame(rows_e9)
    mst_rej = df_e9[
        (df_e9["method"] == "mst") & (df_e9["metric"] == "n_rejected_total")
    ]["value"].iloc[0]
    assert float(mst_rej) == 0.0
    assert df_e9[df_e9["metric"] == "peak_mem_mb"].empty

    # Verify config/journal/fast.yaml uses isolated output_dir
    fast_cfg = yaml.safe_load(
        (resolve_privci_root() / "config" / "journal" / "fast.yaml").read_text(encoding="utf-8")
    )
    base_yml = yaml.safe_load(
        (resolve_privci_root() / "config" / "journal" / "base.yaml").read_text(encoding="utf-8")
    )
    assert fast_cfg["output_dir"] == "results/journal_fast"
    assert base_yml["output_dir"] == "results/journal"
    assert base_yml["e9"]["aim"]["max_dim"] == 30
