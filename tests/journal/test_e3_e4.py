"""End-to-end integration tests for E3, E4, E2 PrivBayes/PrivCIR hookup, and Week 6 plots."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from mbi import Dataset, Domain
import numpy as np
import pandas as pd
import pytest
import yaml

from privci_j.benchmarks.real import RealFoldData, resolve_privci_root
from privci_j.constraints import CISpec, DatasetSpec
from privci_j.experiments.common import is_hard_structural, resolve_aim_kwargs
from privci_j.experiments.e2 import E2_CSV_COLUMNS, run_e2
from privci_j.experiments.e3 import E3_CSV_COLUMNS, run_e3, run_e3_cell
from privci_j.experiments.e4 import (
    DEFAULT_E4_METHODS,
    E4_CSV_COLUMNS,
    compute_e4_simulated_floors,
    run_e4,
    run_e4_cell,
)
from privci_j.plots.plot_certification import main as plot_certification_main
from privci_j.plots.plot_crossover import main as plot_crossover_main
from privci_j.plots.plot_dags import main as plot_dags_main
from privci_j.plots.plot_e3 import main as plot_e3_main
from privci_j.run import main as run_cli_main


def _write_e3_e4_smoke_config(path: Path, privci_root: Path) -> Path:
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
        "e3": {
            "methods": [
                "privci_mst",
                "mst+repair",
                "mst+decouple",
                "mst",
                "privci_aim",
                "aim+repair",
                "aim",
                "privci_privbayes",
                "privbayes+repair",
                "privbayes",
                "privcir",
                "prefair_g",
            ],
            "datasets": ["compas"],
            "folds": [1],
            "n_fracs": [0.5, 1.0],
            "eps": [1.0],
            "delta": 1.0e-9,
            "seeds": [0],
            "classifiers": ["lr"],
            "track_memory": True,
            "aim": {"degree": 3, "degree_by_dim": {10: 2}, "rounds": 6, "max_iters": 40},
            "mst": {"md_iters_select": 150, "md_iters_final": 300},
            "privbayes": {"degree": 2, "noise_mechanism": "gaussian"},
            "privcir": {"md_iters_select": 150, "pmd_iters": 300, "lambda_max": 1.0},
        },
        "e4": {
            "methods": list(DEFAULT_E4_METHODS),
            "datasets": ["compas"],
            "folds": [1],
            "eps": [1.0],
            "delta": 1.0e-9,
            "seeds": [0],
            "n_floor_sims": 10,
            "track_memory": True,
            "aim": {"degree": 3, "degree_by_dim": {10: 2}, "rounds": 6, "max_iters": 40},
            "mst": {"md_iters_select": 150, "md_iters_final": 300},
            "privbayes": {"degree": 2, "noise_mechanism": "gaussian"},
            "privcir": {"md_iters_select": 150, "pmd_iters": 300, "lambda_max": 1.0},
        },
        "output_dir": "results/journal",
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _make_synthetic_fold_data(
    *,
    constraints: Sequence[CISpec] | None = None,
    n: int = 800,
    seed: int = 19,
) -> RealFoldData:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    w = np.where(rng.random(n) < 0.92, s, 1 - s)
    logit = 1.5 * (2 * s - 1) + 1.6 * (2 * w - 1) + 0.4 * (2 * a - 1)
    o = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)
    df = pd.DataFrame({"S": s, "O": o, "A": a, "W": w})
    dom = Domain(["S", "O", "A", "W"], [2, 2, 2, 2])
    c_list = (
        tuple(constraints)
        if constraints is not None
        else (CISpec(name="main", X=["S"], Y=["O"], Z=["A"]),)
    )
    spec = DatasetSpec(
        name="proxy_syn",
        roles={"protected": ("S",), "outcome": ("O",), "admissible": ("A",)},
        constraints=c_list,
        ml={"inputs": ["S", "A", "W"], "label": "O", "protected": "S"},
    )
    return RealFoldData(
        dataset="proxy_syn",
        fold=1,
        spec=spec,
        domain=dom,
        train=Dataset(df.iloc[:600].reset_index(drop=True), dom),
        test=Dataset(df.iloc[600:].reset_index(drop=True), dom),
        train_path=Path("train.csv"),
        test_path=Path("test.csv"),
        domain_path=Path("domain.json"),
        domain_adjustments={},
    )


def test_e3_end_to_end_smoke_caching_and_plots(tmp_path: Path) -> None:
    """Run E3 CLI end-to-end on COMPAS fold 1 and verify schema, guards, caching, and plots."""
    privci_root = resolve_privci_root()
    if not (privci_root / "data" / "compas" / "compas-1-train.csv").is_file():
        pytest.skip("Missing preprocessed COMPAS data.")

    cfg_path = _write_e3_e4_smoke_config(tmp_path / "e3_e4_smoke.yaml", privci_root)
    out_dir = tmp_path / "out"

    run_cli_main(
        [
            "--experiment",
            "e3",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ]
    )

    csv_path = out_dir / "e3.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)
    assert tuple(df.columns) == E3_CSV_COLUMNS
    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    assert np.all(np.isfinite(df["value"].to_numpy(dtype=np.float64)))
    assert set(df["benchmark"]) == {"B1"}
    assert set(df["n_frac"].astype(float)) == {0.5, 1.0}

    # Budget invariant
    spent = df[df["metric"] == "rho_spent"]
    assert np.all(
        spent["value"].to_numpy(dtype=np.float64)
        <= spent["rho"].to_numpy(dtype=np.float64) + 1e-12
    )

    # Hard structural methods guarantee model_cmi <= 1e-8; repair baselines omit model_cmi
    for m in ("privci_mst", "privci_aim", "privci_privbayes", "prefair_g"):
        cmi_rows = df[(df["method"] == m) & (df["metric"] == "model_cmi")]
        assert not cmi_rows.empty
        assert np.all(cmi_rows["value"].to_numpy(dtype=np.float64) <= 1e-8)

    for m in ("mst+repair", "mst+decouple", "aim+repair", "privbayes+repair"):
        assert df[(df["method"] == m) & (df["metric"] == "model_cmi")].empty

    # PrivCIR is tagged variant == "soft" and reports downstream ML metrics
    assert set(df[df["method"] == "privcir"]["variant"]) == {"soft"}
    assert not df[(df["metric"] == "auc") & (df["metric_key"] == "lr")].empty
    assert not df[df["metric"] == "cmi_floor_sim"].empty
    assert not df[df["metric"] == "cmi_floor_sim_p05"].empty
    assert not df[df["metric"] == "cmi_floor_sim_p95"].empty

    # Cache hit idempotency & subset overwrite
    n_initial = len(df)
    run_e3(cfg_path, out_dir=out_dir)
    assert len(pd.read_csv(csv_path)) == n_initial

    run_e3(cfg_path, out_dir=out_dir, methods=["privci_privbayes"], overwrite=True)
    assert len(pd.read_csv(csv_path)) == n_initial

    # Disable memory tracking omits peak_mem_mb rows from CSV
    out_nomem = tmp_path / "out_nomem"
    run_cli_main(
        [
            "--experiment",
            "e3",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_nomem),
            "--n-fracs",
            "1.0",
            "--methods",
            "privci_privbayes,privbayes+repair",
            "--no-track-memory",
        ]
    )
    df_nm = pd.read_csv(out_nomem / "e3.csv", encoding="utf-8")
    assert df_nm[df_nm["metric"] == "peak_mem_mb"].empty

    # E3 plots (full + partial subset)
    plot_e3_main(["--results-dir", str(out_dir)])
    fig_dir = out_dir / "figures" / "e3"
    assert len(list(fig_dir.glob("*.pdf"))) >= 4
    assert len(list(fig_dir.glob("*.png"))) >= 4
    plot_e3_main(
        ["--results-dir", str(out_dir), "--methods", "privci_mst,mst+repair"]
    )


def test_e4_end_to_end_certification_ablations_and_plots(tmp_path: Path) -> None:
    """Run E4 CLI on COMPAS fold 1, verify deterministic cmi_floor_sim, ablations, and plots."""
    privci_root = resolve_privci_root()
    if not (privci_root / "data" / "compas" / "compas-1-train.csv").is_file():
        pytest.skip("Missing preprocessed COMPAS data.")

    cfg_path = _write_e3_e4_smoke_config(tmp_path / "e3_e4_smoke.yaml", privci_root)
    out_dir = tmp_path / "e4_out"

    run_cli_main(
        [
            "--experiment",
            "e4",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ]
    )

    csv_path = out_dir / "e4.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)
    assert tuple(df.columns) == E4_CSV_COLUMNS
    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    assert set(df["method"]) == set(DEFAULT_E4_METHODS)

    # Hard structural methods never violate
    for m in DEFAULT_E4_METHODS:
        if is_hard_structural(m):
            v_rows = df[(df["method"] == m) & (df["metric"] == "model_ci_violated")]
            assert not v_rows.empty and np.all(v_rows["value"].to_numpy() == 0.0)

    assert not df[df["metric"] == "extra_rejections_vs_sep"].empty
    assert not df[df["metric"] == "extra_rejections_vs_dsep"].empty
    assert not df[df["metric"] == "cmi_floor_sim"].empty
    assert not df[df["metric"] == "cmi_floor_sim_p05"].empty
    assert not df[df["metric"] == "cmi_floor_sim_p95"].empty
    fl_p05 = float(df[df["metric"] == "cmi_floor_sim_p05"]["value"].iloc[0])
    fl_mean = float(df[df["metric"] == "cmi_floor_sim"]["value"].iloc[0])
    fl_p95 = float(df[df["metric"] == "cmi_floor_sim_p95"]["value"].iloc[0])
    assert fl_p05 <= fl_mean <= fl_p95 + 1e-12

    # Deterministic cmi_floor_sim across repeated calls and --workers > 1
    out_w2 = tmp_path / "e4_w2"
    run_e4(
        cfg_path,
        out_dir=out_w2,
        methods=["privci_privbayes", "privci_privbayes_moral"],
        workers=2,
        track_memory=False,
    )
    df_w2 = pd.read_csv(out_w2 / "e4.csv", encoding="utf-8")
    fl1 = float(df[df["metric"] == "cmi_floor_sim"]["value"].iloc[0])
    fl2 = float(df_w2[df_w2["metric"] == "cmi_floor_sim"]["value"].iloc[0])
    assert math.isclose(fl1, fl2, rel_tol=0.0, abs_tol=1e-15)
    assert df_w2[df_w2["metric"] == "peak_mem_mb"].empty

    # Verify privci_aim_direct_only triggers model_ci_violated == 1.0 on proxy data
    proxy_fd = _make_synthetic_fold_data()
    p_rows, _ = run_e4_cell(
        proxy_fd,
        methods=["privci_aim", "privci_aim_direct_only"],
        eps=5.0,
        delta=1e-9,
        seed=0,
        n_floor_sims=0,
        aim_kwargs={"degree": 2, "rounds": 8, "max_iters": 120},
        config_hash="h",
        git_commit="g",
        structures_dir=tmp_path / "proxy_structs",
        track_memory=False,
    )
    p_df = pd.DataFrame(p_rows)
    v_sep = float(
        p_df[(p_df["method"] == "privci_aim") & (p_df["metric"] == "model_ci_violated")][
            "value"
        ].iloc[0]
    )
    v_dir = float(
        p_df[
            (p_df["method"] == "privci_aim_direct_only")
            & (p_df["metric"] == "model_ci_violated")
        ]["value"].iloc[0]
    )
    assert v_sep == 0.0
    assert v_dir == 1.0

    # Certification & DAG plots
    plot_certification_main(["--results-dir", str(out_dir)])
    cert_dir = out_dir / "figures" / "certification"
    assert len(list(cert_dir.glob("*.pdf"))) >= 3
    assert len(list(cert_dir.glob("*.png"))) >= 3

    plot_dags_main(["--results-dir", str(out_dir), "--seed", "0"])
    dag_dir = out_dir / "figures" / "dags"
    assert (dag_dir / "dag_compas_s0.pdf").is_file()
    assert (dag_dir / "dag_compas_s0.png").is_file()


def test_e2_privbayes_privcir_hookup_and_no_track_memory(tmp_path: Path) -> None:
    """Verify E2 supports PrivBayes family + PrivCIR + track_memory=False + crossover plots."""
    cfg = {
        "e2": {
            "methods": [
                "privci_privbayes",
                "privci_privbayes_moral",
                "privbayes+repair",
                "privbayes+decouple",
                "privbayes",
                "privcir",
            ],
            "eps": [1.0],
            "delta": 1e-9,
            "seeds": [0],
            "n_list": [300],
            "scenarios": [{"a": 0.6, "b": 0.6, "c": 0.0, "m": 1, "k": 2, "d": 6}],
            "track_memory": False,
            "privbayes": {"degree": 2, "noise_mechanism": "gaussian"},
            "privcir": {"md_iters_select": 150, "pmd_iters": 300, "lambda_max": 1.0},
        },
        "output_dir": "results/journal",
    }
    cfg_path = tmp_path / "e2_pb.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / "e2_out"

    csv_path = run_e2(cfg_path, out_dir=out_dir)
    df = pd.read_csv(csv_path, encoding="utf-8")
    assert tuple(df.columns) == E2_CSV_COLUMNS
    assert set(df["method"]) == set(cfg["e2"]["methods"])
    assert df[df["metric"] == "peak_mem_mb"].empty
    # PrivCIR must record mi_sum in E2
    assert not df[(df["method"] == "privcir") & (df["metric"] == "mi_sum")].empty
    assert df[(df["method"] == "privbayes+repair") & (df["metric"] == "mi_sum")].empty
    for m in ("privci_privbayes", "privci_privbayes_moral"):
        assert np.all(
            df[(df["method"] == m) & (df["metric"] == "model_cmi")]["value"].to_numpy()
            <= 1e-8
        )
    assert set(df[df["method"] == "privcir"]["variant"]) == {"soft"}

    plot_crossover_main(["--results-dir", str(out_dir)])
    fig_dir = out_dir / "figures" / "crossover"
    assert len(list(fig_dir.glob("*.pdf"))) >= 2


def test_privcir_multi_ci_graceful_skip_and_resolve_aim_kwargs(tmp_path: Path) -> None:
    """PrivCIR skips cleanly with warning on multi-CI; resolve_aim_kwargs strips degree_by_dim."""
    ak_raw = {"degree": 3, "degree_by_dim": {10: 2}, "max_iters": 100}
    ak_small = resolve_aim_kwargs(ak_raw, 7)
    ak_large = resolve_aim_kwargs(ak_raw, 12)
    assert "degree_by_dim" not in ak_small and ak_small["degree"] == 3
    assert "degree_by_dim" not in ak_large and ak_large["degree"] == 2

    c1 = CISpec(name="c1", X=["S"], Y=["O"], Z=["A"])
    c2 = CISpec(name="c2", X=["W"], Y=["O"], Z=["A"])
    fd = _make_synthetic_fold_data(constraints=[c1, c2])

    with pytest.warns(UserWarning, match="Skipping privcir"):
        r3, _ = run_e3_cell(
            fd,
            n_frac=1.0,
            methods=["privcir", "privci_mst"],
            eps=1.0,
            delta=1e-9,
            seed=0,
            classifiers=[],
            mst_kwargs={"md_iters_select": 100, "md_iters_final": 150},
            config_hash="h",
            git_commit="g",
            structures_dir=tmp_path / "s3",
            track_memory=False,
        )
    assert {r["method"] for r in r3} == {"privci_mst"}

    floors = compute_e4_simulated_floors(fd, n_floor_sims=5)
    assert set(floors.keys()) == {"c1", "c2"}

    with pytest.warns(UserWarning, match="Skipping privcir"):
        r4, _ = run_e4_cell(
            fd,
            methods=["privcir", "privci_mst"],
            eps=1.0,
            delta=1e-9,
            seed=0,
            n_floor_sims=5,
            floor_sim_cache=floors,
            mst_kwargs={"md_iters_select": 100, "md_iters_final": 150},
            config_hash="h",
            git_commit="g",
            structures_dir=tmp_path / "s4",
            track_memory=False,
        )
    assert {r["method"] for r in r4} == {"privci_mst"}
