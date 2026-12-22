"""Tests for PrivCI-AIM-planned, E8 selection quality, remaining Section 15 plots, and unified CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from mbi import Dataset, Domain
import numpy as np
import pandas as pd
import pytest
import yaml

from privci_j.benchmarks.real import resolve_privci_root
from privci_j.benchmarks.synthetic import B4Spec, generate_b4_dataset
from privci_j.constraints import CISpec
from privci_j.experiments.common import CSV_COLUMNS, build_synthesizer, make_csv_row
from privci_j.experiments.e1 import run_e1
from privci_j.experiments.e8 import (
    E8_CSV_COLUMNS,
    collect_e8_mi_ratios,
    collect_e8_proxy_sides,
    run_e8,
)
from privci_j.ledger import eps_delta_to_rho
from privci_j.methods.aim import PrivCIAIMPlanned, compute_public_planned_sides, default_workload
from privci_j.models import exact_model_cmi
from privci_j.plots.plot_all import PLOT_FAMILIES, generate_all_plots
from privci_j.plots.plot_consensus import generate_consensus_plots, plot_consensus_graph
from privci_j.plots.plot_selection import generate_selection_plots
from privci_j.plots.plot_structures import generate_structure_plots, plot_structure_panels
from privci_j.run import main as run_cli_main


def test_privci_aim_planned_public_sides_non_isolating_and_invariants() -> None:
    b4 = generate_b4_dataset(B4Spec(a=0.6, b=0.6, c=0.0, m=1, k=2, d=6), n=400, seed=0)
    dom = b4.domain
    c = b4.spec.constraints[0]
    wl = default_workload(dom, degree=3, max_cells=10_000)

    sides1 = compute_public_planned_sides(dom, (c,), wl)
    sides2 = compute_public_planned_sides(dom, (c,), wl)
    assert sides1 == sides2
    free = c.free_attrs(dom.attrs)
    assert set(sides1[c.name].keys()) == set(free)
    # Must never trivially isolate Y on symmetric complete graphs like B4
    assert "R" in sides1[c.name].values()

    rho = eps_delta_to_rho(1.0, 1e-9)
    synth1 = build_synthesizer(
        "privci_aim_planned",
        aim_kwargs={"degree": 2, "rounds": 8, "max_iters": 40, "max_model_size": 10.0},
    )
    synth2 = PrivCIAIMPlanned(degree=2, rounds=8, max_iters=40, max_model_size=10.0)
    res1 = synth1.fit(b4.train, dom, (c,), rho, seed=42)
    res2 = synth2.fit(b4.train, dom, (c,), rho, seed=42)

    df1 = res1.sample(200)
    df2 = res2.sample(200)
    assert df1.equals(df2)
    assert res1.structure["side"] == sides1[c.name]
    assert res1.ledger.spent <= rho + 1e-12
    assert exact_model_cmi(res1.model, c) <= 1e-8

    # Explicit planned_sides override + multi-CI enforcement
    c2 = CISpec(name="c2", X=("W1",), Y=("Y",), Z=("Z",))
    override = {
        c.name: {w: ("L" if i % 2 == 0 else "R") for i, w in enumerate(c.free_attrs(dom.attrs))},
        c2.name: {w: "L" for w in c2.free_attrs(dom.attrs)},
    }
    synth_multi = PrivCIAIMPlanned(
        planned_sides=override,
        degree=2,
        rounds=8,
        max_iters=40,
        max_model_size=10.0,
    )
    res_multi = synth_multi.fit(b4.train, dom, (c, c2), rho, seed=7)
    assert res_multi.ledger.spent <= rho + 1e-12
    assert exact_model_cmi(res_multi.model, c) <= 1e-8
    assert exact_model_cmi(res_multi.model, c2) <= 1e-8


def test_e8_zero_recompute_resilience_and_end_to_end_plots(tmp_path: Path) -> None:
    # Partial/missing inputs must return empty NaN-free frames without crashing
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir(parents=True, exist_ok=True)
    assert collect_e8_mi_ratios(empty_dir).empty
    assert collect_e8_proxy_sides(empty_dir / "structures").empty

    privci_root = resolve_privci_root()
    if not (privci_root / "data" / "compas" / "compas-1-train.csv").is_file():
        pytest.skip("Missing preprocessed COMPAS data.")

    compas_dir = str((privci_root / "data" / "compas").resolve())
    cfg = {
        "datasets": {
            "compas": {
                "data_dir": compas_dir,
                "roles": {"outcome": ["is_recid"], "protected": ["race"], "admissible": []},
                "constraints": [{"name": "main", "X": ["race"], "Y": ["is_recid"], "Z": []}],
                "ml": {
                    "inputs": ["race", "c_charge_degree", "age_cat", "priors_count"],
                    "label": "is_recid",
                    "protected": "race",
                },
            }
        },
        "e8": {
            "benchmark": "all",
            "datasets": ["compas"],
            "folds": [1],
            "eps": [1.0],
            "delta": 1.0e-9,
            "seeds": [0, 1],
            "classifiers": ["lr"],
            "b4_n": 300,
            "b4_scenarios": [{"a": 0.4, "b": 0.4, "c": 0.0, "m": 1, "k": 2, "d": 6}],
            "track_memory": False,
            "aim": {"degree": 2, "rounds": 8, "max_iters": 30, "max_model_size": 10.0},
        },
    }
    cfg_path = tmp_path / "e8_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_dir = tmp_path / "results_e8"
    # Run E1 first so chow_liu / chow_liu_ci / best_split structures & e1.csv exist
    run_e1(cfg_path, out_dir=out_dir, benchmark="B1", datasets=["compas"], folds=[1])
    run_e1(cfg_path, out_dir=out_dir, benchmark="B4")

    # Seed minimal e3.csv + structures so mi_ratios & structure/consensus comparisons populate
    e3_rows = []
    sdir = out_dir / "structures"
    for eps_val, eps_tok in ((0.5, "0p5"), (5.0, "5")):
        for seed in (0, 1):
            for method, variant, mi_v in (
                ("privci_mst", "sep", 0.08 + 0.01 * seed),
                ("prefair_g", "prefair", 0.06 + 0.01 * seed),
                ("mst", "unconstrained", 0.11),
                ("privci_aim", "sep", 0.0),
                ("aim", "unconstrained", 0.0),
            ):
                rid = f"e3_B1_compas_f1_nf1_e{eps_tok}_s{seed}_{method}_{variant}"
                if method in ("privci_mst", "prefair_g", "mst"):
                    e3_rows.append(
                        make_csv_row(
                            experiment="e3",
                            benchmark="B1",
                            dataset="compas",
                            constraint_set="main",
                            method=method,
                            variant=variant,
                            eps=eps_val,
                            delta=1e-9,
                            rho=0.1,
                            n_frac=1.0,
                            n_train=5771,
                            seed=seed,
                            fold=1,
                            metric="mi_sum",
                            metric_key="main",
                            value=mi_v,
                            run_id=rid,
                        )
                    )
                if method == "privci_aim":
                    e3_rows.append(
                        make_csv_row(
                            experiment="e3",
                            benchmark="B1",
                            dataset="compas",
                            constraint_set="main",
                            method=method,
                            variant=variant,
                            eps=eps_val,
                            delta=1e-9,
                            rho=0.1,
                            n_frac=1.0,
                            n_train=5771,
                            seed=seed,
                            fold=1,
                            metric="tvd_to_opt",
                            metric_key="2",
                            value=0.05,
                            run_id=rid,
                        )
                    )
                edges = (
                    [["race", "age_cat"], ["c_charge_degree", "priors_count"]]
                    if method in ("mst", "aim")
                    else [["c_charge_degree", "priors_count"]]
                )
                side = (
                    {"c_charge_degree": "L", "age_cat": "R", "priors_count": "R"}
                    if "privci" in method or method == "prefair_g"
                    else {}
                )
                (sdir / f"{rid}.json").write_text(
                    json.dumps(
                        {
                            "run_id": rid,
                            "experiment": "e3",
                            "benchmark": "B1",
                            "dataset": "compas",
                            "constraint_set": "main",
                            "constraints": [{"name": "main", "X": ["race"], "Y": ["is_recid"], "Z": []}],
                            "method": method,
                            "variant": variant,
                            "fold": 1,
                            "n_frac": 1.0,
                            "seed": seed,
                            "eps": eps_val,
                            "domain": {"race": 6, "c_charge_degree": 2, "age_cat": 3, "priors_count": 3, "is_recid": 2},
                            "edges": edges,
                            "side": side,
                            "n_rejected_total": 1 if "privci" in method else 0,
                        }
                    ),
                    encoding="utf-8",
                )
    pd.DataFrame(e3_rows, columns=CSV_COLUMNS).to_csv(out_dir / "e3.csv", index=False)

    e8_csv = run_e8(cfg_path, out_dir=out_dir, benchmark="all")
    assert e8_csv.is_file()
    e8_df = pd.read_csv(e8_csv)
    assert tuple(e8_df.columns) == E8_CSV_COLUMNS
    assert not e8_df.empty and not e8_df.isna().any().any()
    assert set(e8_df["method"]) == {"privci_aim_planned"}
    assert (e8_df[e8_df["metric"] == "model_cmi"]["value"] <= 1e-8).all()
    for _, row in e8_df[e8_df["metric"] == "rho_spent"].iterrows():
        assert float(row["value"]) <= float(row["rho"]) + 1e-12

    mi_df = pd.read_csv(out_dir / "e8_mi_ratios.csv")
    sides_df = pd.read_csv(out_dir / "e8_proxy_sides.csv")
    assert not mi_df.empty and not mi_df.isna().any().any()
    assert not sides_df.empty and not sides_df.isna().any().any()
    assert "privci_aim_planned" in set(sides_df["method"])

    # Cache skip check on second E8 run
    mtime_before = e8_csv.stat().st_mtime_ns
    run_e8(cfg_path, out_dir=out_dir, benchmark="all")
    assert e8_csv.stat().st_mtime_ns == mtime_before

    # Verify selection, structures (with and without --config), consensus, and plot_all
    sel_paths = generate_selection_plots(out_dir)
    str_paths_no_cfg = generate_structure_plots(out_dir, datasets=["compas"], seed=0)
    str_paths_cfg = generate_structure_plots(
        out_dir, config_path=cfg_path, datasets=["compas"], seed=0
    )
    con_paths = generate_consensus_plots(out_dir, datasets=["compas"])
    for p_list in (sel_paths, str_paths_no_cfg, str_paths_cfg, con_paths):
        assert len(p_list) >= 2
        assert any(p.suffix == ".pdf" for p in p_list)
        assert any(p.suffix == ".png" for p in p_list)
        for p in p_list:
            assert p.is_file() and p.stat().st_size > 0

    all_res = generate_all_plots(out_dir, config_path=cfg_path)
    assert set(all_res.keys()) == set(PLOT_FAMILIES)
    # Missing families (e.g. e2, e4, e5, e6, e7, e9) must skip cleanly without raising
    assert all_res["crossover"] == []
    assert all_res["data_quality"] == []
    assert len(all_res["selection"]) >= 2
    assert len(all_res["structures"]) >= 2
    assert len(all_res["consensus"]) >= 2

    # Paper mode renders cleanly and resets global paper state
    paper_res = generate_all_plots(out_dir, config_path=cfg_path, paper=True)
    assert len(paper_res["structures"]) >= 2
    assert len(paper_res["consensus"]) >= 4  # consensus + consensus_diff


def test_run_cli_all_and_with_plots_help() -> None:
    privci_root = resolve_privci_root()
    proc = subprocess.run(
        [sys.executable, "-m", "privci_j.run", "--experiment", "all", "--help"],
        cwd=str(privci_root),
        env={**os.environ, "PYTHONPATH": str(privci_root / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "e8" in proc.stdout
    assert "all" in proc.stdout
    assert "--with-plots" in proc.stdout


def test_plot_consensus_handles_missing_node_in_reference_payload(tmp_path: Path) -> None:
    """Isolated/extra nodes like N1 absent from the Chow-Liu reference must never raise KeyError."""
    constraints = [{"name": "main", "X": ["X"], "Y": ["Y"], "Z": ["Z"]}]
    structures = [
        {
            "run_id": "e1_B4_syn_chow_liu",
            "experiment": "e1",
            "benchmark": "B4",
            "dataset": "syn_b4",
            "method": "chow_liu",
            "fold": 0,
            "n_frac": 1.0,
            "seed": 0,
            "eps": None,
            # Intentionally omit N1 from reference domain and edges
            "domain": {"X": 2, "Y": 2, "Z": 2, "W1": 2},
            "constraints": constraints,
            "edges": [["X", "W1"], ["W1", "Y"], ["Z", "Y"]],
        },
        {
            "run_id": "e2_B4_syn_e0p5_s0_mst",
            "experiment": "e2",
            "benchmark": "B4",
            "dataset": "syn_b4",
            "method": "mst",
            "fold": 0,
            "n_frac": 1.0,
            "seed": 0,
            "eps": 0.5,
            "domain": {"X": 2, "Y": 2, "Z": 2, "W1": 2, "N1": 2},
            "constraints": constraints,
            "edges": [["X", "W1"], ["Z", "Y"]],
        },
        {
            "run_id": "e2_B4_syn_e0p5_s1_mst",
            "experiment": "e2",
            "benchmark": "B4",
            "dataset": "syn_b4",
            "method": "mst",
            "fold": 0,
            "n_frac": 1.0,
            "seed": 1,
            "eps": 0.5,
            # Seed 1 connects N1 even though reference payload omitted it
            "edges": [["X", "N1"], ["Z", "Y"]],
        },
        {
            "run_id": "e2_B4_syn_e0p5_s0_privci_mst",
            "experiment": "e2",
            "benchmark": "B4",
            "dataset": "syn_b4",
            "method": "privci_mst",
            "fold": 0,
            "n_frac": 1.0,
            "seed": 0,
            "eps": 0.5,
            "edges": [["X", "N1"], ["Z", "Y"]],
            "side": {"W1": "L", "N1": "L"},
        },
    ]

    con_paths = plot_consensus_graph(
        structures,
        dataset="syn_b4",
        methods=("mst", "privci_mst"),
        eps_values=(0.5,),
        out_dir=tmp_path / "consensus",
    )
    assert len(con_paths) == 2
    for p in con_paths:
        assert p.is_file() and p.stat().st_size > 0

    str_paths = plot_structure_panels(
        structures,
        dataset="syn_b4",
        seed=0,
        eps=0.5,
        out_dir=tmp_path / "structures",
    )
    assert len(str_paths) == 2
    for p in str_paths:
        assert p.is_file() and p.stat().st_size > 0


def test_e8_b4_true_kl_and_mi_ratio_n_train_join(tmp_path: Path) -> None:
    """Verify E8 B4 true KL, _n{n_train} lookup, and MI ratio n_train join excluding +repair."""
    from privci_j.benchmarks.synthetic import b4_scenario_name
    from privci_j.experiments.e2 import run_e2
    from privci_j.plots.plot_dags import generate_dag_plots

    cfg = {
        "e2": {
            "methods": ["aim", "mst", "privci_mst", "mst+repair"],
            "eps": [1.0],
            "delta": 1e-9,
            "seeds": [0],
            "n_list": [200, 400],
            "scenarios": [{"a": 0.5, "b": 0.5, "c": 0.0, "m": 1, "k": 2, "d": 5}],
            "track_memory": False,
            "aim": {"degree": 2, "rounds": 6, "max_iters": 25, "max_model_size": 10.0},
            "mst": {"md_iters_select": 40, "md_iters_final": 60},
        },
        "e8": {
            "benchmark": "B4",
            "datasets": [],
            "eps": [1.0],
            "delta": 1e-9,
            "seeds": [0],
            "b4_n": 200,
            "b4_scenarios": [{"a": 0.5, "b": 0.5, "c": 0.0, "m": 1, "k": 2, "d": 5}],
            "track_memory": False,
            "aim": {"degree": 2, "rounds": 6, "max_iters": 25, "max_model_size": 10.0},
        },
        "output_dir": "results/journal_fast",
    }
    cfg_path = tmp_path / "e8_b4.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_dir = tmp_path / "res"

    spec = B4Spec(a=0.5, b=0.5, c=0.0, m=1, k=2, d=5)
    sc_name = b4_scenario_name(spec)
    run_e1(cfg_path, out_dir=out_dir, benchmark="B4", b4_scenarios=[spec], b4_n=200)
    run_e1(cfg_path, out_dir=out_dir, benchmark="B4", b4_scenarios=[spec], b4_n=400)
    run_e2(cfg_path, out_dir=out_dir)

    # Mock stale E9 fold=None structure JSON alongside B1 DAGs to ensure auto-discovery skips B5
    sdir = out_dir / "structures"
    (sdir / "e9_B5_b5_d50_fake.json").write_text(
        json.dumps(
            {
                "run_id": "e9_B5_b5_d50_fake",
                "experiment": "e9",
                "benchmark": "B5",
                "dataset": "b5_d50_k2_n300_c1",
                "method": "privbayes",
                "fold": None,
                "seed": 0,
                "dag_parents": {"A": [], "B": ["A"]},
            }
        ),
        encoding="utf-8",
    )

    e8_csv = run_e8(cfg_path, out_dir=out_dir, benchmark="B4")
    e8_df = pd.read_csv(e8_csv, encoding="utf-8")
    assert not e8_df[(e8_df["metric"] == "kl_exact") & (e8_df["metric_key"] == "true")].empty
    assert not e8_df[e8_df["metric"] == "jaccard_vs_unconstrained"].empty

    mi_df = pd.read_csv(out_dir / "e8_mi_ratios.csv", encoding="utf-8")
    assert "n_train" in mi_df.columns
    assert set(mi_df["n_train"].astype(int)) == {200, 400}
    assert "mst+repair" not in set(mi_df["method"])
    assert len(mi_df[mi_df["dataset"] == sc_name]) == 4  # 2 methods (mst, privci_mst) x 2 n_train

    # B5 fold=None must not break or appear in generate_dag_plots
    assert generate_dag_plots(out_dir, fold=1) == []


def test_separation_layout_and_per_panel_side_placement(tmp_path: Path) -> None:
    """Each partitioned panel must place nodes inside its own L/Z/R/Isolated bucket."""
    from privci_j.plots.plot_structures import (
        _panel_layout_for_payload,
        compute_separation_layout,
    )

    attrs = ["X", "Y", "Z1", "Z2", "WL1", "WL2", "WL3", "WL4", "WL5", "WR1", "ISO1"]
    x_set, y_set, z_set = {"X"}, {"Y"}, {"Z1", "Z2"}
    side_map = {
        "WL1": "L",
        "WL2": "L",
        "WL3": "L",
        "WL4": "L",
        "WL5": "L",
        "WR1": "R",
        "ISO1": "isolated",
    }
    pos = compute_separation_layout(attrs, x_set, y_set, z_set, side_map=side_map)

    assert pos["X"][0] < -2.0
    assert pos["Y"][0] > 2.0
    for i in range(1, 6):
        assert -2.2 <= pos[f"WL{i}"][0] <= -0.8
    assert 0.8 <= pos["WR1"][0] <= 2.2
    assert pos["Z1"][0] == 0.0 and pos["Z2"][0] == 0.0
    # Isolated node sits below Z nodes with clear vertical separation (no collision)
    assert pos["ISO1"][1] < min(pos["Z1"][1], pos["Z2"][1]) - 0.5
    # All coordinates are distinct
    assert len(set(pos.values())) == len(attrs)

    constraints = [{"name": "main", "X": ["X"], "Y": ["Y"], "Z": ["Z1"]}]
    cl_ci = {
        "run_id": "e1_B1_demo_f1_chow_liu_ci",
        "experiment": "e1",
        "benchmark": "B1",
        "dataset": "demo",
        "method": "chow_liu_ci",
        "fold": 1,
        "n_frac": 1.0,
        "seed": 0,
        "eps": None,
        "domain": {"X": 2, "Y": 2, "Z1": 2, "W1": 2},
        "constraints": constraints,
        "edges": [["Z1", "Y"], ["W1", "Y"], ["X", "Z1"]],
        "side": {"W1": "R"},
    }
    pmst = {
        "run_id": "e3_B1_demo_f1_nf1_e10_s0_privci_mst_sep",
        "experiment": "e3",
        "benchmark": "B1",
        "dataset": "demo",
        "method": "privci_mst",
        "fold": 1,
        "n_frac": 1.0,
        "seed": 0,
        "eps": 10.0,
        "domain": {"X": 2, "Y": 2, "Z1": 2, "W1": 2},
        "constraints": constraints,
        "edges": [["Z1", "Y"], ["X", "W1"], ["X", "Z1"]],
        "side": {"W1": "L"},
    }
    unc_mst = {
        "run_id": "e3_B1_demo_f1_nf1_e10_s0_mst_unconstrained",
        "experiment": "e3",
        "benchmark": "B1",
        "dataset": "demo",
        "method": "mst",
        "fold": 1,
        "n_frac": 1.0,
        "seed": 0,
        "eps": 10.0,
        "domain": {"X": 2, "Y": 2, "Z1": 2, "W1": 2},
        "constraints": constraints,
        "edges": [["X", "W1"], ["W1", "Y"], ["X", "Z1"]],
        "side": {},
    }

    all_nodes = ["X", "Y", "Z1", "W1"]
    ref_pos = compute_separation_layout(all_nodes, {"X"}, {"Y"}, {"Z1"}, side_map=cl_ci["side"])
    cl_pos, cl_part = _panel_layout_for_payload(all_nodes, {"X"}, {"Y"}, {"Z1"}, cl_ci, ref_pos)
    pm_pos, pm_part = _panel_layout_for_payload(all_nodes, {"X"}, {"Y"}, {"Z1"}, pmst, ref_pos)
    um_pos, um_part = _panel_layout_for_payload(all_nodes, {"X"}, {"Y"}, {"Z1"}, unc_mst, ref_pos)

    assert cl_part is True and cl_pos["W1"][0] > 0.75
    assert pm_part is True and pm_pos["W1"][0] < -0.75
    assert um_part is False and um_pos == ref_pos

    paths = plot_structure_panels(
        [unc_mst, pmst, cl_ci],
        dataset="demo",
        seed=0,
        eps=10.0,
        fold=1,
        out_dir=tmp_path / "structures",
    )
    assert len(paths) == 2
    for p in paths:
        assert p.is_file() and p.stat().st_size > 0
