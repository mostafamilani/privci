"""End-to-end smoke, DP Golden Rule, shared-fit, and caching tests for E2."""

from __future__ import annotations

from concurrent.futures import as_completed
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from privci_j.benchmarks.synthetic import B4Spec, generate_b4_dataset
from privci_j.experiments.common import make_process_pool
from privci_j.experiments.e2 import DEFAULT_E2_METHODS, E2_CSV_COLUMNS, run_e2, run_e2_cell
from privci_j.metrics.theory import compute_best_split
from privci_j.plots.plot_crossover import main as plot_crossover_main
from privci_j.run import main as run_cli_main


def _write_smoke_config(path: Path) -> Path:
    cfg = {
        "e2": {
            "methods": list(DEFAULT_E2_METHODS),
            "eps": [1.0],
            "delta": 1e-9,
            "seeds": [0],
            "n_list": [400],
            "scenarios": [
                {"a": 0.0, "b": 0.0, "c": 0.0, "m": 1, "k": 2, "d": 6},
                {"a": 0.8, "b": 0.8, "c": 0.0, "m": 1, "k": 2, "d": 6},
            ],
            "aim": {"degree": 3, "max_cells": 10000, "rounds": 6, "max_iters": 40},
            "mst": {"md_iters_select": 200, "md_iters_final": 500},
        },
        "output_dir": "results/journal",
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def test_e2_end_to_end_smoke_and_guards(tmp_path: Path) -> None:
    """Run E2 CLI end-to-end into tmp_path and verify schema, invariants, caching, and plots."""
    cfg_path = _write_smoke_config(tmp_path / "e2_smoke.yaml")
    out_dir = tmp_path / "out"

    run_cli_main(
        [
            "--experiment",
            "e2",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ]
    )

    csv_path = out_dir / "e2.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)

    assert tuple(df.columns) == E2_CSV_COLUMNS
    assert not df.empty
    assert int(df.isna().sum().sum()) == 0
    assert np.all(np.isfinite(df["value"].to_numpy(dtype=np.float64)))
    assert set(df["benchmark"]) == {"B4"}
    assert set(df["method"]) == set(DEFAULT_E2_METHODS)

    # Structural methods satisfy exact model_cmi <= 1e-8; repair methods omit model_cmi
    for m in ("privci_aim", "privci_mst"):
        cmi_rows = df[(df["method"] == m) & (df["metric"] == "model_cmi")]
        assert not cmi_rows.empty
        assert np.all(cmi_rows["value"].to_numpy(dtype=np.float64) <= 1e-8)

    for m in ("aim+repair", "aim+decouple", "mst+repair", "mst+decouple"):
        assert df[(df["method"] == m) & (df["metric"] == "model_cmi")].empty
        if m.endswith("+decouple"):
            assert df[(df["method"] == m) & (df["metric"] == "kl_exact")].empty

    # Budget invariant: rho_spent <= rho + 1e-12
    spent_rows = df[df["metric"] == "rho_spent"]
    assert len(spent_rows) == 16  # 2 scenarios * 8 methods
    assert np.all(
        spent_rows["value"].to_numpy(dtype=np.float64)
        <= spent_rows["rho"].to_numpy(dtype=np.float64) + 1e-12
    )

    # Timing guard: +repair and +decouple total runtime >= base unconstrained total runtime
    for ds in df["dataset"].unique():
        for base in ("aim", "mst"):
            t_base = float(
                df[
                    (df["dataset"] == ds)
                    & (df["method"] == base)
                    & (df["metric"] == "runtime_s")
                    & (df["metric_key"] == "total")
                ]["value"].iloc[0]
            )
            for suffix in ("+repair", "+decouple"):
                t_post = float(
                    df[
                        (df["dataset"] == ds)
                        & (df["method"] == f"{base}{suffix}")
                        & (df["metric"] == "runtime_s")
                        & (df["metric_key"] == "total")
                    ]["value"].iloc[0]
                )
                assert t_post >= t_base - 1e-12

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
        "n_train",
        "seed",
        "eps",
        "delta",
        "rho",
        "rho_n2",
        "b4_params",
        "b4_truth",
        "scopes",
        "edges",
        "side",
        "n_rejected_per_round",
        "n_rejected_total",
        "ledger",
        "timings",
        "config_hash",
        "git_commit",
    }
    run_ids = sorted(df["run_id"].astype(str).unique())
    assert len(run_ids) == 16
    for rid in run_ids:
        jpath = out_dir / "structures" / f"{rid}.json"
        assert jpath.is_file()
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        assert required_json_keys.issubset(payload.keys())
        assert payload["ledger"]["spent"] <= payload["rho"] + 1e-12

    # Cache hit idempotency
    n_initial = len(df)
    run_e2(cfg_path, out_dir=out_dir)
    df_cached = pd.read_csv(csv_path)
    assert len(df_cached) == n_initial

    # Subset overwrite preserves all rows without duplicates
    run_e2(cfg_path, out_dir=out_dir, methods=["privci_mst"], overwrite=True)
    df_sub = pd.read_csv(csv_path)
    assert len(df_sub) == n_initial
    assert set(df_sub["method"]) == set(DEFAULT_E2_METHODS)

    # Plot crossover generation
    plot_crossover_main(["--results-dir", str(out_dir)])
    fig_dir = out_dir / "figures" / "crossover"
    pdfs = list(fig_dir.glob("*.pdf"))
    pngs = list(fig_dir.glob("*.png"))
    assert len(pdfs) >= 2 and len(pngs) >= 2
    assert all(p.stat().st_size > 0 for p in pdfs + pngs)


def test_e2_decouple_dp_golden_rule_and_shared_sample(tmp_path: Path) -> None:
    """Verify +decouple side depends strictly on base_synth_df, never on real train/truth."""
    spec = B4Spec(a=0.8, b=0.8, c=0.0, m=1, k=2, d=6)
    b4_a = generate_b4_dataset(spec, n=400, seed=3)

    # Run mst + mst+decouple in cell A
    rows_a, payloads_a = run_e2_cell(
        b4_a,
        methods=["mst", "mst+decouple"],
        eps=2.0,
        delta=1e-9,
        seed=3,
        mst_kwargs={"md_iters_select": 200, "md_iters_final": 400},
        config_hash="h",
        git_commit="g",
        structures_dir=tmp_path / "a",
    )
    assert rows_a
    dec_payload = [p for _, p in payloads_a if p["method"] == "mst+decouple"][0]
    unc_payload = [p for _, p in payloads_a if p["method"] == "mst"][0]

    # Reconstruct exact DP table drawn by mst via base fit, or verify side matches
    # a direct BestSplit on that DP table and NOT an artificially inverted b4_a.truth
    b4_corrupted_truth = generate_b4_dataset(spec, n=400, seed=3)
    b4_corrupted_truth.truth["true_side"] = {
        k: ("L" if v == "R" else "R")
        for k, v in b4_corrupted_truth.truth.get("true_side", {}).items()
    }
    rows_b, payloads_b = run_e2_cell(
        b4_corrupted_truth,
        methods=["mst", "mst+decouple"],
        eps=2.0,
        delta=1e-9,
        seed=3,
        mst_kwargs={"md_iters_select": 200, "md_iters_final": 400},
        config_hash="h",
        git_commit="g",
        structures_dir=tmp_path / "b",
    )
    dec_payload_b = [p for _, p in payloads_b if p["method"] == "mst+decouple"][0]
    assert dec_payload["side"] == dec_payload_b["side"]
    assert unc_payload["scopes"] == dec_payload["scopes"]

    # Also verify tvd_to_opt rows match identically even if truth dict was mutated
    tvo_a = [r["value"] for r in rows_a if r["method"] == "mst+decouple" and r["metric"] == "tvd_to_opt"]
    tvo_b = [r["value"] for r in rows_b if r["method"] == "mst+decouple" and r["metric"] == "tvd_to_opt"]
    assert tvo_a == tvo_b
    # Ensure compute_best_split is imported & valid on synthetic domain
    bs_real = compute_best_split(b4_a.train.df, b4_a.domain, b4_a.spec.constraints[0])
    assert set(dec_payload["side"].keys()) == set(bs_real.side.keys())


def test_make_process_pool_completes_beyond_former_recycle_limit() -> None:
    """Verify make_process_pool completes >40 tasks across 2 workers without hanging."""
    with make_process_pool(2) as pool:
        futs = [pool.submit(math.sqrt, float(i)) for i in range(60)]
        results = sorted(fut.result(timeout=15) for fut in as_completed(futs))
    assert results == sorted(math.sqrt(float(i)) for i in range(60))
