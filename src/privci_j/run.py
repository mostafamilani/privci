"""Unified CLI dispatcher for PrivCI journal experiments."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from privci_j.constraints import load_journal_config
from privci_j.experiments.common import (
    parse_csv_list,
    resolve_config_path,
    resolve_out_dir,
)
from privci_j.experiments.e1 import run_e1
from privci_j.experiments.e2 import run_e2
from privci_j.experiments.e3 import run_e3
from privci_j.experiments.e4 import run_e4
from privci_j.experiments.e5 import run_e5
from privci_j.experiments.e6 import run_e6
from privci_j.experiments.e7 import run_e7
from privci_j.experiments.e8 import run_e8
from privci_j.experiments.e9 import run_e9
from privci_j.plots.plot_all import generate_all_plots


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run PrivCI journal experiments (config-driven)."
    )
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "all"],
        help="Experiment ID to execute (or 'all' in dependency order e1..e9).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/journal/fast.yaml",
        help="Path to journal YAML config (e.g. config/journal/fast.yaml).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory override (defaults to config output_dir or results/journal).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="B1",
        choices=["B1", "B4", "b1", "b4", "all"],
        help="Benchmark suite for E1 (B1, B4, or all; default: B1).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Optional comma-separated dataset subset override (E1 B1).",
    )
    parser.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Optional comma-separated fold list override (E1 B1).",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Optional comma-separated B4 scenario names (E2).",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=None,
        help="Optional comma-separated method subset override (E2).",
    )
    parser.add_argument(
        "--eps",
        type=str,
        default=None,
        help="Optional comma-separated epsilon list override (E2).",
    )
    parser.add_argument(
        "--n-list",
        type=str,
        default=None,
        help="Optional comma-separated N list override (E2).",
    )
    parser.add_argument(
        "--n-fracs",
        type=str,
        default=None,
        help="Optional comma-separated n_frac list override (E3).",
    )
    parser.add_argument(
        "--n-constraints",
        type=str,
        default=None,
        help="Optional comma-separated constraint counts override (E5).",
    )
    parser.add_argument(
        "--e3-csv",
        type=str,
        default=None,
        help="Optional path to e3.csv input override (E6).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Significance level override for E6 Holm-Bonferroni tests.",
    )
    parser.add_argument(
        "--corruptions",
        type=str,
        default=None,
        help="Optional comma-separated B3 corruptions override (E7).",
    )
    parser.add_argument(
        "--strengths",
        type=str,
        default=None,
        help="Optional comma-separated B3 corruption strengths override (E7).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated seed list override (E2/E3/E4/E5/E7/E9).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes for supported experiments (default: 1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute runs even if cached outputs already exist.",
    )
    mem_group = parser.add_mutually_exclusive_group()
    mem_group.add_argument(
        "--track-memory",
        action="store_true",
        help="Enable tracemalloc peak memory tracking (opt-in for E9).",
    )
    mem_group.add_argument(
        "--no-track-memory",
        action="store_true",
        help="Disable tracemalloc peak memory tracking (avoids JAX tracing overhead).",
    )
    parser.add_argument(
        "--with-plots",
        action="store_true",
        help="Generate all available figure families after completing the experiment(s).",
    )
    args = parser.parse_args(argv)

    datasets = parse_csv_list(args.datasets)
    folds_raw = parse_csv_list(args.folds)
    folds = [int(f) for f in folds_raw] if folds_raw is not None else None
    track_memory_override: bool | None = None
    if args.track_memory:
        track_memory_override = True
    elif args.no_track_memory:
        track_memory_override = False

    if args.experiment == "e1":
        out_csv = run_e1(
            args.config,
            out_dir=args.out_dir,
            benchmark=args.benchmark,
            datasets=datasets,
            folds=folds,
            overwrite=args.overwrite,
        )
        print(f"E1 complete: {out_csv}")
    elif args.experiment == "e2":
        scenarios = parse_csv_list(args.scenarios)
        methods = parse_csv_list(args.methods)
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        n_raw = parse_csv_list(args.n_list)
        n_list = [int(n) for n in n_raw] if n_raw is not None else None
        seeds_raw = parse_csv_list(args.seeds)
        seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

        out_csv = run_e2(
            args.config,
            out_dir=args.out_dir,
            scenarios=scenarios,
            methods=methods,
            eps_list=eps_list,
            n_list=n_list,
            seeds=seeds,
            workers=int(args.workers),
            overwrite=args.overwrite,
            track_memory=track_memory_override,
        )
        print(f"E2 complete: {out_csv}")
    elif args.experiment == "e3":
        nf_raw = parse_csv_list(args.n_fracs)
        n_fracs = [float(nf) for nf in nf_raw] if nf_raw is not None else None
        methods = parse_csv_list(args.methods)
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        seeds_raw = parse_csv_list(args.seeds)
        seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

        out_csv = run_e3(
            args.config,
            out_dir=args.out_dir,
            datasets=datasets,
            folds=folds,
            n_fracs=n_fracs,
            methods=methods,
            eps_list=eps_list,
            seeds=seeds,
            workers=int(args.workers),
            overwrite=args.overwrite,
            track_memory=track_memory_override,
        )
        print(f"E3 complete: {out_csv}")
    elif args.experiment == "e4":
        methods = parse_csv_list(args.methods)
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        seeds_raw = parse_csv_list(args.seeds)
        seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

        out_csv = run_e4(
            args.config,
            out_dir=args.out_dir,
            datasets=datasets,
            folds=folds,
            methods=methods,
            eps_list=eps_list,
            seeds=seeds,
            workers=int(args.workers),
            overwrite=args.overwrite,
            track_memory=track_memory_override,
        )
        print(f"E4 complete: {out_csv}")
    elif args.experiment == "e5":
        nc_raw = parse_csv_list(args.n_constraints)
        n_constraints_list = [int(c) for c in nc_raw] if nc_raw is not None else None
        methods = parse_csv_list(args.methods)
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        seeds_raw = parse_csv_list(args.seeds)
        seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

        out_csv = run_e5(
            args.config,
            out_dir=args.out_dir,
            datasets=datasets,
            folds=folds,
            n_constraints_list=n_constraints_list,
            methods=methods,
            eps_list=eps_list,
            seeds=seeds,
            workers=int(args.workers),
            overwrite=args.overwrite,
            track_memory=track_memory_override,
        )
        print(f"E5 complete: {out_csv}")
    elif args.experiment == "e6":
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        out_csv = run_e6(
            args.config,
            out_dir=args.out_dir,
            e3_csv=args.e3_csv,
            datasets=datasets,
            eps_list=eps_list,
            alpha=args.alpha,
        )
        print(f"E6 complete: {out_csv}")
    elif args.experiment == "e7":
        corruptions = parse_csv_list(args.corruptions)
        strengths_raw = parse_csv_list(args.strengths)
        strengths = [float(s) for s in strengths_raw] if strengths_raw is not None else None
        methods = parse_csv_list(args.methods)
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        seeds_raw = parse_csv_list(args.seeds)
        seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

        out_csv = run_e7(
            args.config,
            out_dir=args.out_dir,
            datasets=datasets,
            corruptions=corruptions,
            strengths=strengths,
            folds=folds,
            methods=methods,
            eps_list=eps_list,
            seeds=seeds,
            workers=int(args.workers),
            overwrite=args.overwrite,
            track_memory=track_memory_override,
        )
        print(f"E7 complete: {out_csv}")
    elif args.experiment == "e8":
        scenarios = parse_csv_list(args.scenarios)
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        seeds_raw = parse_csv_list(args.seeds)
        seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

        raw_argv = list(sys.argv[1:] if argv is None else argv)
        has_bm_flag = any(a == "--benchmark" or a.startswith("--benchmark=") for a in raw_argv)
        eff_bm = args.benchmark if has_bm_flag else "all"

        out_csv = run_e8(
            args.config,
            out_dir=args.out_dir,
            benchmark=eff_bm,
            datasets=datasets,
            scenarios=scenarios,
            folds=folds,
            eps_list=eps_list,
            seeds=seeds,
            workers=int(args.workers),
            overwrite=args.overwrite,
            track_memory=track_memory_override,
        )
        print(f"E8 complete: {out_csv}")
    elif args.experiment == "e9":
        scenarios = parse_csv_list(args.scenarios)
        methods = parse_csv_list(args.methods)
        eps_raw = parse_csv_list(args.eps)
        eps_list = [float(e) for e in eps_raw] if eps_raw is not None else None
        seeds_raw = parse_csv_list(args.seeds)
        seeds = [int(s) for s in seeds_raw] if seeds_raw is not None else None

        out_csv = run_e9(
            args.config,
            out_dir=args.out_dir,
            scenarios=scenarios,
            methods=methods,
            eps_list=eps_list,
            seeds=seeds,
            workers=int(args.workers),
            overwrite=args.overwrite,
            track_memory=track_memory_override,
        )
        print(f"E9 complete: {out_csv}")
    elif args.experiment == "all":
        steps = (
            ("e1", lambda: run_e1(args.config, out_dir=args.out_dir, benchmark="all", overwrite=args.overwrite)),
            ("e2", lambda: run_e2(args.config, out_dir=args.out_dir, workers=int(args.workers), overwrite=args.overwrite, track_memory=track_memory_override)),
            ("e3", lambda: run_e3(args.config, out_dir=args.out_dir, workers=int(args.workers), overwrite=args.overwrite, track_memory=track_memory_override)),
            ("e4", lambda: run_e4(args.config, out_dir=args.out_dir, workers=int(args.workers), overwrite=args.overwrite, track_memory=track_memory_override)),
            ("e5", lambda: run_e5(args.config, out_dir=args.out_dir, workers=int(args.workers), overwrite=args.overwrite, track_memory=track_memory_override)),
            ("e6", lambda: run_e6(args.config, out_dir=args.out_dir, alpha=args.alpha)),
            ("e7", lambda: run_e7(args.config, out_dir=args.out_dir, workers=int(args.workers), overwrite=args.overwrite, track_memory=track_memory_override)),
            ("e8", lambda: run_e8(args.config, out_dir=args.out_dir, benchmark="all", workers=int(args.workers), overwrite=args.overwrite, track_memory=track_memory_override)),
            ("e9", lambda: run_e9(args.config, out_dir=args.out_dir, workers=int(args.workers), overwrite=args.overwrite, track_memory=track_memory_override)),
        )
        for step_name, step_fn in steps:
            out_csv = step_fn()
            print(f"{step_name.upper()} complete: {out_csv}")
    else:
        raise ValueError(f"Unsupported experiment: {args.experiment!r}.")

    if args.with_plots:
        cfg_path, repo_root = resolve_config_path(args.config)
        cfg = load_journal_config(cfg_path)
        resolved_out = resolve_out_dir(args.out_dir, cfg, repo_root)
        generate_all_plots(resolved_out, config_path=cfg_path)


if __name__ == "__main__":
    main()
