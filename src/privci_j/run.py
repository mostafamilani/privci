"""Unified CLI dispatcher for PrivCI journal experiments."""

from __future__ import annotations

import argparse
from typing import Sequence

from privci_j.experiments.common import parse_csv_list
from privci_j.experiments.e1 import run_e1
from privci_j.experiments.e2 import run_e2
from privci_j.experiments.e3 import run_e3
from privci_j.experiments.e4 import run_e4


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run PrivCI journal experiments (config-driven)."
    )
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=["e1", "e2", "e3", "e4"],
        help="Experiment ID to execute.",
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
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated seed list override (E2/E3/E4).",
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
    parser.add_argument(
        "--no-track-memory",
        action="store_true",
        help="Disable tracemalloc peak memory tracking (avoids JAX tracing overhead).",
    )
    args = parser.parse_args(argv)

    datasets = parse_csv_list(args.datasets)
    folds_raw = parse_csv_list(args.folds)
    folds = [int(f) for f in folds_raw] if folds_raw is not None else None
    track_memory_override = False if args.no_track_memory else None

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
    else:
        raise ValueError(f"Unsupported experiment: {args.experiment!r}.")


if __name__ == "__main__":
    main()
