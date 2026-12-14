"""Unified figure generator across all PrivCI journal plot families."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

from privci_j.plots.plot_certification import generate_certification_plots
from privci_j.plots.plot_consensus import generate_consensus_plots
from privci_j.plots.plot_crossover import generate_crossover_plots
from privci_j.plots.plot_dags import generate_dag_plots
from privci_j.plots.plot_data_quality import generate_data_quality_plots
from privci_j.plots.plot_e3 import generate_e3_plots
from privci_j.plots.plot_e6 import generate_e6_plots
from privci_j.plots.plot_multi_ci import generate_multi_ci_plots
from privci_j.plots.plot_price import generate_price_plots
from privci_j.plots.plot_runtime import generate_runtime_plots
from privci_j.plots.plot_selection import generate_selection_plots
from privci_j.plots.plot_structures import generate_structure_plots
from privci_j.plots.style import apply_pub_rc, set_paper_mode

PLOT_FAMILIES: tuple[str, ...] = (
    "price",
    "crossover",
    "e3",
    "certification",
    "dags",
    "multi_ci",
    "e6",
    "data_quality",
    "selection",
    "structures",
    "consensus",
    "runtime",
)


def generate_all_plots(
    results_dir: str | Path = "results/journal",
    *,
    families: Sequence[str] | None = None,
    config_path: str | Path | None = None,
    paper: bool = False,
) -> dict[str, list[Path]]:
    """Run all (or selected) plot families, skipping families whose inputs are absent."""
    res_dir = Path(results_dir)
    selected = (
        [str(f).strip().lower() for f in families]
        if families is not None
        else list(PLOT_FAMILIES)
    )
    unknown = [f for f in selected if f not in PLOT_FAMILIES]
    if unknown:
        raise ValueError(f"Unknown plot family/families {unknown}; expected {PLOT_FAMILIES}.")

    set_paper_mode(paper)
    apply_pub_rc(paper=paper)
    try:
        dispatch: dict[str, Callable[[], list[Path]]] = {
            "price": lambda: generate_price_plots(res_dir) if (res_dir / "e1.csv").is_file() else [],
            "crossover": lambda: generate_crossover_plots(res_dir) if (res_dir / "e2.csv").is_file() else [],
            "e3": lambda: generate_e3_plots(res_dir) if (res_dir / "e3.csv").is_file() else [],
            "certification": lambda: generate_certification_plots(res_dir) if (res_dir / "e4.csv").is_file() else [],
            "dags": lambda: generate_dag_plots(res_dir) if (res_dir / "structures").is_dir() else [],
            "multi_ci": lambda: generate_multi_ci_plots(res_dir) if (res_dir / "e5.csv").is_file() else [],
            "e6": lambda: generate_e6_plots(res_dir)
            if ((res_dir / "e6_wilcoxon.csv").is_file() or (res_dir / "e6_summary.csv").is_file())
            else [],
            "data_quality": lambda: generate_data_quality_plots(res_dir) if (res_dir / "e7.csv").is_file() else [],
            "selection": lambda: generate_selection_plots(res_dir)
            if (
                (res_dir / "e8.csv").is_file()
                or (res_dir / "e8_mi_ratios.csv").is_file()
                or (res_dir / "e8_proxy_sides.csv").is_file()
            )
            else [],
            "structures": lambda: generate_structure_plots(res_dir, config_path=config_path)
            if (res_dir / "structures").is_dir()
            else [],
            "consensus": lambda: generate_consensus_plots(res_dir)
            if (res_dir / "structures").is_dir()
            else [],
            "runtime": lambda: generate_runtime_plots(res_dir) if (res_dir / "e9.csv").is_file() else [],
        }

        results: dict[str, list[Path]] = {}
        for fam in selected:
            paths = dispatch[fam]()
            results[fam] = paths
            if paths:
                print(f"[OK] {fam}: generated {len(paths)} files")
            else:
                print(f"[SKIP] {fam}: missing or empty inputs")
        return results
    finally:
        set_paper_mode(False)
        apply_pub_rc(paper=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate all PrivCI journal figure families.")
    parser.add_argument("--results-dir", type=str, default="results/journal")
    parser.add_argument(
        "--families",
        type=str,
        default=None,
        help=f"Optional comma-separated subset from {PLOT_FAMILIES}.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional journal YAML config for real-MI edge widths in plot_structures.",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Enable compact camera-ready paper mode (omits redundant bold suptitles).",
    )
    args = parser.parse_args(argv)

    families = (
        [f.strip() for f in args.families.split(",") if f.strip()]
        if args.families
        else None
    )
    generate_all_plots(
        args.results_dir,
        families=families,
        config_path=args.config,
        paper=bool(args.paper),
    )


if __name__ == "__main__":
    main()
