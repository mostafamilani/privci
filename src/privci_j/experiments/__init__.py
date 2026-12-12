"""Experiment runners for PrivCI journal studies."""

from privci_j.experiments.common import CSV_COLUMNS, build_synthesizer
from privci_j.experiments.e1 import (
    E1_CSV_COLUMNS,
    run_e1,
    run_e1_b4_scenario,
    run_e1_dataset_fold,
)
from privci_j.experiments.e2 import (
    DEFAULT_E2_METHODS,
    E2_CSV_COLUMNS,
    run_e2,
    run_e2_cell,
)
from privci_j.experiments.e3 import (
    DEFAULT_E3_METHODS,
    E3_CSV_COLUMNS,
    run_e3,
    run_e3_cell,
)
from privci_j.experiments.e4 import (
    DEFAULT_E4_METHODS,
    E4_CSV_COLUMNS,
    compute_e4_simulated_floors,
    run_e4,
    run_e4_cell,
)
from privci_j.experiments.e5 import (
    DEFAULT_E5_METHODS,
    E5_CSV_COLUMNS,
    run_e5,
    run_e5_cell,
)
from privci_j.experiments.e6 import (
    DEFAULT_E6_METRICS,
    aggregate_e6_summary,
    build_win_tie_loss_summary,
    compute_e6_wilcoxon,
    export_e6_latex_tables,
    holm_bonferroni,
    paired_wilcoxon_test,
    run_e6,
)
from privci_j.experiments.e7 import (
    DEFAULT_E7_METHODS,
    E7_CSV_COLUMNS,
    run_e7,
    run_e7_cell,
)
from privci_j.experiments.e8 import (
    E8_CSV_COLUMNS,
    collect_e8_mi_ratios,
    collect_e8_proxy_sides,
    run_e8,
    run_e8_planned_cell,
)
from privci_j.experiments.e9 import (
    DEFAULT_E9_METHODS,
    E9_CSV_COLUMNS,
    run_e9,
    run_e9_cell,
)

__all__ = [
    "CSV_COLUMNS",
    "DEFAULT_E2_METHODS",
    "DEFAULT_E3_METHODS",
    "DEFAULT_E4_METHODS",
    "DEFAULT_E5_METHODS",
    "DEFAULT_E6_METRICS",
    "DEFAULT_E7_METHODS",
    "DEFAULT_E9_METHODS",
    "E1_CSV_COLUMNS",
    "E2_CSV_COLUMNS",
    "E3_CSV_COLUMNS",
    "E4_CSV_COLUMNS",
    "E5_CSV_COLUMNS",
    "E7_CSV_COLUMNS",
    "E8_CSV_COLUMNS",
    "E9_CSV_COLUMNS",
    "aggregate_e6_summary",
    "build_synthesizer",
    "build_win_tie_loss_summary",
    "collect_e8_mi_ratios",
    "collect_e8_proxy_sides",
    "compute_e4_simulated_floors",
    "compute_e6_wilcoxon",
    "export_e6_latex_tables",
    "holm_bonferroni",
    "paired_wilcoxon_test",
    "run_e1",
    "run_e1_b4_scenario",
    "run_e1_dataset_fold",
    "run_e2",
    "run_e2_cell",
    "run_e3",
    "run_e3_cell",
    "run_e4",
    "run_e4_cell",
    "run_e5",
    "run_e5_cell",
    "run_e6",
    "run_e7",
    "run_e7_cell",
    "run_e8",
    "run_e8_planned_cell",
    "run_e9",
    "run_e9_cell",
]
