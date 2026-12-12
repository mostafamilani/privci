"""Figure generation scripts for PrivCI journal experiments."""

from privci_j.plots.plot_all import (
    PLOT_FAMILIES,
    generate_all_plots,
)
from privci_j.plots.plot_certification import (
    generate_certification_plots,
    plot_ablation_rejections,
    plot_model_vs_table_cmi,
    plot_violation_rates,
)
from privci_j.plots.plot_consensus import (
    generate_consensus_plots,
    plot_consensus_graph,
)
from privci_j.plots.plot_crossover import (
    generate_crossover_plots,
    plot_crossover_curves,
    plot_winner_heatmap,
)
from privci_j.plots.plot_dags import (
    generate_dag_plots,
    plot_dag_comparison,
)
from privci_j.plots.plot_data_quality import (
    generate_data_quality_plots,
    plot_e7_cmi_vs_eps,
    plot_e7_downstream_auc,
    plot_e7_tvd_to_clean,
)
from privci_j.plots.plot_e3 import (
    generate_e3_plots,
    plot_e3_boxplots,
    plot_e3_pareto,
    plot_e3_rho_n2,
)
from privci_j.plots.plot_e6 import (
    generate_e6_plots,
    plot_e6_metric_heatmap,
    plot_e6_win_tie_loss,
)
from privci_j.plots.plot_multi_ci import (
    generate_multi_ci_plots,
    plot_e5_admission_time,
    plot_e5_residual_cmi_vs_constraints,
    plot_e5_utility_vs_constraints,
)
from privci_j.plots.plot_price import (
    generate_price_plots,
    plot_dataset_waterfall,
    plot_price_summary,
)
from privci_j.plots.plot_runtime import (
    generate_runtime_plots,
    plot_admission_microbench,
    plot_aim_rejections_and_memory,
    plot_runtime_vs_constraints_and_n,
    plot_runtime_vs_dim,
)
from privci_j.plots.plot_selection import (
    generate_selection_plots,
    plot_e8_mi_ratio_hist,
    plot_e8_planned_vs_incremental,
    plot_e8_proxy_sides,
)
from privci_j.plots.plot_structures import (
    compute_dataset_layout,
    generate_structure_plots,
    plot_structure_panels,
)

__all__ = [
    "PLOT_FAMILIES",
    "compute_dataset_layout",
    "generate_all_plots",
    "generate_certification_plots",
    "generate_consensus_plots",
    "generate_crossover_plots",
    "generate_dag_plots",
    "generate_data_quality_plots",
    "generate_e3_plots",
    "generate_e6_plots",
    "generate_multi_ci_plots",
    "generate_price_plots",
    "generate_runtime_plots",
    "generate_selection_plots",
    "generate_structure_plots",
    "plot_ablation_rejections",
    "plot_admission_microbench",
    "plot_aim_rejections_and_memory",
    "plot_consensus_graph",
    "plot_crossover_curves",
    "plot_dag_comparison",
    "plot_dataset_waterfall",
    "plot_e3_boxplots",
    "plot_e3_pareto",
    "plot_e3_rho_n2",
    "plot_e5_admission_time",
    "plot_e5_residual_cmi_vs_constraints",
    "plot_e5_utility_vs_constraints",
    "plot_e6_metric_heatmap",
    "plot_e6_win_tie_loss",
    "plot_e7_cmi_vs_eps",
    "plot_e7_downstream_auc",
    "plot_e7_tvd_to_clean",
    "plot_e8_mi_ratio_hist",
    "plot_e8_planned_vs_incremental",
    "plot_e8_proxy_sides",
    "plot_model_vs_table_cmi",
    "plot_price_summary",
    "plot_runtime_vs_constraints_and_n",
    "plot_runtime_vs_dim",
    "plot_structure_panels",
    "plot_violation_rates",
    "plot_winner_heatmap",
]
