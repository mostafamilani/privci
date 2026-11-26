"""Figure generation scripts for PrivCI journal experiments."""

from privci_j.plots.plot_certification import (
    generate_certification_plots,
    plot_ablation_rejections,
    plot_model_vs_table_cmi,
    plot_violation_rates,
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
from privci_j.plots.plot_e3 import (
    generate_e3_plots,
    plot_e3_boxplots,
    plot_e3_pareto,
    plot_e3_rho_n2,
)
from privci_j.plots.plot_price import (
    generate_price_plots,
    plot_dataset_waterfall,
    plot_price_summary,
)

__all__ = [
    "generate_certification_plots",
    "generate_crossover_plots",
    "generate_dag_plots",
    "generate_e3_plots",
    "generate_price_plots",
    "plot_ablation_rejections",
    "plot_crossover_curves",
    "plot_dag_comparison",
    "plot_dataset_waterfall",
    "plot_e3_boxplots",
    "plot_e3_pareto",
    "plot_e3_rho_n2",
    "plot_model_vs_table_cmi",
    "plot_price_summary",
    "plot_violation_rates",
    "plot_winner_heatmap",
]
