"""Evaluation metrics and theory diagnostics for PrivCI journal experiments."""

from privci_j.metrics.constraint import (
    ci_test_pvalue,
    cmi_floor_asymptotic,
    cmi_floor_simulated,
    evaluate_constraints,
    model_cmi,
    table_cmi,
)
from privci_j.metrics.downstream import DownstreamResult, evaluate_downstream
from privci_j.metrics.fidelity import (
    build_opt_repair_reference,
    kl_exact,
    sample_kway_scopes,
    tvd,
    tvd_k,
    tvd_to_clean,
    tvd_to_opt,
    workload_error,
)
from privci_j.metrics.structure import (
    edges_from_structure,
    jaccard_edges,
    summarize_structure,
    tree_mi_sum,
)
from privci_j.metrics.theory import (
    BestSplit,
    BestSplitResult,
    bestsplit_waterfall,
    bestsplit_waterfall_model,
    compute_best_split,
    compute_best_split_model,
    structural_cost,
    tree_structural_cost,
)

__all__ = [
    "BestSplit",
    "BestSplitResult",
    "DownstreamResult",
    "bestsplit_waterfall",
    "bestsplit_waterfall_model",
    "build_opt_repair_reference",
    "ci_test_pvalue",
    "cmi_floor_asymptotic",
    "cmi_floor_simulated",
    "compute_best_split",
    "compute_best_split_model",
    "edges_from_structure",
    "evaluate_constraints",
    "evaluate_downstream",
    "jaccard_edges",
    "kl_exact",
    "model_cmi",
    "sample_kway_scopes",
    "structural_cost",
    "summarize_structure",
    "table_cmi",
    "tree_mi_sum",
    "tree_structural_cost",
    "tvd",
    "tvd_k",
    "tvd_to_clean",
    "tvd_to_opt",
    "workload_error",
]
