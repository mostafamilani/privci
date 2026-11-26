"""Benchmark loaders and synthetic data generators for PrivCI journal experiments."""

from privci_j.benchmarks.real import (
    RealFoldData,
    load_real_domain,
    load_real_encoded,
    load_real_fold,
    resolve_dataset_dir,
    resolve_privci_root,
)
from privci_j.benchmarks.synthetic import (
    B4Spec,
    SyntheticBNModel,
    SyntheticBenchmarkData,
    b4_scenario_name,
    build_b4_model,
    default_b4_scenarios,
    generate_b4_dataset,
    parse_b4_spec,
)

__all__ = [
    "B4Spec",
    "RealFoldData",
    "SyntheticBNModel",
    "SyntheticBenchmarkData",
    "b4_scenario_name",
    "build_b4_model",
    "default_b4_scenarios",
    "generate_b4_dataset",
    "load_real_domain",
    "load_real_encoded",
    "load_real_fold",
    "parse_b4_spec",
    "resolve_dataset_dir",
    "resolve_privci_root",
]
