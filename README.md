# PrivCI: Fairness-Constrained Differentially Private Data Synthesis

> **Journal version (branch `journal`):** see [docs/JOURNAL_EXPERIMENTS.md](docs/JOURNAL_EXPERIMENTS.md) for the experiment plan and implementation guide.

This repository contains the experimental pipeline for fairness-constrained differentially private synthetic data generation, including:

- preprocessing and discretization
- synthetic data generation (MST, PreFair variants, PrivCIG, PrivCIR)
- evaluation (fidelity, conditional independence/fairness, utility)
- plotting and hypothesis-testing scripts used for paper artifacts

## Repository Structure

- `src/privci/preprocess.py`: dataset preparation and stratified CV split creation
- `src/privci/generate.py`: synthetic data generation for all configured methods
- `src/privci/evaluate-all.py`: unified evaluation pipeline
- `src/scripts/`: plotting and table-generation scripts
- `config/`: experiment configurations
- `data/`: datasets and generated synthetic files
- `results/`: output CSVs, plots, and paper tables

## What Is Published In Git

To keep the repository lightweight and reproducible, only the minimum required inputs and code are committed.

Included:
- source code in `src/`
- configs in `config/`
- runner and dependency files at repository root
- raw dataset source files:
  - `data/adult/adult.csv`
  - `data/compas/compas.csv`
  - `data/dutch/dutch.arff` and `data/dutch/dutch.csv`
  - `data/german/german.csv`
  - `data/law/law.csv`

Excluded (regeneratable or large):
- generated fold files (`*-train.csv`, `*-test.csv`)
- generated synthetic datasets (`*-mst-*`, `*-prefair*`, `*-privcig*`, `*-privcir*`)
- preprocessing outputs (`*_encoded.csv`, `domain.json`, `column_mappings.json`)
- `results/` and `logs/`
- local media/paper files at repo root

## Environment Setup

Tested on Linux with Python 3.10+.

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements-publish.txt
```

3. Set import path (required for module execution):

```bash
export PYTHONPATH=src
```

## End-to-End Workflow

The main workflow has 3 core stages:

1. Preprocess
2. Generate synthetic data
3. Evaluate

### 1) Preprocess datasets

Creates encoded data, domain metadata, and fold files (`<dataset>-<fold>-train.csv`, `<dataset>-<fold>-test.csv`).

```bash
PYTHONPATH=src python -m privci.preprocess --dataset all --config config/config.no_w.yaml --seed 42
```

Notes:
- Use `--dataset adult` (or any dataset key) for a single dataset.
- `--dataset` also accepts comma-separated values.
- If `data/<dataset>/<dataset>.csv` is missing and an ARFF exists, preprocessing auto-converts ARFF to CSV.

### 2) Generate synthetic datasets

Runs configured methods and writes files such as `adult-1-privcig-e1.csv`.

```bash
PYTHONPATH=src python -m privci.generate --dataset all --config config/config.no_w.yaml --seed 42
```

### 3) Evaluate fidelity/fairness/utility

Produces a unified CSV for downstream analysis.

```bash
PYTHONPATH=src python src/privci/evaluate-all.py --config config/config.no_w.yaml --out results/evaluation_all_no_w.csv
```

Optional overrides:

```bash
PYTHONPATH=src python src/privci/evaluate-all.py \
  --config config/config.no_w.yaml \
  --datasets adult compas \
  --eps 1 5 \
  --cv 5 \
  --out results/evaluation_subset.csv
```

## Post-Processing for Paper Artifacts

### Hypothesis-test tables

```bash
python src/scripts/generate_hypothesis_tables.py \
  --input results/evaluation_all_no_w.csv \
  --output_dir results
```

### Pareto plots (CMI vs AUC)

```bash
python src/scripts/plot_pareto_fairness_utility.py \
  --input results/evaluation_all_no_w.csv \
  --output_dir results/plots_pareto
```

### Boxplots by epsilon

```bash
python src/scripts/plot_boxplots_by_epsilon.py \
  --input results/evaluation_all_no_w.csv \
  --output_dir results/plots_boxplots
```

### Tree diagnostics and comparisons

```bash
python src/scripts/plot_chow_liu_trees.py --data_dir data --output_dir results/plots_trees
python src/scripts/plot_tree_method_comparison.py
python src/scripts/plot_story_adult_compas.py
python src/scripts/summarize_tree_fairness_examples.py
```

## Configurations

Common presets:

- `config/config.yaml`: baseline configuration
- `config/config.no_w.yaml`: excludes Wasserstein in evaluation distance list
- `config/config.fast.yaml`: smaller/faster variant for quick experimentation
- `config/config.fix_e5_proxy.yaml`: focused variant used for epsilon-5 proxy fixes

## Method Naming

In code/results you may see `PrivCIG`; this corresponds to **PrivCI** in the paper narrative.

## Quick Smoke Test (single dataset)

```bash
PYTHONPATH=src python -m privci.preprocess --dataset adult --config config/config.fast.yaml --seed 42
PYTHONPATH=src python -m privci.generate --dataset adult --config config/config.fast.yaml --seed 42
PYTHONPATH=src python src/privci/evaluate-all.py --config config/config.fast.yaml --datasets adult --out results/eval_smoke.csv
```

## Reproducibility Notes

- Keep `--seed` fixed (default 42 in core scripts).
- Keep `CV` and `EPS` fixed in config files for direct comparability.
- Most scripts are deterministic given fixed folds and seed, except expected DP randomness.

## Troubleshooting

- Import errors like `No module named privci`:
  - ensure `PYTHONPATH=src` is set.
- Missing fold files during generation/evaluation:
  - run preprocessing first.
- Missing method outputs during evaluation:
  - verify method is enabled in config and generation completed.

## License

No license file is currently included. Add a license before public release (for example, MIT, BSD-3-Clause, or Apache-2.0).

## Paper

If you use this code, please cite:

Naeim Ghahramanpour and Mostafa Milani. "Structure Selection for Fairness-Constrained Differentially Private Data Synthesis." In *2026 IEEE 42nd International Conference on Data Engineering Workshops (ICDEW)*, Montreal, QC, Canada, May 4-8, 2026. IEEE, 2026. DOI: 10.1109/ICDEW71238.2026.00012.

```bibtex
@inproceedings{ghahramanpour2026privci,
  author    = {Naeim Ghahramanpour and Mostafa Milani},
  title     = {Structure Selection for Fairness-Constrained Differentially Private Data Synthesis},
  booktitle = {2026 IEEE 42nd International Conference on Data Engineering Workshops (ICDEW)},
  year      = {2026},
  address   = {Montreal, QC, Canada},
  month     = {May},
  doi       = {10.1109/ICDEW71238.2026.00012},
  publisher = {IEEE}
}
```
