#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats


METRICS = [
    {
        "key": "kl",
        "label": "KL",
        "direction": "lower",
        "hyp_label": "H1-KL",
        "hyp_group": "H1",
    },
    {
        "key": "tvd",
        "label": "TVD",
        "direction": "lower",
        "hyp_label": "H1-TVD",
        "hyp_group": "H1",
    },
    {
        "key": "mst_proxy_mi_sum",
        "label": "Proxy MI sum",
        "direction": "lower",
        "hyp_label": "H1-QSUM",
        "hyp_group": "H1",
    },
    {
        "key": "cmi",
        "label": "CMI",
        "direction": "lower",
        "hyp_label": "H2-CMI",
        "hyp_group": "H2a",
    },
    {
        "key": "auc_lr",
        "label": "AUC",
        "direction": "higher",
        "hyp_label": "H3-AUC",
        "hyp_group": "H3",
    },
    {
        "key": "eo_lr",
        "label": "EO",
        "direction": "lower",
        "hyp_label": "H4-EO",
        "hyp_group": "H4",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate hypothesis test CSV/LaTeX tables from evaluation results."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/evaluation_all_no_w.csv"),
        help="Input evaluation CSV",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results"),
        help="Output directory for CSV/LaTeX artifacts",
    )
    parser.add_argument(
        "--method_privcig",
        type=str,
        default="PrivCI",
        help="PrivCI method name",
    )
    parser.add_argument(
        "--method_prefairg",
        type=str,
        default="PreFairG",
        help="PreFairG method name",
    )
    parser.add_argument(
        "--method_prefaire",
        type=str,
        default="PreFairE",
        help="PreFairE method name",
    )
    parser.add_argument(
        "--method_mst",
        type=str,
        default="MST",
        help="MST method name (for CMI vs MST in summary table)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level",
    )
    return parser.parse_args()


def _ensure_numeric(df: pd.DataFrame, cols: Iterable[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def resolve_method_name(df: pd.DataFrame, preferred: str, aliases: list[str] | None = None) -> str:
    aliases = aliases or []
    available = set(df["method"].dropna().unique().tolist())
    if preferred in available:
        return preferred
    for alt in aliases:
        if alt in available:
            return alt
    return preferred


def _paired_deltas(df: pd.DataFrame, method_a: str, method_b: str, metric: str, group_cols: list[str]) -> pd.Series:
    a = df[df["method"] == method_a][group_cols + [metric]].copy()
    b = df[df["method"] == method_b][group_cols + [metric]].copy()
    if a.empty or b.empty:
        return pd.Series(dtype=float)
    merged = a.merge(b, on=group_cols, suffixes=("_a", "_b"))
    if merged.empty:
        return pd.Series(dtype=float)
    return merged[f"{metric}_a"] - merged[f"{metric}_b"]


def _wilcoxon_p(deltas: pd.Series, alternative: str) -> float:
    vals = pd.to_numeric(deltas, errors="coerce").dropna().astype(float)
    if vals.size < 2:
        return float("nan")
    try:
        res = stats.wilcoxon(vals, alternative=alternative, zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return float("nan")


def _direction_alternatives(direction: str) -> tuple[str, str]:
    if direction == "higher":
        return "greater", "less"
    return "less", "greater"


def _format_delta(val: float) -> str:
    if not np.isfinite(val):
        return "nan"
    return f"{val:+.4f}"


def _format_p(val: float) -> str:
    if not np.isfinite(val):
        return "nan"
    return f"{val:.4g}"


def _aggregate_over_folds(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    cols = ["dataset", "epsilon", "method"]
    return (
        df.groupby(cols, as_index=False)[metrics]
        .mean()
        .reset_index(drop=True)
    )


def build_pairwise_tests(
    df: pd.DataFrame,
    method_a_actual: str,
    method_b_actual: str,
    method_a_label: str,
    method_b_label: str,
    metrics_cfg: list[dict],
    group_cols: list[str],
    alpha: float,
) -> pd.DataFrame:
    rows = []
    for m in metrics_cfg:
        key = m["key"]
        if key not in df.columns:
            continue
        deltas = _paired_deltas(df, method_a_actual, method_b_actual, key, group_cols)
        if deltas.empty:
            continue
        alt_better, alt_worse = _direction_alternatives(m["direction"])
        p_better = _wilcoxon_p(deltas, alt_better)
        p_worse = _wilcoxon_p(deltas, alt_worse)
        p_two = _wilcoxon_p(deltas, "two-sided")
        delta_mean = float(pd.to_numeric(deltas, errors="coerce").mean())
        conclusion = "No significant difference"
        if np.isfinite(p_better) and p_better < alpha:
            conclusion = "PrivCIG significantly better"
        elif np.isfinite(p_worse) and p_worse < alpha:
            conclusion = "PrivCIG significantly worse"

        rows.append(
            {
                "Hypothesis": m["hyp_label"],
                "Metric": m["label"],
                "Comparison": f"{method_a_label} vs {method_b_label}",
                "Delta_mean": delta_mean,
                "p_better_onesided": p_better,
                "p_worse_onesided": p_worse,
                "p_twosided": p_two,
                "n_units": int(pd.to_numeric(deltas, errors="coerce").dropna().shape[0]),
                "Conclusion": conclusion,
            }
        )
    return pd.DataFrame(rows)


def write_pairwise_latex(df: pd.DataFrame, out_path: Path) -> None:
    lines = []
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Pairwise hypothesis tests for PrivCI vs PreFair baselines on fold-aggregated units (dataset$\\times\\epsilon$, $n=20$). $\\Delta=\\text{PrivCI}-\\text{baseline}$. For lower-is-better metrics (KL, TVD, CMI, EO, Proxy MI sum), \\textit{better} uses one-sided Wilcoxon ($\\Delta<0$). For AUC, \\textit{better} uses one-sided Wilcoxon ($\\Delta>0$).}"
    )
    lines.append("\\begin{tabular}{lllrrcl}")
    lines.append("\\hline")
    lines.append("Hyp. & Metric & Comparison & $\\Delta$ & $p$-value & $n$ & Decision \\")
    lines.append("\\hline")
    for _, row in df.iterrows():
        lines.append(
            f"{row['Hypothesis']} & {row['Metric']} & {row['Comparison']} & "
            f"{_format_delta(row['Delta_mean'])} & {_format_p(row['p_better_onesided'])} & {int(row['n_units'])} & {row['Conclusion']} \\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    out_path.write_text("\n".join(lines))


def build_summary_table(
    df: pd.DataFrame,
    method_privcig_actual: str,
    method_privcig_label: str,
    method_prefairg_actual: str,
    method_prefairg_label: str,
    method_prefaire_actual: str,
    method_prefaire_label: str,
    method_mst_actual: str,
    method_mst_label: str,
    metrics_cfg: list[dict],
    alpha: float,
) -> str:
    lines = []
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Hypothesis tests on fold-aggregated units (dataset$\\times\\epsilon$; $n=20$). $\\Delta$ denotes mean(PrivCI$-$baseline) except for H2b where the named method is compared to MST. One-sided paired Wilcoxon tests are used for \\\"not worse\\\" claims; H2a uses two-sided paired Wilcoxon.}"
    )
    lines.append("\\label{tab:hypothesis-tests}")
    lines.append("\\begin{tabular}{lllrrcl}")
    lines.append("\\hline")
    lines.append("Hyp. & Metric & Comparison & $\\Delta$ & $p$-value & $n$ & Decision \\")
    lines.append("\\hline")

    group_cols = ["dataset", "epsilon"]

    for m in metrics_cfg:
        key = m["key"]
        if key not in df.columns:
            continue

        # H2a (CMI): two-sided similarity
        if m["hyp_group"] == "H2a":
            for base_actual, base_label in (
                (method_prefairg_actual, method_prefairg_label),
                (method_prefaire_actual, method_prefaire_label),
            ):
                deltas = _paired_deltas(df, method_privcig_actual, base_actual, key, group_cols)
                p_two = _wilcoxon_p(deltas, "two-sided")
                decision = "Similar (n.s.)" if (np.isfinite(p_two) and p_two >= alpha) else "Different"
                lines.append(
                    f"H2a & {m['label']} & {method_privcig_label} vs {base_label} & "
                    f"{_format_delta(float(pd.to_numeric(deltas, errors='coerce').mean()))} & {_format_p(p_two)} & "
                    f"{int(pd.to_numeric(deltas, errors='coerce').dropna().shape[0])} & {decision} \\")
            # H2b: compare against MST (lower-is-better)
            for method_actual, method_label in (
                (method_privcig_actual, method_privcig_label),
                (method_prefairg_actual, method_prefairg_label),
                (method_prefaire_actual, method_prefaire_label),
            ):
                deltas = _paired_deltas(df, method_actual, method_mst_actual, key, group_cols)
                p_better = _wilcoxon_p(deltas, "less")
                decision = "Lower than MST" if (np.isfinite(p_better) and p_better < alpha) else "Not lower than MST"
                lines.append(
                    f"H2b & {m['label']} & {method_label} vs {method_mst_label} & "
                    f"{_format_delta(float(pd.to_numeric(deltas, errors='coerce').mean()))} & {_format_p(p_better)} & "
                    f"{int(pd.to_numeric(deltas, errors='coerce').dropna().shape[0])} & {decision} \\")
            continue

        # H1/H3/H4: not worse tests
        alt_better, alt_worse = _direction_alternatives(m["direction"])
        for base_actual, base_label in (
            (method_prefairg_actual, method_prefairg_label),
            (method_prefaire_actual, method_prefaire_label),
        ):
            deltas = _paired_deltas(df, method_privcig_actual, base_actual, key, group_cols)
            p_worse = _wilcoxon_p(deltas, alt_worse)
            decision = "Not worse" if (np.isfinite(p_worse) and p_worse >= alpha) else "Worse"
            lines.append(
                f"{m['hyp_group']} & {m['label']} & {method_privcig_label} vs {base_label} & "
                f"{_format_delta(float(pd.to_numeric(deltas, errors='coerce').mean()))} & {_format_p(p_worse)} & "
                f"{int(pd.to_numeric(deltas, errors='coerce').dropna().shape[0])} & {decision} \\")

    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def build_per_dataset_tables(
    df: pd.DataFrame,
    method_privcig_actual: str,
    method_privcig_label: str,
    method_prefairg_actual: str,
    method_prefairg_label: str,
    method_prefaire_actual: str,
    method_prefaire_label: str,
    metrics_cfg: list[dict],
    alpha: float,
    out_path: Path,
) -> None:
    lines = []
    datasets = sorted(df["dataset"].dropna().unique().tolist())
    group_cols = ["dataset", "epsilon", "fold"]

    for ds in datasets:
        ds_df = df[df["dataset"] == ds].copy()
        lines.append("\\begin{table}[ht]")
        lines.append("\\centering")
        lines.append("\\renewcommand{\\arraystretch}{1}")
        lines.append("\\setlength{\\tabcolsep}{3mm}")
        lines.append("\\resizebox{\\textwidth}{!}{")
        lines.append("\\normalsize")
        lines.append("\\begin{tabular}{lccc|ccc}")
        lines.append("\\toprule")
        lines.append(
            f"\\multirow{{2}}{{*}}{{\\textbf{{Metric}}}} & \\multicolumn{{3}}{{c|}}{{\\textbf{{{method_privcig_label} vs {method_prefairg_label}}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{{method_privcig_label} vs {method_prefaire_label}}}}} \\")
        lines.append("\\cmidrule{2-7}")
        lines.append(" & \\textbf{$\\Delta$} & \\textbf{$p_{\\text{better}}$} & \\textbf{Result} & \\textbf{$\\Delta$} & \\textbf{$p_{\\text{better}}$} & \\textbf{Result} \\")
        lines.append("\\midrule")

        for m in metrics_cfg:
            key = m["key"]
            if key not in ds_df.columns:
                continue

            deltas_g = _paired_deltas(ds_df, method_privcig_actual, method_prefairg_actual, key, group_cols)
            deltas_e = _paired_deltas(ds_df, method_privcig_actual, method_prefaire_actual, key, group_cols)

            alt_better, _ = _direction_alternatives(m["direction"])
            p_g = _wilcoxon_p(deltas_g, alt_better)
            p_e = _wilcoxon_p(deltas_e, alt_better)

            delta_g = float(pd.to_numeric(deltas_g, errors="coerce").mean())
            delta_e = float(pd.to_numeric(deltas_e, errors="coerce").mean())

            res_g = "Better" if (np.isfinite(p_g) and p_g < alpha) else "NS"
            res_e = "Better" if (np.isfinite(p_e) and p_e < alpha) else "NS"

            lines.append(
                f"{m['label']}  & {_format_delta(delta_g)} & {_format_p(p_g)} & {res_g} & "
                f"{_format_delta(delta_e)} & {_format_p(p_e)} & {res_e} \\")

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("}")
        lines.append(
            f"\\caption{{{ds.capitalize()} dataset: one-sided paired Wilcoxon tests on fold-level paired units ($n=20$). $\\Delta=\\text{{PrivCI}}-\\text{{baseline}}$.}}"
        )
        lines.append(f"\\label{{tab:hyp_{ds}}}")
        lines.append("\\end{table}")
        lines.append("")

    out_path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)

    metric_keys = [m["key"] for m in METRICS]
    _ensure_numeric(df, metric_keys + ["epsilon"])

    args.output_dir.mkdir(parents=True, exist_ok=True)

    method_privcig_label = args.method_privcig
    method_prefairg_label = args.method_prefairg
    method_prefaire_label = args.method_prefaire
    method_mst_label = args.method_mst

    method_privcig_actual = resolve_method_name(df, method_privcig_label, ["PrivCIG"])
    method_prefairg_actual = resolve_method_name(df, method_prefairg_label)
    method_prefaire_actual = resolve_method_name(df, method_prefaire_label)
    method_mst_actual = resolve_method_name(df, method_mst_label)

    # Pairwise tests on fold-aggregated units (dataset x epsilon)
    df_agg = _aggregate_over_folds(df, metric_keys)

    pairwise = pd.concat(
        [
            build_pairwise_tests(
                df_agg,
                method_privcig_actual,
                method_prefairg_actual,
                method_privcig_label,
                method_prefairg_label,
                METRICS,
                ["dataset", "epsilon"],
                args.alpha,
            ),
            build_pairwise_tests(
                df_agg,
                method_privcig_actual,
                method_prefaire_actual,
                method_privcig_label,
                method_prefaire_label,
                METRICS,
                ["dataset", "epsilon"],
                args.alpha,
            ),
        ],
        ignore_index=True,
    )
    pairwise_csv = args.output_dir / "hypothesis_tests_privcig_vs_prefair.csv"
    pairwise.to_csv(pairwise_csv, index=False)

    pairwise_tex = args.output_dir / "hypothesis_tests_privcig_vs_prefair.tex"
    write_pairwise_latex(pairwise, pairwise_tex)

    # Summary hypothesis table (fold-aggregated units)
    summary_tex = args.output_dir / "hypothesis_tests_table.tex"
    summary_tex.write_text(
        build_summary_table(
            df_agg,
            method_privcig_actual,
            method_privcig_label,
            method_prefairg_actual,
            method_prefairg_label,
            method_prefaire_actual,
            method_prefaire_label,
            method_mst_actual,
            method_mst_label,
            METRICS,
            args.alpha,
        )
    )

    # Per-dataset fold-level comparisons (dataset x epsilon x fold)
    per_ds_dir = args.output_dir / "hypothesis_tests_per_dataset"
    per_ds_dir.mkdir(parents=True, exist_ok=True)
    per_ds_fold_dir = args.output_dir / "hypothesis_tests_per_dataset_foldlevel"
    per_ds_fold_dir.mkdir(parents=True, exist_ok=True)

    for ds in sorted(df["dataset"].dropna().unique().tolist()):
        ds_df = df[df["dataset"] == ds].copy()
        ds_agg = _aggregate_over_folds(ds_df, metric_keys)

        ds_pairwise = pd.concat(
            [
                build_pairwise_tests(
                    ds_agg,
                    method_privcig_actual,
                    method_prefairg_actual,
                    method_privcig_label,
                    method_prefairg_label,
                    METRICS,
                    ["dataset", "epsilon"],
                    args.alpha,
                ),
                build_pairwise_tests(
                    ds_agg,
                    method_privcig_actual,
                    method_prefaire_actual,
                    method_privcig_label,
                    method_prefaire_label,
                    METRICS,
                    ["dataset", "epsilon"],
                    args.alpha,
                ),
            ],
            ignore_index=True,
        )
        ds_pairwise.insert(0, "dataset", ds)
        ds_pairwise.to_csv(per_ds_dir / f"{ds}_hypothesis_tests_privcig_vs_prefair.csv", index=False)

        ds_fold_pairwise = pd.concat(
            [
                build_pairwise_tests(
                    ds_df,
                    method_privcig_actual,
                    method_prefairg_actual,
                    method_privcig_label,
                    method_prefairg_label,
                    METRICS,
                    ["dataset", "epsilon", "fold"],
                    args.alpha,
                ),
                build_pairwise_tests(
                    ds_df,
                    method_privcig_actual,
                    method_prefaire_actual,
                    method_privcig_label,
                    method_prefaire_label,
                    METRICS,
                    ["dataset", "epsilon", "fold"],
                    args.alpha,
                ),
            ],
            ignore_index=True,
        )
        ds_fold_pairwise.insert(0, "dataset", ds)
        ds_fold_pairwise.to_csv(
            per_ds_fold_dir / f"{ds}_hypothesis_tests_privcig_vs_prefair_foldlevel.csv",
            index=False,
        )

    # Combined per-dataset CSVs
    all_ds_pairwise = pd.concat(
        [
            pd.read_csv(p) for p in sorted(per_ds_dir.glob("*_hypothesis_tests_privcig_vs_prefair.csv"))
        ],
        ignore_index=True,
    )
    all_ds_pairwise.to_csv(per_ds_dir / "all_datasets_hypothesis_tests_privcig_vs_prefair.csv", index=False)

    all_ds_fold_pairwise = pd.concat(
        [
            pd.read_csv(p) for p in sorted(per_ds_fold_dir.glob("*_hypothesis_tests_privcig_vs_prefair_foldlevel.csv"))
        ],
        ignore_index=True,
    )
    all_ds_fold_pairwise.to_csv(
        per_ds_fold_dir / "all_datasets_hypothesis_tests_privcig_vs_prefair_foldlevel.csv",
        index=False,
    )

    # Per-dataset LaTeX tables (fold-level)
    build_per_dataset_tables(
        df,
        method_privcig_actual,
        method_privcig_label,
        method_prefairg_actual,
        method_prefairg_label,
        method_prefaire_actual,
        method_prefaire_label,
        METRICS,
        args.alpha,
        args.output_dir / "tables.tex",
    )

    print(f"Saved: {pairwise_csv}")
    print(f"Saved: {pairwise_tex}")
    print(f"Saved: {summary_tex}")
    print(f"Saved per-dataset tables: {args.output_dir / 'tables.tex'}")


if __name__ == "__main__":
    main()
