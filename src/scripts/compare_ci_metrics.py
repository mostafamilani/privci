#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

p = Path("results")
csv = p / "evaluate_adult.csv"
out = p / "analysis_ci"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv, dtype=str)

# coerce numeric for CI cols
for c in ["cmi", "chi2_p", "cmi_alt", "cmi_real_alt"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# Basic stats (guard empty series)
cols = [c for c in ["cmi", "cmi_alt", "cmi_real_alt", "chi2_p"] if c in df.columns]
stats_summary = {}
for c in cols:
    full = pd.to_numeric(df[c], errors="coerce")
    non_null = full.dropna()
    cnt = int(non_null.size)
    if cnt == 0:
        stats_summary[c] = {
            "count": 0, "mean": None, "std": None, "min": None, "median": None, "max": None,
            "pct_zero_or_nan": float((full.isna() | (full == 0)).mean())
        }
    else:
        stats_summary[c] = {
            "count": cnt,
            "mean": float(non_null.mean()),
            "std": float(non_null.std()),
            "min": float(non_null.min()),
            "median": float(non_null.median()),
            "max": float(non_null.max()),
            # compute pct zero or nan on full series (includes NaNs)
            "pct_zero_or_nan": float((full.isna() | (full == 0)).mean())
        }

# transform chi2_p to -log10(p) for numeric comparison (handle zeros and NaNs)
if "chi2_p" in df.columns:
    chi = pd.to_numeric(df["chi2_p"], errors="coerce")
    tiny = 1e-300
    chi_repl = chi.fillna(tiny).replace(0, tiny)
    df["_minus_log10_chi2p"] = -np.log10(chi_repl)

# correlations
corr = {}
for a in cols:
    for b in cols:
        if a == b:
            continue
        sa = pd.to_numeric(df[a], errors="coerce")
        sb = pd.to_numeric(df[b], errors="coerce")
        mask = sa.notna() & sb.notna()
        if mask.sum() >= 2:
            pear = stats.pearsonr(sa[mask], sb[mask])
            spear = stats.spearmanr(sa[mask], sb[mask])
            corr[f"{a}__vs__{b}"] = {
                "n": int(mask.sum()),
                "pearson_r": float(pear[0]),
                "pearson_p": float(pear[1]),
                "spearman_r": float(spear.correlation),
                "spearman_p": float(spear.pvalue)
            }

# Agreement of "independence" calls
# chi2 significance (True = dependent)
chi_sig = None
if "chi2_p" in df.columns:
    chi_sig = pd.to_numeric(df["chi2_p"], errors="coerce") < 0.05

# effect-size thresholds to test; treat cmi > t as "dependent"
thresholds = [1e-3, 1e-2, 5e-2, 1e-1]
agreement = {}
per_method_agreement = {}
classification_metrics = {}

if "cmi" in df.columns and chi_sig is not None:
    for t in thresholds:
        cmi_dep = pd.to_numeric(df["cmi"], errors="coerce") > t  # True => dependent
        mask = chi_sig.notna() & pd.to_numeric(df["cmi"], errors="coerce").notna()
        if mask.sum() == 0:
            agreement[t] = None
            classification_metrics[t] = None
            continue
        both = pd.crosstab(chi_sig[mask], cmi_dep[mask], rownames=["chi_signif"], colnames=[f"cmi> {t}"])
        agreement[t] = both.to_dict()

        # classification metrics treating chi_sig as ground truth (1=dependent)
        y_true = chi_sig[mask].astype(int)
        y_pred = cmi_dep[mask].astype(int)
        prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        classification_metrics[t] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": int(sup.sum())}

        # per-method breakdown
        per_method_agreement[t] = {}
        for method in df['method'].dropna().unique():
            mmask = mask & (df['method'] == method)
            if mmask.sum() == 0:
                per_method_agreement[t][method] = None
                continue
            both_m = pd.crosstab(chi_sig[mmask], cmi_dep[mmask])
            per_method_agreement[t][method] = both_m.to_dict()

# Save JSON summaries
with open(out / "ci_stats.json", "w") as f:
    json.dump({"stats_summary": stats_summary, "corr": corr, "agreement": agreement,
               "classification_metrics": classification_metrics, "per_method_agreement": per_method_agreement}, f, indent=2)

# Save numeric-converted CSV slice for inspection
numeric_cols = cols + ["_minus_log10_chi2p"] if "_minus_log10_chi2p" in df.columns else cols
num_df = df[['dataset','epsilon','fold','method'] + [c for c in numeric_cols if c in df.columns]]
num_df.to_csv(out / "numeric_ci_table.csv", index=False)

# Plots: CMI vs -log10(chi2_p) and variants
if "cmi" in df.columns and "_minus_log10_chi2p" in df.columns:
    sns.scatterplot(data=df, x="cmi", y="_minus_log10_chi2p", hue="method", alpha=0.8)
    plt.title("CMI vs -log10(chi2_p)")
    plt.tight_layout()
    plt.savefig(out / "cmi_vs_minuslog_chi2p.png")
    plt.close()

for pair in [("cmi", "cmi_alt"), ("cmi", "cmi_real_alt")]:
    a, b = pair
    if a in df.columns and b in df.columns:
        sns.scatterplot(data=df, x=a, y=b, hue="method", alpha=0.8)
        plt.title(f"{a} vs {b}")
        plt.tight_layout()
        plt.savefig(out / f"{a}_vs_{b}.png")
        plt.close()

print("Saved results to", out)
print(json.dumps({"stats_summary_keys": list(stats_summary.keys()), "corr_keys": list(corr.keys()),
                  "agreement_tests": list(agreement.keys())}, indent=2))