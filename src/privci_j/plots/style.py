"""Shared publication styling, method palette, and formatting helpers for privci_j plots."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np


_PAPER_MODE: bool = False


def set_paper_mode(enabled: bool) -> None:
    """Enable or disable camera-ready paper mode (compact fonts, no redundant suptitles)."""
    global _PAPER_MODE
    _PAPER_MODE = bool(enabled)


def is_paper_mode() -> bool:
    """Return True when camera-ready paper mode is active."""
    return bool(_PAPER_MODE)


def apply_pub_rc(paper: bool | None = None) -> None:
    """Configure consistent publication-grade matplotlib defaults."""
    use_paper = _PAPER_MODE if paper is None else bool(paper)
    if use_paper:
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.size": 8.5,
                "axes.titlesize": 9.5,
                "axes.titleweight": "normal",
                "axes.labelsize": 8.5,
                "xtick.labelsize": 7.5,
                "ytick.labelsize": 7.5,
                "legend.fontsize": 7.5,
                "figure.titlesize": 10.5,
                "figure.titleweight": "bold",
                "axes.edgecolor": "#444444",
                "axes.linewidth": 0.8,
                "grid.color": "#cccccc",
                "grid.linewidth": 0.6,
            }
        )
    else:
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.size": 9.5,
                "axes.titlesize": 10.5,
                "axes.titleweight": "normal",
                "axes.labelsize": 9.5,
                "xtick.labelsize": 8.5,
                "ytick.labelsize": 8.5,
                "legend.fontsize": 8.0,
                "figure.titlesize": 11.5,
                "figure.titleweight": "bold",
                "axes.edgecolor": "#444444",
                "axes.linewidth": 0.8,
                "grid.color": "#cccccc",
                "grid.linewidth": 0.6,
            }
        )


def maybe_suptitle(fig: plt.Figure, text: str, **kwargs: Any) -> Any | None:
    """Emit a figure suptitle unless camera-ready paper mode is active."""
    if _PAPER_MODE:
        return None
    return fig.suptitle(text, **kwargs)


def add_sample_note(ax: plt.Axes, text: str, *, loc: str = "lower right") -> None:
    """Add a subtle corner annotation showing sample counts (seeds, folds)."""
    if not text:
        return
    if loc == "upper right":
        xy, ha, va = (0.98, 0.96), "right", "top"
    elif loc == "upper left":
        xy, ha, va = (0.02, 0.96), "left", "top"
    elif loc == "lower left":
        xy, ha, va = (0.02, 0.04), "left", "bottom"
    else:
        xy, ha, va = (0.98, 0.04), "right", "bottom"
    ax.text(
        xy[0],
        xy[1],
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=6.8,
        color="#555555",
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.0},
        zorder=5,
    )


FAMILY_COLORS: dict[str, str] = {
    "aim": "#2e86c1",
    "mst": "#2e8b57",
    "privbayes": "#9b59b6",
    "privcir": "#d94848",
    "prefair": "#e67e22",
}

METHOD_LABELS: dict[str, str] = {
    "privci_aim": "PrivCI-AIM (struct)",
    "privci_aim_planned": "PrivCI-AIM (planned)",
    "privci_aim_triangulated": "PrivCI-AIM (triangulated)",
    "privci_aim_direct_only": "PrivCI-AIM (direct-only)",
    "aim+repair": "AIM+Repair",
    "aim+repair_c3": "AIM+Repair (3-cycle)",
    "aim+decouple": "AIM+Decouple",
    "aim": "AIM (unconstrained)",
    "privci_mst": "PrivCI-MST (struct)",
    "mst+repair": "MST+Repair",
    "mst+repair_c3": "MST+Repair (3-cycle)",
    "mst+decouple": "MST+Decouple",
    "mst": "MST (unconstrained)",
    "privci_privbayes": "PrivCI-PrivBayes (d-sep)",
    "privci_privbayes_moral": "PrivCI-PrivBayes (moral)",
    "privbayes+repair": "PrivBayes+Repair",
    "privbayes+repair_c3": "PrivBayes+Repair (3-cycle)",
    "privbayes+decouple": "PrivBayes+Decouple",
    "privbayes": "PrivBayes (unconstrained)",
    "privcir": "PrivCIR (soft)",
    "prefair_g": "PreFair-G",
    "chow_liu_ci": "ChowLiu-CI (non-priv)",
    "chow_liu": "ChowLiu (non-priv)",
    "best_split": "BestSplit (non-priv)",
}

CERT_LABELS: dict[str, str] = {
    **METHOD_LABELS,
    "privci_aim": "PrivCI-AIM (SepIndex)",
}

EXACT_METHOD_STYLES: dict[str, tuple[str, str, str]] = {
    # AIM family (blues: dark -> light)
    "privci_aim": ("#1b4f72", "-", "o"),
    "privci_aim_planned": ("#0f2f47", ":", "*"),
    "aim+repair": ("#2e86c1", "--", "s"),
    "aim+repair_c3": ("#4a9ad4", "-.", "P"),
    "aim+decouple": ("#6db3e0", "-.", "^"),
    "aim": ("#9bc8e8", ":", "x"),
    "privci_aim_triangulated": ("#1f7a7a", "--", "P"),
    "privci_aim_direct_only": ("#c0392b", "-.", "X"),
    # MST family (greens: dark -> light)
    "privci_mst": ("#145a32", "-", "o"),
    "mst+repair": ("#2e8b57", "--", "s"),
    "mst+repair_c3": ("#48a868", "-.", "P"),
    "mst+decouple": ("#73c284", "-.", "^"),
    "mst": ("#a3d9a5", ":", "x"),
    # PrivBayes family (purples: dark -> light)
    "privci_privbayes": ("#5b2c6f", "-", "o"),
    "privci_privbayes_moral": ("#7d3c98", "-", "v"),
    "privbayes+repair": ("#9b59b6", "--", "s"),
    "privbayes+repair_c3": ("#b07cc6", "-.", "P"),
    "privbayes+decouple": ("#c39bd3", "-.", "^"),
    "privbayes": ("#d7bde2", ":", "x"),
    # Baselines
    "privcir": ("#d94848", ":", "D"),
    "prefair_g": ("#e67e22", "-", "o"),
}

_REAL_LABELS: dict[str, str] = {
    "adult": "Adult",
    "compas": "COMPAS",
    "dutch": "Dutch",
    "german": "German",
    "law": "Law",
    "b2_syn": "B2 Synthetic",
}

_B4_RE = re.compile(r"^b4_a(?P<a>[0-9p]+)_b(?P<b>[0-9p]+)_c(?P<c>[0-9p]+)")
_B5_RE = re.compile(
    r"^b5_d(?P<d>\d+)_k(?P<k>\d+)_n(?P<n>\d+)_c(?P<c>\d+)$"
)


def pretty_dataset_label(dataset: str) -> str:
    """Format raw dataset/scenario identifiers into clean human-readable labels."""
    ds = str(dataset).strip()
    low = ds.lower()
    if low in _REAL_LABELS:
        return _REAL_LABELS[low]
    m4 = _B4_RE.match(low)
    if m4:
        a_v = float(m4.group("a").replace("p", "."))
        b_v = float(m4.group("b").replace("p", "."))
        c_v = float(m4.group("c").replace("p", "."))
        if abs(a_v - b_v) <= 1e-9 and abs(c_v) <= 1e-9:
            return f"B4 (a = b = {a_v:g})"
        if abs(c_v) <= 1e-9:
            return f"B4 (a = {a_v:g}, b = {b_v:g})"
        return f"B4 (a = {a_v:g}, b = {b_v:g}, c = {c_v:g})"
    m5 = _B5_RE.match(low)
    if m5:
        n_v = int(m5.group("n"))
        n_str = f"{n_v // 1000}k" if n_v >= 1000 and n_v % 1000 == 0 else str(n_v)
        return (
            f"B5 (d={m5.group('d')}, k={m5.group('k')}, "
            f"N={n_str}, |C|={m5.group('c')})"
        )
    return ds


def pretty_metric_label(metric: str, key: str = "") -> str:
    """Return a clean axis/title label for a (metric, metric_key) pair."""
    m = str(metric).strip().lower()
    k = str(key).strip().lower()
    if m == "tvd_to_opt":
        if k == "workload":
            return "Workload TVD to OptRepair"
        return f"{k}-way TVD to OptRepair"
    if m == "tvd_to_clean":
        if k == "target_pair":
            return "Target-Pair (A, B) TVD to Clean"
        if k == "workload":
            return "Workload TVD to Clean"
        return f"{k}-way TVD to Clean"
    if m == "tvd_k":
        return f"{k}-way TVD to Train"
    if m == "kl_exact":
        return "Exact KL(P_true || P_hat) [nats]" if k == "true" else "Exact KL(P_train || P_hat) [nats]"
    if m == "workload_err":
        return "Workload TVD Error"
    if m == "auc":
        clf = "LogReg" if k == "lr" else "XGBoost" if k == "xgb" else k.upper()
        return f"AUC ({clf})"
    if m == "dp_gap":
        clf = "LogReg" if k == "lr" else "XGBoost" if k == "xgb" else k.upper()
        return f"DP Gap ({clf})"
    if m == "eo_gap":
        clf = "LogReg" if k == "lr" else "XGBoost" if k == "xgb" else k.upper()
        return f"EO Gap ({clf})"
    if m == "table_cmi":
        return "Table CMI (nats)"
    if m == "model_cmi":
        return "Model CMI (nats)"
    return f"{metric} ({key})" if key else str(metric)


def short_method_label(method: str) -> str:
    """Return compact method name without parenthetical suffixes."""
    return (
        METHOD_LABELS.get(method, method)
        .replace(" (struct)", "")
        .replace(" (d-sep)", "")
    )


def method_family(method: str) -> str:
    m = str(method).strip().lower()
    if "aim" in m:
        return "aim"
    if "mst" in m:
        return "mst"
    if "privbayes" in m:
        return "privbayes"
    if "privcir" in m:
        return "privcir"
    if "prefair" in m:
        return "prefair"
    return "other"


def method_style(method: str) -> tuple[str, str, str]:
    """Return (color, linestyle, marker) consistent across all figure families."""
    m = str(method).strip().lower()
    if m in EXACT_METHOD_STYLES:
        return EXACT_METHOD_STYLES[m]

    fam = method_family(m)
    color = FAMILY_COLORS.get(fam, "#79706e")

    if m == "privci_privbayes_moral":
        ls, marker = "-", "v"
    elif m.startswith("privci_") or m == "prefair_g":
        ls, marker = "-", "o"
    elif m.endswith("+repair_c3"):
        ls, marker = "-.", "P"
    elif m.endswith("+repair"):
        ls, marker = "--", "s"
    elif m.endswith("+decouple"):
        ls, marker = "-.", "^"
    elif m == "privcir":
        ls, marker = ":", "D"
    else:
        ls, marker = ":", "x"
    return color, ls, marker


ENFORCEMENT_STYLES: dict[str, tuple[str, str, str]] = {
    "struct": ("#0072B2", "-", "o"),
    "planned": ("#004D7A", "--", "*"),
    "moral": ("#56B4E9", "-", "v"),
    "repair": ("#D55E00", "--", "s"),
    "repair_c3": ("#A63603", "-.", "P"),
    "decouple": ("#882255", "-.", "^"),
    "privcir": ("#CC79A7", ":", "D"),
    "prefair": ("#E69F00", "-", "o"),
    "unconstrained": ("#7F7F7F", ":", "x"),
}


def enforcement_role(method: str) -> str:
    """Classify a method string into its CI-enforcement role."""
    m = str(method).strip().lower()
    if m == "privci_aim_planned":
        return "planned"
    if m == "privci_privbayes_moral":
        return "moral"
    if m == "prefair_g":
        return "prefair"
    if m == "privcir":
        return "privcir"
    if m.startswith("privci_"):
        return "struct"
    if m.endswith("+repair_c3"):
        return "repair_c3"
    if m.endswith("+repair"):
        return "repair"
    if m.endswith("+decouple"):
        return "decouple"
    return "unconstrained"


def enforcement_style(method: str) -> tuple[str, str, str]:
    """Return (color, linestyle, marker) keyed by CI-enforcement point (for faceted plots)."""
    role = enforcement_role(method)
    return ENFORCEMENT_STYLES[role]


def text_color_for_bg(color: Any) -> str:
    """Return high-contrast text color (#ffffff or #111111) for a background color."""
    r, g, b = mcolors.to_rgb(color)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "#ffffff" if luminance < 0.52 else "#111111"


def mean_ci95(values: Sequence[float]) -> tuple[float, float]:
    """Return (mean, 95% normal CI half-width) for a sequence of observations."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    if arr.size <= 1:
        return mean, 0.0
    se = float(np.std(arr, ddof=1)) / math.sqrt(float(arr.size))
    return mean, 1.96 * se


def log_mean_ci95(
    values: Sequence[float],
    *,
    floor: float = 1e-12,
) -> tuple[float, float, float]:
    """Compute geometric mean and asymmetric 95% CI (center, lo, hi) in log10 space."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(floor), float(floor), float(floor)
    clipped = np.maximum(arr, float(floor))
    logs = np.log10(clipped)
    mu_log = float(np.mean(logs))
    center = max(float(floor), 10.0 ** mu_log)
    if logs.size <= 1:
        return center, center, center
    se_log = float(np.std(logs, ddof=1)) / math.sqrt(float(logs.size))
    hw_log = 1.96 * se_log
    lo = max(float(floor), 10.0 ** (mu_log - hw_log))
    hi = max(center, 10.0 ** (mu_log + hw_log))
    return center, lo, hi


def paired_mean_ci95(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Return (mean(a - b), 95% CI half-width) for paired arrays."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    n = min(arr_a.size, arr_b.size)
    if n == 0:
        return 0.0, 0.0
    diff = arr_a[:n] - arr_b[:n]
    return mean_ci95(diff)


def apply_clean_log_eps_ticks(ax: plt.Axes, eps_vals: Sequence[float]) -> None:
    """Configure a log-scale epsilon x-axis with clean explicit tick labels and no minor clutter."""
    clean = sorted(
        {float(e) for e in eps_vals if math.isfinite(float(e)) and float(e) > 0.0}
    )
    ax.set_xscale("log")
    if clean:
        ax.set_xticks(clean)
        ax.set_xticklabels([f"{e:g}" for e in clean])
    ax.xaxis.set_minor_formatter(NullFormatter())


def save_fig(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    *,
    extra_artists: Sequence[Any] | None = None,
) -> tuple[Path, Path]:
    """Save a Matplotlib figure as both PDF and 200-DPI PNG and close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.10}
    if extra_artists:
        save_kwargs["bbox_extra_artists"] = list(extra_artists)
    fig.savefig(pdf_path, **save_kwargs)
    fig.savefig(png_path, dpi=200, **save_kwargs)
    plt.close(fig)
    return pdf_path, png_path
