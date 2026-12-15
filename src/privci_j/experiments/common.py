"""Shared schemas, caching, serialization, and method registry for journal experiments."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence
import zlib

import pandas as pd

from privci_j.benchmarks.real import resolve_privci_root
from privci_j.constraints import CISpec
from privci_j.ledger import PrivacyLedger
from privci_j.methods.aim import AIM, PrivCIAIM, PrivCIAIMPlanned
from privci_j.methods.base import Synthesizer
from privci_j.methods.mst import MST, PrivCIMST
from privci_j.methods.prefair import PreFairG
from privci_j.methods.privbayes import PrivBayes, PrivCIPrivBayes
from privci_j.methods.privcir import PrivCIR
from privci_j.repair import PostRepairSynthesizer

CSV_COLUMNS: tuple[str, ...] = (
    "experiment",
    "benchmark",
    "dataset",
    "constraint_set",
    "method",
    "variant",
    "eps",
    "delta",
    "rho",
    "n_frac",
    "n_train",
    "seed",
    "fold",
    "metric",
    "metric_key",
    "value",
    "run_id",
)


_GRID_ONLY_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "seeds",
        "eps",
        "folds",
        "n_fracs",
        "n_list",
        "scenarios",
        "b4_scenarios",
        "n_constraints",
        "corruptions",
        "strengths",
        "strengths_by_corruption",
        "methods",
        "datasets",
        "workers",
        "track_memory",
        "output_dir",
    }
)

_JAX_CLEAR_COUNTER = 0


def configure_single_thread_env() -> None:
    """Configure single-threaded BLAS/XLA CPU env vars in parent or worker processes."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    required_flags = (
        "--xla_cpu_multi_thread_eigen=false",
        "intra_op_parallelism_threads=1",
    )
    if not cur_xla:
        os.environ["XLA_FLAGS"] = " ".join(required_flags)
    else:
        missing = [flag for flag in required_flags if flag not in cur_xla]
        if missing:
            os.environ["XLA_FLAGS"] = f"{cur_xla} {' '.join(missing)}"


def make_process_pool(
    max_workers: int,
    initializer: Callable[[], None] | None = None,
    *,
    max_tasks_per_child: int | None = None,
) -> ProcessPoolExecutor:
    """Configure parent thread/XLA env and construct ProcessPoolExecutor safely.

    Defaults ``max_tasks_per_child`` to ``None`` to avoid a CPython 3.11/3.12
    ``ProcessPoolExecutor`` deadlock when workers exit while tasks remain queued;
    long-lived worker memory is bounded via ``maybe_clear_jax_caches`` + ``gc.collect()``.
    """
    configure_single_thread_env()
    kwargs: dict[str, Any] = {"max_workers": int(max_workers)}
    if initializer is not None:
        kwargs["initializer"] = initializer
    if (
        max_tasks_per_child is not None
        and "max_tasks_per_child" in inspect.signature(ProcessPoolExecutor).parameters
    ):
        kwargs["max_tasks_per_child"] = int(max_tasks_per_child)
    return ProcessPoolExecutor(**kwargs)


def maybe_clear_jax_caches(every: int = 4) -> None:
    """Periodically clear JAX XLA compilation caches and run GC to bound worker RAM usage."""
    global _JAX_CLEAR_COUNTER
    _JAX_CLEAR_COUNTER += 1
    if every > 0 and (_JAX_CLEAR_COUNTER % every) == 0:
        try:
            import jax

            jax.clear_caches()
        except Exception:
            pass
        gc.collect()


def atomic_replace_with_retry(
    src: Path,
    dst: Path,
    *,
    retries: int = 6,
    base_delay_s: float = 0.02,
) -> None:
    """Atomically replace dst with src, retrying transient Windows PermissionError locks."""
    for attempt in range(max(1, int(retries))):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= int(retries) - 1:
                raise
            time.sleep(float(base_delay_s) * (2**attempt))


def make_config_hash(cfg: Mapping[str, Any], *, experiment: str | None = None) -> str:
    """Compute a deterministic SHA-256 hex digest of full config or experiment hyperparameters."""
    if experiment is None:
        canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    exp_key = str(experiment).strip().lower()
    raw_datasets = cfg.get("datasets") or {}
    ds_fingerprint: dict[str, Any] = {}
    if isinstance(raw_datasets, Mapping):
        for name, spec in raw_datasets.items():
            if isinstance(spec, Mapping):
                ds_fingerprint[str(name)] = {
                    "roles": spec.get("roles"),
                    "constraints": spec.get("constraints"),
                    "ml": spec.get("ml"),
                }
    raw_global = cfg.get("experiment") or {}
    global_fingerprint = (
        {
            k: v
            for k, v in raw_global.items()
            if k not in _GRID_ONLY_CONFIG_KEYS
        }
        if isinstance(raw_global, Mapping)
        else {}
    )
    raw_exp = cfg.get(exp_key) or {}
    exp_fingerprint = (
        {
            k: v
            for k, v in raw_exp.items()
            if k not in _GRID_ONLY_CONFIG_KEYS
        }
        if isinstance(raw_exp, Mapping)
        else {}
    )
    payload = {
        "experiment": exp_key,
        "datasets": ds_fingerprint,
        "global": global_fingerprint,
        "params": exp_fingerprint,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def get_git_commit(repo_root: Path | None = None) -> str:
    """Return the current git HEAD SHA inside privci, or 'unknown' if unavailable."""
    cwd = resolve_privci_root() if repo_root is None else Path(repo_root).resolve()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha if sha else "unknown"
    except Exception:
        return "unknown"


def format_eps_token(eps: float) -> str:
    """Format epsilon as a clean filename/run_id token (e.g. 0.5 -> '0p5', 5.0 -> '5')."""
    val = float(eps)
    if math.isinf(val):
        return "inf"
    if abs(val - round(val)) < 1e-12:
        return str(int(round(val)))
    return f"{val:g}".replace(".", "p")


def format_nfrac_token(n_frac: float) -> str:
    """Format n_frac as a clean filename/run_id token (e.g. 1.0 -> '1', 0.3 -> '0p3')."""
    return format_eps_token(n_frac)


def method_variant(method: str) -> str:
    """Return canonical variant label for a journal method name."""
    m = str(method).strip().lower()
    if m in ("aim", "mst", "privbayes"):
        return "unconstrained"
    if m in ("privci_aim", "privci_mst"):
        return "sep"
    if m == "privci_aim_planned":
        return "planned"
    if m == "privci_privbayes":
        return "dsep"
    if m == "privci_privbayes_moral":
        return "moral"
    if m == "privci_aim_direct_only":
        return "direct_only"
    if m == "privci_aim_triangulated":
        return "triangulated"
    if m == "prefair_g":
        return "prefair"
    if m == "privcir":
        return "soft"
    if m.endswith("+repair_c3"):
        return "optimal_c3"
    if m.endswith("+repair"):
        return "optimal"
    if m.endswith("+decouple"):
        return "decouple"
    return "default"


def base_family(method: str) -> str:
    """Return the base synthesizer family name for a journal method."""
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
    return m


_HARD_STRUCTURAL_METHODS: frozenset[str] = frozenset(
    {
        "privci_aim",
        "privci_aim_planned",
        "privci_mst",
        "privci_aim_triangulated",
        "privci_privbayes",
        "privci_privbayes_moral",
        "prefair_g",
    }
)


def is_hard_structural(method: str) -> bool:
    """Return True iff method enforces exact hard structural CI (model_cmi <= 1e-8)."""
    return str(method).strip().lower() in _HARD_STRUCTURAL_METHODS


def copy_ledger_with_post(ledger: PrivacyLedger, op_name: str) -> PrivacyLedger:
    """Clone a PrivacyLedger and append a zero-cost post-processing entry."""
    cloned = PrivacyLedger(ledger.budget, tol=ledger.tol)
    for entry in ledger.entries:
        cloned.charge(
            entry.operation,
            entry.rho_cost,
            mechanism=entry.mechanism,
            params=entry.params,
        )
    cloned.record_post_processing(op_name)
    return cloned


def measure_peak_mb_start(enabled: bool = True) -> tuple[bool, bool]:
    """Optionally start/reset tracemalloc; returns (enabled, started_here)."""
    if not enabled:
        return False, False
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    tracemalloc.reset_peak()
    return True, started_here


def measure_peak_mb_end(state: tuple[bool, bool]) -> float:
    """Read peak traced memory in MiB, or return 0.0 when tracking is disabled."""
    enabled, started_here = state
    if not enabled:
        return 0.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    if started_here:
        tracemalloc.stop()
    return float(peak_bytes) / (1024.0 * 1024.0)


def resolve_aim_kwargs(aim_kwargs: Mapping[str, Any] | None, n_attrs: int) -> dict[str, Any]:
    """Resolve AIM kwargs, applying optional `degree_by_dim` thresholds and stripping it."""
    resolved = dict(aim_kwargs or {})
    by_dim = resolved.pop("degree_by_dim", None)
    if isinstance(by_dim, Mapping) and by_dim:
        matching = [
            (int(thr), int(deg))
            for thr, deg in by_dim.items()
            if int(n_attrs) >= int(thr)
        ]
        if matching:
            _, chosen_deg = max(matching, key=lambda item: item[0])
            resolved["degree"] = chosen_deg
    return resolved


def resolve_privbayes_kwargs(
    privbayes_kwargs: Mapping[str, Any] | None, n_attrs: int
) -> dict[str, Any]:
    """Resolve PrivBayes kwargs, applying optional `degree_by_dim` thresholds and stripping it."""
    resolved = dict(privbayes_kwargs or {})
    by_dim = resolved.pop("degree_by_dim", None)
    if isinstance(by_dim, Mapping) and by_dim:
        matching = [
            (int(thr), int(deg))
            for thr, deg in by_dim.items()
            if int(n_attrs) >= int(thr)
        ]
        if matching:
            _, chosen_deg = max(matching, key=lambda item: item[0])
            resolved["degree"] = chosen_deg
    return resolved


def privcir_supports_constraints(constraints: Sequence[CISpec]) -> bool:
    """Return True iff PrivCIR supports the given constraint list."""
    return len(constraints) <= 1 and (
        len(constraints) == 0
        or (len(constraints[0].X) == 1 and len(constraints[0].Y) == 1)
    )


def deterministic_seed_token(*parts: Any) -> int:
    """Return a process-independent 31-bit integer seed derived from parts."""
    payload = ":".join(str(p) for p in parts).encode("utf-8")
    return int(zlib.crc32(payload) & 0x7FFFFFFF)


def make_csv_row(
    *,
    experiment: str,
    benchmark: str,
    dataset: str,
    constraint_set: str,
    method: str,
    variant: str,
    eps: float,
    delta: float,
    rho: float,
    n_frac: float,
    n_train: int,
    seed: int,
    fold: int,
    metric: str,
    metric_key: str,
    value: float,
    run_id: str,
    allow_inf_value: bool = False,
) -> dict[str, Any]:
    """Build one validated long-format CSV row, rejecting NaNs (zero-NaN invariant)."""
    val = float(value)
    if math.isnan(val) or (not allow_inf_value and not math.isfinite(val)):
        raise ValueError(
            f"Invalid metric value {val!r} for run_id={run_id}, metric={metric}, key={metric_key}."
        )
    return {
        "experiment": str(experiment),
        "benchmark": str(benchmark),
        "dataset": str(dataset),
        "constraint_set": str(constraint_set),
        "method": str(method),
        "variant": str(variant),
        "eps": float(eps),
        "delta": float(delta),
        "rho": float(rho),
        "n_frac": float(n_frac),
        "n_train": int(n_train),
        "seed": int(seed),
        "fold": int(fold),
        "metric": str(metric),
        "metric_key": str(metric_key),
        "value": val,
        "run_id": str(run_id),
    }


def write_structure_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a structure JSON artifact with strict NaN rejection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        atomic_replace_with_retry(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_existing_csv(
    csv_path: Path,
    columns: Sequence[str] = CSV_COLUMNS,
) -> pd.DataFrame:
    """Load an existing tidy experiment CSV and validate its schema."""
    col_list = list(columns)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=col_list)
    df = pd.read_csv(csv_path, encoding="utf-8")
    missing_cols = [c for c in col_list if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Existing CSV at {csv_path} is missing expected columns {missing_cols}."
        )
    return df.loc[:, col_list].copy()


def merge_and_save_csv(
    csv_path: Path,
    existing_df: pd.DataFrame,
    new_rows: Sequence[Mapping[str, Any]],
    *,
    columns: Sequence[str] = CSV_COLUMNS,
    sort_by: Sequence[str] = (
        "benchmark",
        "dataset",
        "n_train",
        "fold",
        "eps",
        "seed",
        "method",
        "variant",
        "metric",
        "metric_key",
    ),
) -> pd.DataFrame:
    """Merge new rows into existing_df, deduplicate, sort stably, and atomically write CSV."""
    col_list = list(columns)
    new_df = (
        pd.DataFrame(list(new_rows), columns=col_list)
        if new_rows
        else pd.DataFrame(columns=col_list)
    )
    if existing_df.empty:
        combined = new_df
    elif new_df.empty:
        combined = existing_df.copy()
    else:
        kept_existing = existing_df
        if "run_id" in existing_df.columns and "run_id" in new_df.columns:
            replaced_ids = set(new_df["run_id"].astype(str))
            kept_existing = existing_df[
                ~existing_df["run_id"].astype(str).isin(replaced_ids)
            ]
        combined = pd.concat([kept_existing, new_df], ignore_index=True)

    if not combined.empty:
        combined = combined.drop_duplicates(
            subset=["run_id", "metric", "metric_key"],
            keep="last",
        )
        sort_cols = [c for c in sort_by if c in combined.columns]
        if sort_cols:
            combined = combined.sort_values(by=sort_cols, kind="mergesort")
        combined = combined.reset_index(drop=True)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{csv_path.stem}_", suffix=".tmp", dir=str(csv_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            combined.to_csv(f, index=False)
        atomic_replace_with_retry(tmp_path, csv_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return combined


def resolve_config_path(config_path: str | Path) -> tuple[Path, Path]:
    """Resolve a journal YAML config path and its enclosing privci repo root."""
    p = Path(config_path)
    if p.is_file():
        resolved = p.resolve()
        return resolved, resolve_privci_root(resolved.parent)
    root = resolve_privci_root()
    cand = root / p
    if cand.is_file():
        return cand.resolve(), root
    raise FileNotFoundError(f"Journal config not found: {config_path}")


def resolve_out_dir(
    out_dir: str | Path | None,
    cfg: Mapping[str, Any],
    repo_root: Path,
) -> Path:
    """Resolve output directory override or config `output_dir` relative to repo_root."""
    if out_dir is not None:
        return Path(out_dir)
    raw = cfg.get("output_dir", "results/journal")
    p = Path(str(raw))
    return p if p.is_absolute() else (repo_root / p)


def parse_csv_list(raw: str | None) -> list[str] | None:
    """Split a comma-separated CLI option string into a stripped list or None."""
    if raw is None:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def is_run_cached(
    run_id: str,
    structures_dir: Path,
    cached_run_ids: set[str],
    overwrite: bool,
    *,
    expected_config_hash: str | None = None,
) -> bool:
    """Return True iff run_id has matching structure JSON + CSV rows and overwrite is False."""
    if overwrite or run_id not in cached_run_ids:
        return False
    json_path = structures_dir / f"{run_id}.json"
    if not json_path.is_file():
        return False
    if expected_config_hash is None:
        return True
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return str(payload.get("config_hash", "")) == str(expected_config_hash)


def load_cached_structure_json(
    json_path: Path,
    *,
    expected_config_hash: str | None = None,
) -> dict[str, Any] | None:
    """Load `structure` dict from a cached JSON file if config_hash matches."""
    if not json_path.is_file():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if expected_config_hash is not None and str(payload.get("config_hash", "")) != str(
        expected_config_hash
    ):
        return None
    struct = payload.get("structure")
    if isinstance(struct, Mapping):
        return dict(struct)
    return dict(payload) if isinstance(payload, Mapping) else None


def build_synthesizer(
    method: str,
    *,
    aim_kwargs: Mapping[str, Any] | None = None,
    mst_kwargs: Mapping[str, Any] | None = None,
    privbayes_kwargs: Mapping[str, Any] | None = None,
    privcir_kwargs: Mapping[str, Any] | None = None,
) -> Synthesizer:
    """Instantiate a journal Synthesizer by canonical registry name."""
    key = str(method).strip().lower()
    ak = dict(aim_kwargs or {})
    mk = dict(mst_kwargs or {})
    pbk = dict(privbayes_kwargs or {})
    pck = dict(privcir_kwargs or {})

    if key == "aim":
        return AIM(**ak)
    if key == "privci_aim":
        return PrivCIAIM(admission_mode="sep", **ak)
    if key == "privci_aim_planned":
        return PrivCIAIMPlanned(**ak)
    if key == "privci_aim_direct_only":
        return PrivCIAIM(admission_mode="direct_only", **ak)
    if key == "privci_aim_triangulated":
        return PrivCIAIM(admission_mode="triangulated", **ak)
    if key == "aim+repair":
        return PostRepairSynthesizer(AIM(**ak), method="optimal")
    if key == "aim+repair_c3":
        return PostRepairSynthesizer(AIM(**ak), method="optimal", cycles=3)
    if key == "aim+decouple":
        return PostRepairSynthesizer(AIM(**ak), method="decouple")
    if key == "mst":
        return MST(**mk)
    if key == "privci_mst":
        return PrivCIMST(**mk)
    if key == "mst+repair":
        return PostRepairSynthesizer(MST(**mk), method="optimal")
    if key == "mst+repair_c3":
        return PostRepairSynthesizer(MST(**mk), method="optimal", cycles=3)
    if key == "mst+decouple":
        return PostRepairSynthesizer(MST(**mk), method="decouple")
    if key == "privbayes":
        return PrivBayes(**pbk)
    if key == "privci_privbayes":
        return PrivCIPrivBayes(admission_mode="dsep", **pbk)
    if key == "privci_privbayes_moral":
        return PrivCIPrivBayes(admission_mode="moral", **pbk)
    if key == "privbayes+repair":
        return PostRepairSynthesizer(PrivBayes(**pbk), method="optimal")
    if key == "privbayes+repair_c3":
        return PostRepairSynthesizer(PrivBayes(**pbk), method="optimal", cycles=3)
    if key == "privbayes+decouple":
        return PostRepairSynthesizer(PrivBayes(**pbk), method="decouple")
    if key == "privcir":
        return PrivCIR(**pck)
    if key == "prefair_g":
        return PreFairG(**mk)

    raise ValueError(
        f"Unknown method {method!r}. Available in registry: "
        "['aim', 'privci_aim', 'privci_aim_direct_only', 'privci_aim_triangulated', "
        "'aim+repair', 'aim+repair_c3', 'aim+decouple', 'mst', 'privci_mst', "
        "'mst+repair', 'mst+repair_c3', 'mst+decouple', "
        "'privbayes', 'privci_privbayes', 'privci_privbayes_moral', "
        "'privbayes+repair', 'privbayes+repair_c3', 'privbayes+decouple', 'privcir', 'prefair_g']."
    )
