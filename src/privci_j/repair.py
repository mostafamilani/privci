"""Post-release CI repair baselines: Optimal Repair Q*, Simple Decoupling, and wrapper."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from mbi import Dataset, Domain
import numpy as np
import pandas as pd

from privci_j.constraints import CISpec, validate_constraints
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.metrics.theory import compute_best_split
from privci_j.models import ArrayModel, ProbModel, _normalize_domain, empirical_cmi


@dataclass(frozen=True)
class RepairStats:
    """Fallback counters logged during table-based optimal repair."""

    n_rows: int
    exact_matches: int
    fallback_xz: int
    fallback_z: int
    fallback_global: int

    def to_dict(self) -> dict[str, int]:
        return {
            "n_rows": int(self.n_rows),
            "exact_matches": int(self.exact_matches),
            "fallback_xz": int(self.fallback_xz),
            "fallback_z": int(self.fallback_z),
            "fallback_global": int(self.fallback_global),
        }


def optimal_repair_distribution(
    probs: np.ndarray,
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
) -> ArrayModel:
    """Compute exact optimal repair Q*(x,y,z,w) = P(z)P(x|z)P(y|z)P(w|x,y,z) as ArrayModel."""
    dom = _normalize_domain(domain)
    constraint.validate(dom.attrs)

    p_orig = np.asarray(probs, dtype=np.float64)
    if p_orig.shape != dom.shape:
        raise ValueError(f"probs shape {p_orig.shape} != domain shape {dom.shape}.")
    if not np.all(np.isfinite(p_orig)) or np.any(p_orig < 0.0):
        raise ValueError("probs must be finite and non-negative.")
    total = float(p_orig.sum())
    if total <= 0.0:
        raise ValueError("probs must have positive sum.")
    p_orig = p_orig / total

    x_cols = constraint.X
    y_cols = constraint.Y
    z_cols = constraint.Z
    w_cols = constraint.free_attrs(dom.attrs)
    ordered_cols = x_cols + y_cols + z_cols + w_cols

    attr_idx = {a: i for i, a in enumerate(dom.attrs)}
    perm = [attr_idx[a] for a in ordered_cols]
    inv_perm = [0] * len(perm)
    for new_pos, old_pos in enumerate(perm):
        inv_perm[old_pos] = new_pos

    p_ord = np.transpose(p_orig, perm)
    nx = int(dom.size(x_cols))
    ny = int(dom.size(y_cols))
    nz = int(dom.size(z_cols)) if z_cols else 1
    nw = int(dom.size(w_cols)) if w_cols else 1

    p4 = p_ord.reshape((nx, ny, nz, nw))
    p_xyz = p4.sum(axis=3)  # (nx, ny, nz)
    p_z = p_xyz.sum(axis=(0, 1), keepdims=True)  # (1, 1, nz)
    p_xz = p_xyz.sum(axis=1, keepdims=True)  # (nx, 1, nz)
    p_yz = p_xyz.sum(axis=0, keepdims=True)  # (1, ny, nz)

    p_x_given_z = np.where(p_z > 0.0, p_xz / np.where(p_z > 0.0, p_z, 1.0), 0.0)
    p_y_given_z = np.where(p_z > 0.0, p_yz / np.where(p_z > 0.0, p_z, 1.0), 0.0)
    q_xyz = p_z * p_x_given_z * p_y_given_z  # (nx, ny, nz)

    if nw == 1:
        q4 = q_xyz[..., None]
    else:
        p_xyz_4 = p_xyz[..., None]
        pw_exact = np.where(
            p_xyz_4 > 0.0,
            p4 / np.where(p_xyz_4 > 0.0, p_xyz_4, 1.0),
            0.0,
        )

        p_xzw = p4.sum(axis=1, keepdims=True)  # (nx, 1, nz, nw)
        p_xz_4 = p_xzw.sum(axis=3, keepdims=True)
        fw_xz = np.where(
            p_xz_4 > 0.0,
            p_xzw / np.where(p_xz_4 > 0.0, p_xz_4, 1.0),
            0.0,
        )

        p_zw = p4.sum(axis=(0, 1), keepdims=True)  # (1, 1, nz, nw)
        p_z_4 = p_zw.sum(axis=3, keepdims=True)
        fw_z = np.where(
            p_z_4 > 0.0,
            p_zw / np.where(p_z_4 > 0.0, p_z_4, 1.0),
            1.0 / float(nw),
        )

        p_w_given_xyz = np.where(
            p_xyz_4 > 0.0,
            pw_exact,
            np.where(p_xz_4 > 0.0, fw_xz, fw_z),
        )
        q4 = q_xyz[..., None] * p_w_given_xyz

    q_ord = q4.reshape(p_ord.shape)
    q_orig = np.transpose(q_ord, inv_perm).copy()
    return ArrayModel(dom, q_orig)


def optimal_repair_model(
    model: ProbModel,
    constraint: CISpec,
    *,
    max_cells: int = 1_000_000,
) -> ArrayModel:
    """Apply exact optimal repair Q* to a ProbModel whose full domain <= max_cells."""
    dom = model.domain
    if dom.size() > max_cells:
        raise ValueError(
            f"Model domain size {dom.size()} exceeds max_cells={max_cells} for exact repair."
        )
    joint = model.marginal(dom.attrs)
    return optimal_repair_distribution(joint, dom, constraint)


def _resolve_rng(
    rng: np.random.Generator | None,
    seed: int | None,
) -> np.random.Generator:
    if rng is not None:
        return rng
    if seed is not None:
        return np.random.default_rng(int(seed))
    return np.random.default_rng()


def optimal_repair_table(
    df: pd.DataFrame,
    constraint: CISpec,
    *,
    n: int | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, RepairStats]:
    """Table-based optimal repair Q*(x,y,z,w) = P(z)P(x|z)P(y|z)P(w|x,y,z) at zero DP cost."""
    if len(df) == 0:
        raise ValueError("Cannot repair an empty DataFrame.")
    constraint.validate(df.columns)

    n_in = len(df)
    n_out = n_in if n is None else int(n)
    if n_out <= 0:
        raise ValueError(f"n must be > 0, got {n_out}.")

    gen = _resolve_rng(rng, seed)
    x_cols = list(constraint.X)
    y_cols = list(constraint.Y)
    z_cols = list(constraint.Z)
    w_cols = list(constraint.free_attrs(df.columns))

    x_keys = list(df[x_cols].itertuples(index=False, name=None))
    y_keys = list(df[y_cols].itertuples(index=False, name=None))
    z_keys = (
        list(df[z_cols].itertuples(index=False, name=None))
        if z_cols
        else [()] * n_in
    )

    z_to_rows: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    xz_to_rows: dict[tuple[tuple[Any, ...], tuple[Any, ...]], list[int]] = defaultdict(list)
    xyz_to_rows: dict[
        tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]], list[int]
    ] = defaultdict(list)

    for idx in range(n_in):
        xk = x_keys[idx]
        yk = y_keys[idx]
        zk = z_keys[idx]
        z_to_rows[zk].append(idx)
        xz_to_rows[(xk, zk)].append(idx)
        xyz_to_rows[(xk, yk, zk)].append(idx)

    # Convert index lists to numpy arrays once for fast integer indexing.
    z_arrs = {k: np.asarray(v, dtype=np.int64) for k, v in z_to_rows.items()}
    xz_arrs = {k: np.asarray(v, dtype=np.int64) for k, v in xz_to_rows.items()}
    xyz_arrs = {k: np.asarray(v, dtype=np.int64) for k, v in xyz_to_rows.items()}

    # Draw z_k from empirical P(z) by sampling row indices uniformly.
    z_draw_rows = gen.integers(0, n_in, size=n_out)
    row_x = np.empty(n_out, dtype=np.int64)
    row_y = np.empty(n_out, dtype=np.int64)

    # Group output positions by z_k to sample X and Y independently within each z stratum.
    out_by_z: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for out_i, r_z in enumerate(z_draw_rows):
        out_by_z[z_keys[int(r_z)]].append(out_i)

    for zk, pos_list in out_by_z.items():
        pos_arr = np.asarray(pos_list, dtype=np.int64)
        pool = z_arrs[zk]
        row_x[pos_arr] = pool[gen.integers(0, pool.size, size=pos_arr.size)]
        row_y[pos_arr] = pool[gen.integers(0, pool.size, size=pos_arr.size)]

    exact_matches = 0
    fallback_xz = 0
    fallback_z = 0
    fallback_global = 0

    df_reset = df.reset_index(drop=True)
    parts: dict[str, pd.Series] = {}

    for col in x_cols:
        parts[col] = df_reset[col].iloc[row_x].reset_index(drop=True)
    for col in y_cols:
        parts[col] = df_reset[col].iloc[row_y].reset_index(drop=True)
    for col in z_cols:
        parts[col] = df_reset[col].iloc[z_draw_rows].reset_index(drop=True)

    if w_cols:
        row_w = np.empty(n_out, dtype=np.int64)
        for out_i in range(n_out):
            xk = x_keys[int(row_x[out_i])]
            yk = y_keys[int(row_y[out_i])]
            zk = z_keys[int(z_draw_rows[out_i])]

            pool = xyz_arrs.get((xk, yk, zk))
            if pool is not None:
                row_w[out_i] = int(pool[int(gen.integers(0, pool.size))])
                exact_matches += 1
                continue

            pool = xz_arrs.get((xk, zk))
            if pool is not None:
                row_w[out_i] = int(pool[int(gen.integers(0, pool.size))])
                fallback_xz += 1
                continue

            pool = z_arrs.get(zk)
            if pool is not None:
                row_w[out_i] = int(pool[int(gen.integers(0, pool.size))])
                fallback_z += 1
                continue

            row_w[out_i] = int(gen.integers(0, n_in))
            fallback_global += 1

        for col in w_cols:
            parts[col] = df_reset[col].iloc[row_w].reset_index(drop=True)
    else:
        exact_matches = n_out

    repaired = pd.DataFrame(parts)[list(df.columns)]
    stats = RepairStats(
        n_rows=n_out,
        exact_matches=exact_matches,
        fallback_xz=fallback_xz,
        fallback_z=fallback_z,
        fallback_global=fallback_global,
    )
    return repaired, stats


def simple_decouple_table(
    df: pd.DataFrame,
    constraint: CISpec,
    *,
    side: Mapping[str, str] | None = None,
    domain: Domain | Mapping[str, int] | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Permute Y (and R-side free attributes) within each Z stratum at zero DP cost."""
    if len(df) == 0:
        raise ValueError("Cannot decouple an empty DataFrame.")
    constraint.validate(df.columns)
    gen = _resolve_rng(rng, seed)

    free_cols = list(constraint.free_attrs(df.columns))
    if side is None and domain is not None and len(free_cols) <= 16:
        side = compute_best_split(df, domain, constraint).side
    side_map = dict(side or {})

    move_cols = list(constraint.Y) + [w for w in free_cols if side_map.get(w) == "R"]
    out = df.reset_index(drop=True).copy()

    if len(constraint.Z) == 0:
        perm = gen.permutation(len(out))
        for col in move_cols:
            out[col] = out[col].to_numpy(copy=False)[perm]
        return out

    z_cols = list(constraint.Z)
    z_keys = list(out[z_cols].itertuples(index=False, name=None))
    groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for idx, zk in enumerate(z_keys):
        groups[zk].append(idx)

    for idx_list in groups.values():
        if len(idx_list) <= 1:
            continue
        idx_arr = np.asarray(idx_list, dtype=np.int64)
        perm_idx = idx_arr[gen.permutation(idx_arr.size)]
        for col in move_cols:
            vals = out[col].to_numpy(copy=True)
            vals[idx_arr] = vals[perm_idx]
            out[col] = vals

    return out


def sequential_repair_table(
    df: pd.DataFrame,
    constraints: Sequence[CISpec],
    *,
    method: Literal["optimal", "decouple"] = "optimal",
    cycles: int = 1,
    n: int | None = None,
    domain: Domain | Mapping[str, int] | None = None,
    sides: Mapping[str, Mapping[str, str]] | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply table-level repair sequentially across constraints for `cycles` passes."""
    if method not in ("optimal", "decouple"):
        raise ValueError(f"method must be 'optimal' or 'decouple', got {method!r}.")
    if cycles < 1:
        raise ValueError(f"cycles must be >= 1, got {cycles!r}.")
    validate_constraints(constraints, df.columns)

    gen = _resolve_rng(rng, seed)
    cur = df.reset_index(drop=True).copy()
    if not constraints:
        if n is not None and int(n) != len(cur):
            idx = gen.integers(0, len(cur), size=int(n))
            cur = cur.iloc[idx].reset_index(drop=True)
        return cur, []

    dom_norm = _normalize_domain(domain) if domain is not None else None
    logs: list[dict[str, Any]] = []
    for cycle in range(1, cycles + 1):
        for c in constraints:
            if method == "optimal":
                cur, stats = optimal_repair_table(cur, c, n=n, rng=gen)
                entry: dict[str, Any] = {
                    "cycle": cycle,
                    "constraint": c.name,
                    "method": "optimal",
                    **stats.to_dict(),
                }
            else:
                if n is not None and len(cur) != int(n) and cycle == 1 and c is constraints[0]:
                    idx = gen.integers(0, len(cur), size=int(n))
                    cur = cur.iloc[idx].reset_index(drop=True)
                side_c = sides.get(c.name) if sides is not None else None
                cur = simple_decouple_table(
                    cur, c, side=side_c, domain=domain, rng=gen
                )
                entry = {
                    "cycle": cycle,
                    "constraint": c.name,
                    "method": "decouple",
                    "n_rows": len(cur),
                }
            residual_cmi = {
                c_eval.name: float(empirical_cmi(cur, c_eval, dom_norm))
                for c_eval in constraints
            }
            entry["post_repair_cmi"] = residual_cmi[c.name]
            entry["residual_cmi"] = residual_cmi
            logs.append(entry)

    return cur, logs


class PostRepairSynthesizer(Synthesizer):
    """Wrap an unconstrained Synthesizer and apply post-release CI repair at zero DP cost."""

    def __init__(
        self,
        base: Synthesizer,
        *,
        method: Literal["optimal", "decouple"] = "optimal",
        cycles: int = 1,
        exact_model: bool = False,
        max_exact_cells: int = 1_000_000,
    ) -> None:
        if method not in ("optimal", "decouple"):
            raise ValueError(f"method must be 'optimal' or 'decouple', got {method!r}.")
        if cycles < 1:
            raise ValueError(f"cycles must be >= 1, got {cycles!r}.")
        self.base = base
        self.method: Literal["optimal", "decouple"] = method
        self.cycles = int(cycles)
        self.exact_model = bool(exact_model)
        self.max_exact_cells = int(max_exact_cells)
        suffix = "+repair" if method == "optimal" else "+decouple"
        self.name = f"{base.name}{suffix}"

    def fit(
        self,
        data: Dataset,
        domain: Domain,
        constraints: Sequence[CISpec],
        rho: float,
        seed: int,
    ) -> FitResult:
        dom = _normalize_domain(domain)
        constraints_list = list(constraints)
        validate_constraints(constraints_list, dom.attrs)

        base_res = self.base.fit(data, dom, [], rho, seed)
        base_res.ledger.record_post_processing(f"post_{self.method}")

        repaired_model: ArrayModel | None = None
        if (
            self.exact_model
            and self.method == "optimal"
            and len(constraints_list) == 1
            and base_res.model is not None
            and dom.size() <= self.max_exact_cells
        ):
            repaired_model = optimal_repair_model(
                base_res.model,
                constraints_list[0],
                max_cells=self.max_exact_cells,
            )

        repair_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), 0x52455041])
        )
        structure = dict(base_res.structure)
        structure["repair_method"] = self.method
        structure["repair_cycles"] = self.cycles
        structure["repair_constraints"] = [c.name for c in constraints_list]
        structure["last_repair_logs"] = []

        def _sample(n: int) -> pd.DataFrame:
            if repaired_model is not None:
                return repaired_model.sample(n, rng=repair_rng)
            raw_df = base_res.sample(n)
            repaired_df, logs = sequential_repair_table(
                raw_df,
                constraints_list,
                method=self.method,
                cycles=self.cycles,
                n=n,
                domain=dom,
                rng=repair_rng,
            )
            structure["last_repair_logs"] = logs
            return repaired_df

        return FitResult(
            model=repaired_model,
            sample_fn=_sample,
            structure=structure,
            ledger=base_res.ledger,
            timings=dict(base_res.timings),
        )
