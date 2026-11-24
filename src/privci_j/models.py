"""Model wrappers and exact/empirical probability & CMI helpers (in nats by default)."""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from mbi import Domain
import numpy as np
import pandas as pd

from privci_j.constraints import CISpec


@runtime_checkable
class ProbModel(Protocol):
    """Protocol for probabilistic models exposing exact normalized marginals."""

    @property
    def domain(self) -> Domain: ...

    def marginal(self, attrs: Sequence[str]) -> np.ndarray: ...


def _normalize_domain(dom: Any) -> Domain:
    """Coerce an mbi/vendored Domain or {attr: size} mapping into an mbi.Domain."""
    if isinstance(dom, Domain):
        return dom
    if isinstance(dom, Mapping):
        return Domain(list(dom.keys()), [int(v) for v in dom.values()])
    if hasattr(dom, "attrs") and hasattr(dom, "shape"):
        return Domain(list(dom.attrs), [int(v) for v in dom.shape])
    raise TypeError(f"Cannot convert {type(dom)!r} to mbi.Domain.")


def _normalize_attrs(attrs: str | Sequence[str], domain: Domain) -> tuple[str, ...]:
    if isinstance(attrs, str):
        attrs_t = (attrs,)
    else:
        attrs_t = tuple(str(a) for a in attrs)
    if len(attrs_t) != len(set(attrs_t)):
        raise ValueError(f"Duplicate attributes in query {attrs_t}.")
    missing = [a for a in attrs_t if a not in domain]
    if missing:
        raise ValueError(f"Unknown attribute(s) {missing} not in domain {domain.attrs}.")
    return attrs_t


class PGMModel:
    """ProbModel wrapper for mbi 1.0.0 MarkovRandomField and vendored GraphicalModel."""

    def __init__(
        self,
        est: Any,
        original_domain: Domain | Mapping[str, int] | None = None,
        supports: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        if not hasattr(est, "project") or not hasattr(est, "domain"):
            raise TypeError(f"est must expose .project() and .domain, got {type(est)!r}.")
        self.est = est
        self._domain = _normalize_domain(
            original_domain if original_domain is not None else est.domain
        )
        if supports is not None:
            self._supports: dict[str, np.ndarray] | None = {
                str(k): np.asarray(v, dtype=bool) for k, v in supports.items()
            }
            for col, sup in self._supports.items():
                if col not in self._domain:
                    raise ValueError(f"Support column {col!r} not in domain.")
                if sup.ndim != 1 or sup.size != self._domain[col]:
                    raise ValueError(
                        f"Support mask for {col!r} has length {sup.size}, "
                        f"expected {self._domain[col]}."
                    )
        else:
            self._supports = None

    @property
    def domain(self) -> Domain:
        return self._domain

    def _decompress_marginal(self, arr: np.ndarray, attrs: tuple[str, ...]) -> np.ndarray:
        if self._supports is None:
            return arr
        out = arr
        for ax, col in enumerate(attrs):
            sup = self._supports.get(col)
            if sup is None or sup.all():
                continue
            kept_idx = np.where(sup)[0]
            tail_idx = np.where(~sup)[0]
            size_kept = int(kept_idx.size)
            expected_comp_size = size_kept + 1
            if out.shape[ax] != expected_comp_size:
                raise ValueError(
                    f"Compressed marginal axis {ax} ('{col}') has size {out.shape[ax]}, "
                    f"expected {expected_comp_size}."
                )
            new_shape = list(out.shape)
            new_shape[ax] = int(sup.size)
            expanded = np.zeros(new_shape, dtype=np.float64)

            if size_kept > 0:
                dst_kept = [slice(None)] * out.ndim
                src_kept = [slice(None)] * out.ndim
                dst_kept[ax] = kept_idx
                src_kept[ax] = slice(0, size_kept)
                expanded[tuple(dst_kept)] = out[tuple(src_kept)]

            if tail_idx.size > 0:
                src_other = [slice(None)] * out.ndim
                src_other[ax] = slice(size_kept, size_kept + 1)
                other_mass = out[tuple(src_other)] / float(tail_idx.size)
                dst_tail = [slice(None)] * out.ndim
                dst_tail[ax] = tail_idx
                expanded[tuple(dst_tail)] = other_mass

            out = expanded
        return out

    def marginal(self, attrs: Sequence[str]) -> np.ndarray:
        attrs_t = _normalize_attrs(attrs, self._domain)
        if len(attrs_t) == 0:
            return np.array(1.0, dtype=np.float64)

        # Always pass a tuple so both mbi 1.0.0 and vendored GraphicalModel accept it.
        factor = self.est.project(attrs_t)
        arr = np.asarray(factor.datavector(flatten=False), dtype=np.float64)
        arr = np.clip(arr, 0.0, None)
        total = float(arr.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"Model marginal over {attrs_t} has non-positive sum {total!r}.")
        arr = arr / total
        arr = self._decompress_marginal(arr, attrs_t)

        expected_shape = tuple(self._domain[a] for a in attrs_t)
        if arr.shape != expected_shape:
            raise ValueError(
                f"Marginal shape {arr.shape} does not match expected {expected_shape}."
            )
        arr = arr / float(arr.sum())
        return arr

    def sample(
        self,
        n: int,
        *,
        method: str = "sample",
        undo_compress_fn: Callable[[Any], Any] | None = None,
        rng: np.random.Generator | None = None,
    ) -> pd.DataFrame:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        sig = inspect.signature(self.est.synthetic_data)
        if "method" in sig.parameters:
            synth = self.est.synthetic_data(rows=int(n), method=method)
        else:
            synth = self.est.synthetic_data(rows=int(n))

        if undo_compress_fn is not None:
            synth = undo_compress_fn(synth)
            df = synth.df.copy()
        else:
            df = synth.df.copy()
            if self._supports is not None:
                for col, sup in self._supports.items():
                    if col not in df.columns or sup.all():
                        continue
                    kept_idx = np.where(sup)[0]
                    tail_idx = np.where(~sup)[0]
                    other_code = int(kept_idx.size)
                    vals = df[col].to_numpy(dtype=np.int64, copy=True)
                    mask_other = vals == other_code
                    if mask_other.any() and tail_idx.size > 0:
                        if rng is not None:
                            vals[mask_other] = rng.choice(tail_idx, size=int(mask_other.sum()))
                        else:
                            vals[mask_other] = np.random.choice(tail_idx, size=int(mask_other.sum()))
                    vals[~mask_other] = kept_idx[vals[~mask_other]]
                    df[col] = vals

        return df.loc[:, list(self._domain.attrs)].reset_index(drop=True)


class ArrayModel:
    """Exact discrete joint distribution backed by an explicit probability tensor."""

    def __init__(self, domain: Domain | Mapping[str, int], probs: np.ndarray) -> None:
        self._domain = _normalize_domain(domain)
        arr = np.asarray(probs, dtype=np.float64)
        if arr.shape != self._domain.shape:
            raise ValueError(f"probs shape {arr.shape} != domain shape {self._domain.shape}.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("probs must be finite and non-negative.")
        total = float(arr.sum())
        if total <= 0.0:
            raise ValueError("probs must have positive sum.")
        self._probs: np.ndarray = arr / total

    @property
    def domain(self) -> Domain:
        return self._domain

    def marginal(self, attrs: Sequence[str]) -> np.ndarray:
        attrs_t = _normalize_attrs(attrs, self._domain)
        if len(attrs_t) == 0:
            return np.array(1.0, dtype=np.float64)
        keep_set = set(attrs_t)
        sum_axes = tuple(i for i, a in enumerate(self._domain.attrs) if a not in keep_set)
        reduced = self._probs.sum(axis=sum_axes) if sum_axes else self._probs
        remaining = [a for a in self._domain.attrs if a in keep_set]
        perm = [remaining.index(a) for a in attrs_t]
        out = np.transpose(reduced, perm).copy()
        return out / float(out.sum())

    def sample(self, n: int, *, rng: np.random.Generator | None = None) -> pd.DataFrame:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        flat = self._probs.ravel()
        flat = flat / flat.sum()
        if rng is not None:
            idx = rng.choice(flat.size, size=int(n), replace=True, p=flat)
        else:
            idx = np.random.choice(flat.size, size=int(n), replace=True, p=flat)
        coords = np.unravel_index(idx, self._domain.shape)
        data = {attr: coords[i] for i, attr in enumerate(self._domain.attrs)}
        return pd.DataFrame(data)


def _log_base(vals: np.ndarray, base: float) -> np.ndarray:
    if base <= 0.0 or base == 1.0 or not math.isfinite(base):
        raise ValueError(f"Logarithm base must be finite, > 0, and != 1, got {base!r}.")
    if base == math.e:
        return np.log(vals)
    return np.log(vals) / math.log(base)


def entropy_from_probs(probs: np.ndarray, *, base: float = math.e) -> float:
    """Compute discrete Shannon entropy H(P) in the specified log base (nats by default)."""
    arr = np.asarray(probs, dtype=np.float64).ravel()
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities must be finite and non-negative.")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Probability array must have positive sum.")
    p = arr / total
    mask = p > 0.0
    pm = p[mask]
    return float(-np.sum(pm * _log_base(pm, base)))


def cmi_from_joint(
    joint_xyz: np.ndarray,
    n_x: int,
    n_y: int,
    n_z: int,
    *,
    base: float = math.e,
) -> float:
    """Compute exact CMI(X; Y | Z) from a joint tensor ordered (*X, *Y, *Z)."""
    if n_x < 1 or n_y < 1 or n_z < 0:
        raise ValueError(f"Expected n_x >= 1, n_y >= 1, n_z >= 0; got {(n_x, n_y, n_z)}.")
    p_xyz = np.asarray(joint_xyz, dtype=np.float64)
    if p_xyz.ndim != n_x + n_y + n_z:
        raise ValueError(
            f"joint_xyz.ndim ({p_xyz.ndim}) != n_x + n_y + n_z ({n_x + n_y + n_z})."
        )
    if np.any(p_xyz < 0.0) or not np.all(np.isfinite(p_xyz)):
        raise ValueError("joint_xyz must be finite and non-negative.")
    total = float(p_xyz.sum())
    if total <= 0.0:
        raise ValueError("joint_xyz must have positive sum.")
    p_xyz = p_xyz / total

    x_axes = tuple(range(0, n_x))
    y_axes = tuple(range(n_x, n_x + n_y))

    if n_z == 0:
        p_x = p_xyz.sum(axis=y_axes)
        p_y = p_xyz.sum(axis=x_axes)
        cmi = (
            entropy_from_probs(p_x, base=base)
            + entropy_from_probs(p_y, base=base)
            - entropy_from_probs(p_xyz, base=base)
        )
    else:
        p_xz = p_xyz.sum(axis=y_axes)
        p_yz = p_xyz.sum(axis=x_axes)
        p_z = p_xyz.sum(axis=x_axes + y_axes)
        cmi = (
            entropy_from_probs(p_xz, base=base)
            + entropy_from_probs(p_yz, base=base)
            - entropy_from_probs(p_xyz, base=base)
            - entropy_from_probs(p_z, base=base)
        )

    return max(0.0, float(cmi))


def exact_model_cmi(
    model: ProbModel,
    constraint: CISpec,
    *,
    base: float = math.e,
) -> float:
    """Compute exact model-level CMI(X; Y | Z) via model.marginal(X + Y + Z)."""
    constraint.validate(model.domain.attrs)
    joint = model.marginal(constraint.all_attrs())
    return cmi_from_joint(
        joint,
        len(constraint.X),
        len(constraint.Y),
        len(constraint.Z),
        base=base,
    )


def empirical_marginal(
    df: pd.DataFrame,
    domain: Domain | Mapping[str, int],
    attrs: Sequence[str],
) -> np.ndarray:
    """Compute exact normalized empirical marginal tensor from integer-coded DataFrame."""
    if len(df) == 0:
        raise ValueError("Cannot compute empirical marginal from an empty DataFrame.")
    dom = _normalize_domain(domain)
    attrs_t = _normalize_attrs(attrs, dom)
    if len(attrs_t) == 0:
        return np.array(1.0, dtype=np.float64)

    shape = tuple(dom[a] for a in attrs_t)
    cols = []
    for a, card in zip(attrs_t, shape):
        arr = df[a].to_numpy(dtype=np.int64, copy=False)
        if np.any(arr < 0) or np.any(arr >= card):
            raise ValueError(
                f"Column '{a}' contains out-of-domain values outside [0, {card - 1}]."
            )
        cols.append(arr)

    flat_idx = np.ravel_multi_index(cols, dims=shape)
    counts = np.bincount(flat_idx, minlength=int(np.prod(shape))).astype(np.float64)
    return (counts / float(len(df))).reshape(shape)


def _empirical_probs_for_cols(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Compute empirical probability vector over unique rows of df[cols] without smoothing."""
    if len(cols) == 0:
        return np.array([1.0], dtype=np.float64)
    counts = df.groupby(list(cols), sort=False, dropna=False).size().to_numpy(dtype=np.float64)
    return counts / float(len(df))


def empirical_cmi(
    df: pd.DataFrame,
    constraint: CISpec,
    domain: Domain | Mapping[str, int] | None = None,
    *,
    base: float = math.e,
) -> float:
    """Compute exact unsmoothed empirical CMI(X; Y | Z) from a DataFrame."""
    if len(df) == 0:
        raise ValueError("Cannot compute empirical CMI from an empty DataFrame.")
    constraint.validate(df.columns)

    if domain is not None:
        dom = _normalize_domain(domain)
        constraint.validate(dom.attrs)
        if dom.size(constraint.all_attrs()) <= 1_000_000:
            joint = empirical_marginal(df, dom, constraint.all_attrs())
            return cmi_from_joint(
                joint,
                len(constraint.X),
                len(constraint.Y),
                len(constraint.Z),
                base=base,
            )

    p_xyz = _empirical_probs_for_cols(df, constraint.all_attrs())
    if len(constraint.Z) == 0:
        p_x = _empirical_probs_for_cols(df, constraint.X)
        p_y = _empirical_probs_for_cols(df, constraint.Y)
        cmi = (
            entropy_from_probs(p_x, base=base)
            + entropy_from_probs(p_y, base=base)
            - entropy_from_probs(p_xyz, base=base)
        )
    else:
        p_xz = _empirical_probs_for_cols(df, constraint.X + constraint.Z)
        p_yz = _empirical_probs_for_cols(df, constraint.Y + constraint.Z)
        p_z = _empirical_probs_for_cols(df, constraint.Z)
        cmi = (
            entropy_from_probs(p_xz, base=base)
            + entropy_from_probs(p_yz, base=base)
            - entropy_from_probs(p_xyz, base=base)
            - entropy_from_probs(p_z, base=base)
        )
    return max(0.0, float(cmi))


def kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    *,
    base: float = math.e,
) -> float:
    """Compute exact KL(p || q) without smoothing; returns inf if p > 0 where q == 0."""
    p_arr = np.asarray(p, dtype=np.float64).ravel()
    q_arr = np.asarray(q, dtype=np.float64).ravel()
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Shape mismatch: {p_arr.shape} vs {q_arr.shape}.")
    if np.any(p_arr < 0.0) or np.any(q_arr < 0.0):
        raise ValueError("Distributions must be non-negative.")
    ps, qs = float(p_arr.sum()), float(q_arr.sum())
    if ps <= 0.0 or qs <= 0.0:
        raise ValueError("Distributions must have positive sum.")

    p_norm = p_arr / ps
    q_norm = q_arr / qs
    pos = p_norm > 0.0
    if np.any(q_norm[pos] == 0.0):
        return float("inf")
    ratio = p_norm[pos] / q_norm[pos]
    kl = float(np.sum(p_norm[pos] * _log_base(ratio, base)))
    return max(0.0, kl)


def cmi_sampling_floor(
    domain: Domain | Mapping[str, int],
    constraint: CISpec,
    n: int,
) -> float:
    """Return asymptotic expected empirical CMI under CI: (|X|-1)(|Y|-1)|Z| / (2n) in nats."""
    if n <= 0:
        raise ValueError(f"Sample size n must be > 0, got {n}.")
    dom = _normalize_domain(domain)
    constraint.validate(dom.attrs)
    card_x = dom.size(constraint.X)
    card_y = dom.size(constraint.Y)
    card_z = dom.size(constraint.Z) if len(constraint.Z) > 0 else 1
    return float((card_x - 1) * (card_y - 1) * card_z) / (2.0 * float(n))
