"""Controlled synthetic B4 benchmark with exact ground-truth DGP & CI quantities."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

from mbi import Dataset, Domain
import numpy as np
import pandas as pd

from privci_j.constraints import CISpec, DatasetSpec
from privci_j.metrics.theory import bestsplit_waterfall_model, compute_best_split_model
from privci_j.models import ArrayModel, ProbModel, _normalize_attrs, exact_model_cmi
from privci_j.repair import optimal_repair_model
from privci_j.seeding import set_global_seed


def _validate_prob(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}.")
    return fval


def _default_free_counts(d: int, m: int) -> tuple[int, int, int]:
    """Return the default (n_x_only, n_y_only, n_noise) split for (d, m)."""
    r = d - 3 - m
    if r <= 0:
        return (0, 0, 0)
    if r == 1:
        return (1, 0, 0)
    if r == 2:
        return (1, 1, 0)
    base = r // 3
    rem = r % 3
    return (
        base + (1 if rem >= 1 else 0),
        base + (1 if rem >= 2 else 0),
        base,
    )


@dataclass(frozen=True)
class B4Spec:
    """Configuration for a B4 controlled synthetic Bayesian-network scenario."""

    a: float = 0.4
    b: float = 0.4
    c: float = 0.0
    m: int = 1
    k: int = 2
    d: int = 6
    k_z: int | None = None
    s_z: float = 0.3
    one_sided_strength: float = 0.6
    n_x_only: int | None = None
    n_y_only: int | None = None
    n_noise: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", _validate_prob(self.a, "a"))
        object.__setattr__(self, "b", _validate_prob(self.b, "b"))
        object.__setattr__(self, "c", _validate_prob(self.c, "c"))
        object.__setattr__(self, "s_z", _validate_prob(self.s_z, "s_z"))
        object.__setattr__(
            self,
            "one_sided_strength",
            _validate_prob(self.one_sided_strength, "one_sided_strength"),
        )

        if isinstance(self.m, bool) or not isinstance(self.m, (int, np.integer)) or int(self.m) < 0:
            raise ValueError(f"m must be an integer >= 0, got {self.m!r}.")
        if isinstance(self.k, bool) or not isinstance(self.k, (int, np.integer)) or int(self.k) < 2:
            raise ValueError(f"k must be an integer >= 2, got {self.k!r}.")
        if isinstance(self.d, bool) or not isinstance(self.d, (int, np.integer)):
            raise ValueError(f"d must be an integer, got {self.d!r}.")

        m_int = int(self.m)
        k_int = int(self.k)
        d_int = int(self.d)
        if d_int < 3 + m_int:
            raise ValueError(f"d ({d_int}) must be >= 3 + m ({3 + m_int}).")

        if self.k_z is not None:
            if isinstance(self.k_z, bool) or not isinstance(self.k_z, (int, np.integer)) or int(self.k_z) < 2:
                raise ValueError(f"k_z must be an integer >= 2, got {self.k_z!r}.")
            object.__setattr__(self, "k_z", int(self.k_z))

        object.__setattr__(self, "m", m_int)
        object.__setattr__(self, "k", k_int)
        object.__setattr__(self, "d", d_int)

        r = d_int - 3 - m_int
        specified = (self.n_x_only, self.n_y_only, self.n_noise)
        if all(v is None for v in specified):
            nx, ny, nn = _default_free_counts(d_int, m_int)
        else:
            nx = 0 if self.n_x_only is None else int(self.n_x_only)
            ny = 0 if self.n_y_only is None else int(self.n_y_only)
            nn = 0 if self.n_noise is None else int(self.n_noise)
            if nx < 0 or ny < 0 or nn < 0:
                raise ValueError(
                    f"Free attribute counts must be >= 0, got {(nx, ny, nn)}."
                )
            if nx + ny + nn != r:
                raise ValueError(
                    f"n_x_only + n_y_only + n_noise = {nx + ny + nn} != d - 3 - m = {r}."
                )
            object.__setattr__(self, "n_x_only", nx)
            object.__setattr__(self, "n_y_only", ny)
            object.__setattr__(self, "n_noise", nn)

    @property
    def effective_k_z(self) -> int:
        return self.k if self.k_z is None else int(self.k_z)

    def free_counts(self) -> tuple[int, int, int]:
        """Return (n_x_only, n_y_only, n_noise)."""
        if self.n_x_only is None and self.n_y_only is None and self.n_noise is None:
            return _default_free_counts(self.d, self.m)
        return (
            0 if self.n_x_only is None else int(self.n_x_only),
            0 if self.n_y_only is None else int(self.n_y_only),
            0 if self.n_noise is None else int(self.n_noise),
        )

    def attr_names(self) -> list[str]:
        """Return canonical attribute names in topological DGP order."""
        nx, ny, nn = self.free_counts()
        names = ["Z", "X", "Y"]
        names.extend(f"W{i}" for i in range(1, self.m + 1))
        names.extend(f"UX{i}" for i in range(1, nx + 1))
        names.extend(f"UY{i}" for i in range(1, ny + 1))
        names.extend(f"N{i}" for i in range(1, nn + 1))
        return names

    def to_dict(self) -> dict[str, Any]:
        nx, ny, nn = self.free_counts()
        return {
            "a": float(self.a),
            "b": float(self.b),
            "c": float(self.c),
            "m": int(self.m),
            "k": int(self.k),
            "d": int(self.d),
            "k_z": int(self.effective_k_z),
            "s_z": float(self.s_z),
            "one_sided_strength": float(self.one_sided_strength),
            "n_x_only": int(nx),
            "n_y_only": int(ny),
            "n_noise": int(nn),
        }


def _fmt_num(val: float) -> str:
    txt = f"{float(val):g}"
    return txt.replace(".", "p")


def b4_scenario_name(spec: B4Spec) -> str:
    """Return canonical filesystem-safe identifier for a B4Spec."""
    parts = [
        "b4",
        f"a{_fmt_num(spec.a)}",
        f"b{_fmt_num(spec.b)}",
        f"c{_fmt_num(spec.c)}",
        f"m{spec.m}",
        f"k{spec.k}",
        f"d{spec.d}",
    ]
    if spec.effective_k_z != spec.k:
        parts.append(f"kz{spec.effective_k_z}")
    if not math.isclose(spec.s_z, 0.3, rel_tol=0.0, abs_tol=1e-12):
        parts.append(f"sz{_fmt_num(spec.s_z)}")
    if not math.isclose(spec.one_sided_strength, 0.6, rel_tol=0.0, abs_tol=1e-12):
        parts.append(f"os{_fmt_num(spec.one_sided_strength)}")
    resolved = spec.free_counts()
    if resolved != _default_free_counts(spec.d, spec.m):
        nx, ny, nn = resolved
        parts.append(f"f{nx}_{ny}_{nn}")
    return "_".join(parts)


def _copy_channel_cpt(parent_k: int, child_k: int, strength: float) -> np.ndarray:
    """Return P(child | parent) of shape (parent_k, child_k) under copy-with-prob channel."""
    cpt = np.full((parent_k, child_k), (1.0 - float(strength)) / float(child_k), dtype=np.float64)
    p_idx = np.arange(parent_k, dtype=np.int64)
    c_idx = p_idx % child_k
    cpt[p_idx, c_idx] += float(strength)
    return cpt


def _build_b4_core_joint(spec: B4Spec) -> tuple[tuple[str, ...], np.ndarray]:
    """Build exact core joint distribution over (Z, X, W1..Wm, Y)."""
    k = spec.k
    k_z = spec.effective_k_z
    m = spec.m
    core_attrs = ("Z", "X") + tuple(f"W{i}" for i in range(1, m + 1)) + ("Y",)

    p_z = np.full((k_z,), 1.0 / float(k_z), dtype=np.float64)
    p_x_given_z = _copy_channel_cpt(k_z, k, spec.s_z)
    p_zx = p_z[:, None] * p_x_given_z  # (k_z, k)

    p_w_given_x = _copy_channel_cpt(k, k, spec.a)

    # Start with P(Z, X, W1..Wm)
    joint = p_zx
    for _ in range(m):
        # Multiply P(W_i | X) along axis 1 (X) and append new W_i axis at end.
        ndim = joint.ndim
        w_bcast = p_w_given_x.reshape((1, k) + (1,) * (ndim - 2) + (k,))
        joint = joint[..., None] * w_bcast

    # Build P(Y | Z, X, W1..Wm) with hierarchical copy mixture
    b_eff = spec.b if m > 0 else 0.0
    c = spec.c
    s_z = spec.s_z

    # Grid of indices for (Z, X, W1..Wm)
    parent_shape = (k_z, k) + (k,) * m
    p_y_given_parents = np.full(
        parent_shape + (k,),
        (1.0 - b_eff) * (1.0 - c) * (1.0 - s_z) / float(k),
        dtype=np.float64,
    )

    z_vals = np.arange(k_z, dtype=np.int64) % k
    x_vals = np.arange(k, dtype=np.int64)
    y_vals = np.arange(k, dtype=np.int64)

    # Add Z -> Y term
    z_match = (z_vals[:, None] == y_vals[None, :]).astype(np.float64)  # (k_z, k)
    z_shape = (k_z,) + (1,) * (1 + m) + (k,)
    p_y_given_parents += (1.0 - b_eff) * (1.0 - c) * s_z * z_match.reshape(z_shape)

    # Add X -> Y direct residual term
    x_match = (x_vals[:, None] == y_vals[None, :]).astype(np.float64)  # (k, k)
    x_shape = (1, k) + (1,) * m + (k,)
    p_y_given_parents += (1.0 - b_eff) * c * x_match.reshape(x_shape)

    # Add W_i -> Y proxy terms
    if m > 0:
        w_match = np.eye(k, dtype=np.float64)
        w_weight = b_eff / float(m)
        for i in range(m):
            w_shape = [1] * (len(parent_shape) + 1)
            w_shape[2 + i] = k
            w_shape[-1] = k
            p_y_given_parents += w_weight * w_match.reshape(w_shape)

    core_joint = joint[..., None] * p_y_given_parents
    core_joint = core_joint / float(core_joint.sum())
    return core_attrs, core_joint


def _multiply_and_marginalize(
    core_attrs: tuple[str, ...],
    core_joint: np.ndarray,
    extra_factors: list[tuple[tuple[str, ...], np.ndarray]],
    keep_attrs: tuple[str, ...],
) -> np.ndarray:
    """Exact variable elimination over core_joint + queried UX/UY/N factors."""
    # Sum core_joint down to attrs in keep_attrs or needed by extra_factors
    needed_core = set(keep_attrs)
    for scope, _ in extra_factors:
        needed_core.update(scope)
    sum_core_axes = tuple(i for i, a in enumerate(core_attrs) if a not in needed_core)
    if sum_core_axes:
        cur_arr = core_joint.sum(axis=sum_core_axes)
        cur_attrs = [a for a in core_attrs if a in needed_core]
    else:
        cur_arr = core_joint
        cur_attrs = list(core_attrs)

    # Multiply extra factors one by one and eliminate unqueried parents immediately
    keep_set = set(keep_attrs)
    for scope, f_arr in extra_factors:
        if len(scope) == 1:
            # Independent unary factor (e.g., N_j)
            attr = scope[0]
            cur_arr = cur_arr[..., None] * f_arr.reshape((1,) * len(cur_attrs) + (f_arr.size,))
            cur_attrs.append(attr)
        else:
            parent_attr, child_attr = scope
            p_ax = cur_attrs.index(parent_attr)
            b_shape = [1] * (len(cur_attrs) + 1)
            b_shape[p_ax] = f_arr.shape[0]
            b_shape[-1] = f_arr.shape[1]
            cur_arr = cur_arr[..., None] * f_arr.reshape(b_shape)
            cur_attrs.append(child_attr)

    # Marginalize out any helper core attrs (e.g. X or Y) not in keep_set
    drop_axes = tuple(i for i, a in enumerate(cur_attrs) if a not in keep_set)
    if drop_axes:
        cur_arr = cur_arr.sum(axis=drop_axes)
        cur_attrs = [a for a in cur_attrs if a in keep_set]

    perm = [cur_attrs.index(a) for a in keep_attrs]
    out = np.transpose(cur_arr, perm).copy()
    return out / float(out.sum())


class SyntheticBNModel:
    """Exact Bayesian-network ProbModel for B4 supporting O(1)-memory small queries & ancestral sampling."""

    def __init__(self, spec: B4Spec, domain: Domain) -> None:
        self._spec = spec
        self._domain = domain
        self._core_attrs, self._core_joint = _build_b4_core_joint(spec)
        self._core_set = set(self._core_attrs)
        self._one_sided_cpt = _copy_channel_cpt(spec.k, spec.k, spec.one_sided_strength)
        self._noise_prob = np.full((spec.k,), 1.0 / float(spec.k), dtype=np.float64)

        nx, ny, nn = spec.free_counts()
        self._ux_set = {f"UX{i}" for i in range(1, nx + 1)}
        self._uy_set = {f"UY{i}" for i in range(1, ny + 1)}
        self._noise_set = {f"N{i}" for i in range(1, nn + 1)}

    @property
    def domain(self) -> Domain:
        return self._domain

    @property
    def spec(self) -> B4Spec:
        return self._spec

    def marginal(self, attrs: Sequence[str]) -> np.ndarray:
        attrs_t = _normalize_attrs(attrs, self._domain)
        if len(attrs_t) == 0:
            return np.array(1.0, dtype=np.float64)

        extra_factors: list[tuple[tuple[str, ...], np.ndarray]] = []
        for a in attrs_t:
            if a in self._core_set:
                continue
            if a in self._ux_set:
                extra_factors.append((("X", a), self._one_sided_cpt))
            elif a in self._uy_set:
                extra_factors.append((("Y", a), self._one_sided_cpt))
            elif a in self._noise_set:
                extra_factors.append(((a,), self._noise_prob))
            else:
                raise ValueError(f"Unknown B4 attribute {a!r}.")

        return _multiply_and_marginalize(
            self._core_attrs,
            self._core_joint,
            extra_factors,
            attrs_t,
        )

    def sample(self, n: int, *, rng: np.random.Generator | None = None) -> pd.DataFrame:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        gen = rng if rng is not None else np.random.default_rng()
        n_int = int(n)
        k = self._spec.k
        k_z = self._spec.effective_k_z
        m = self._spec.m
        nx, ny, nn = self._spec.free_counts()

        def _copy_or_uniform(parent_vals: np.ndarray, strength: float) -> np.ndarray:
            rand_vals = gen.integers(0, k, size=n_int, dtype=np.int64)
            if strength <= 0.0:
                return rand_vals
            if strength >= 1.0:
                return (parent_vals % k).astype(np.int64, copy=False)
            mask = gen.random(n_int) < strength
            return np.where(mask, parent_vals % k, rand_vals).astype(np.int64)

        cols: dict[str, np.ndarray] = {}
        z = gen.integers(0, k_z, size=n_int, dtype=np.int64)
        cols["Z"] = z

        x = _copy_or_uniform(z, self._spec.s_z)
        cols["X"] = x

        w_list: list[np.ndarray] = []
        for i in range(1, m + 1):
            wi = _copy_or_uniform(x, self._spec.a)
            cols[f"W{i}"] = wi
            w_list.append(wi)

        b_eff = self._spec.b if m > 0 else 0.0
        c = self._spec.c
        s_z = self._spec.s_z

        p_copy_w = b_eff
        p_copy_x = p_copy_w + (1.0 - b_eff) * c
        p_copy_z = p_copy_x + (1.0 - b_eff) * (1.0 - c) * s_z

        u = gen.random(n_int)
        y = gen.integers(0, k, size=n_int, dtype=np.int64)
        if m > 0 and p_copy_w > 0.0:
            w_stack = np.stack(w_list, axis=1)
            w_idx = gen.integers(0, m, size=n_int)
            w_choice = w_stack[np.arange(n_int), w_idx]
            mask_w = u < p_copy_w
            y = np.where(mask_w, w_choice, y)
        if p_copy_x > p_copy_w:
            mask_x = (u >= p_copy_w) & (u < p_copy_x)
            y = np.where(mask_x, x, y)
        if p_copy_z > p_copy_x:
            mask_z = (u >= p_copy_x) & (u < p_copy_z)
            y = np.where(mask_z, z % k, y)
        cols["Y"] = y.astype(np.int64, copy=False)

        for i in range(1, nx + 1):
            cols[f"UX{i}"] = _copy_or_uniform(x, self._spec.one_sided_strength)
        for i in range(1, ny + 1):
            cols[f"UY{i}"] = _copy_or_uniform(y, self._spec.one_sided_strength)
        for i in range(1, nn + 1):
            cols[f"N{i}"] = gen.integers(0, k, size=n_int, dtype=np.int64)

        return pd.DataFrame({attr: cols[attr] for attr in self._domain.attrs})


def build_b4_model(
    spec: B4Spec,
    *,
    max_exact_cells: int = 1_000_000,
) -> tuple[ArrayModel | SyntheticBNModel, Domain, DatasetSpec]:
    """Construct the exact B4 model (ArrayModel if <= max_exact_cells, else SyntheticBNModel)."""
    attrs = spec.attr_names()
    cards = [spec.effective_k_z if a == "Z" else spec.k for a in attrs]
    dom = Domain(attrs, cards)

    constraint = CISpec(name="main", X=("X",), Y=("Y",), Z=("Z",))
    ds_spec = DatasetSpec(
        name=b4_scenario_name(spec),
        roles={
            "protected": ("X",),
            "outcome": ("Y",),
            "admissible": ("Z",),
        },
        constraints=(constraint,),
        ml={
            "inputs": [a for a in attrs if a != "Y"],
            "label": "Y",
            "protected": "X",
        },
        data_dir=None,
    )
    ds_spec.validate(dom.attrs)

    bn_model = SyntheticBNModel(spec, dom)
    if dom.size() <= max_exact_cells:
        full_probs = bn_model.marginal(dom.attrs)
        return ArrayModel(dom, full_probs), dom, ds_spec
    return bn_model, dom, ds_spec


@dataclass(frozen=True)
class SyntheticBenchmarkData:
    """Generated B4 dataset together with exact ground-truth model, Q*, and diagnostics."""

    dataset: str
    b4_spec: B4Spec
    spec: DatasetSpec
    domain: Domain
    train: Dataset
    test: Dataset | None
    true_model: ArrayModel | SyntheticBNModel
    true_opt_repair: ArrayModel | None
    truth: dict[str, Any]


def generate_b4_dataset(
    spec: B4Spec,
    n: int,
    seed: int,
    *,
    n_test: int = 0,
    max_exact_cells: int = 1_000_000,
) -> SyntheticBenchmarkData:
    """Deterministically generate a B4 synthetic dataset and exact population truth."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError(f"n must be an integer > 0, got {n!r}.")
    if isinstance(n_test, bool) or not isinstance(n_test, (int, np.integer)) or int(n_test) < 0:
        raise ValueError(f"n_test must be an integer >= 0, got {n_test!r}.")

    n_int = int(n)
    n_test_int = int(n_test)
    seed_state = set_global_seed(seed)

    true_model, dom, ds_spec = build_b4_model(spec, max_exact_cells=max_exact_cells)
    primary = ds_spec.constraints[0]

    # Always sample via SyntheticBNModel (fast O(n * d) ancestral sampling) using seed_state.np_rng
    sampler = (
        SyntheticBNModel(spec, dom)
        if isinstance(true_model, ArrayModel)
        else true_model
    )
    train_df = sampler.sample(n_int, rng=seed_state.np_rng)
    test_df = sampler.sample(n_test_int, rng=seed_state.np_rng) if n_test_int > 0 else None

    true_repair_cost = exact_model_cmi(true_model, primary)
    truth: dict[str, Any] = {
        "true_repair_cost": float(true_repair_cost),
    }

    true_opt_repair: ArrayModel | None = None
    if isinstance(true_model, ArrayModel):
        true_opt_repair = optimal_repair_model(
            true_model, primary, max_cells=max_exact_cells
        )
        free = primary.free_attrs(dom.attrs)
        if len(free) <= 16:
            bs = compute_best_split_model(
                true_model, primary, max_free=16, max_cells=max_exact_cells
            )
            wf = bestsplit_waterfall_model(
                true_model, bs, max_cells=max_exact_cells
            )
            truth["true_bestsplit_cost"] = float(bs.bestsplit_cost)
            truth["true_price"] = float(bs.price)
            truth["true_side"] = dict(bs.side)
            truth["true_per_attr_delta"] = {k: float(v) for k, v in bs.per_attr_delta.items()}
            truth["true_waterfall_delta"] = {k: float(v) for k, v in wf.items()}

    return SyntheticBenchmarkData(
        dataset=ds_spec.name,
        b4_spec=spec,
        spec=ds_spec,
        domain=dom,
        train=Dataset(train_df, dom),
        test=Dataset(test_df, dom) if test_df is not None else None,
        true_model=true_model,
        true_opt_repair=true_opt_repair,
        truth=truth,
    )


def default_b4_scenarios(preset: Literal["fast", "base"] = "fast") -> list[B4Spec]:
    """Return canonical Week 5 B4 scenario suites."""
    if preset == "fast":
        strengths = (0.0, 0.4, 0.8)
    elif preset == "base":
        strengths = (0.0, 0.2, 0.4, 0.6, 0.8)
    else:
        raise ValueError(f"Unknown B4 preset {preset!r}; expected 'fast' or 'base'.")
    return [B4Spec(a=s, b=s, c=0.0, m=1, k=2, d=6) for s in strengths]


def parse_b4_spec(raw: Mapping[str, Any]) -> B4Spec:
    """Parse a YAML/JSON mapping into a validated B4Spec."""
    allowed = {
        "a",
        "b",
        "c",
        "m",
        "k",
        "d",
        "k_z",
        "s_z",
        "one_sided_strength",
        "n_x_only",
        "n_y_only",
        "n_noise",
    }
    kwargs = {k: raw[k] for k in raw if k in allowed}
    return B4Spec(**kwargs)
