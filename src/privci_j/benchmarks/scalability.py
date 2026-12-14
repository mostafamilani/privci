"""B5 Scalability benchmark: high-dimensional synthetic generator and admission micro-benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import time
from typing import Any, Literal, Mapping, Sequence

from mbi import Dataset, Domain
import networkx as nx
import numpy as np

from privci_j.admission import DSepIndex, MultiSepIndex
from privci_j.benchmarks.synthetic import (
    B4Spec,
    SyntheticBNModel,
    SyntheticBenchmarkData,
)
from privci_j.constraints import CISpec, DatasetSpec, validate_constraints
from privci_j.seeding import set_global_seed


def _validate_prob(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}.")
    return fval


@dataclass(frozen=True)
class B5Spec:
    """Configuration for one B5 scalability cell over (d, k, n, n_constraints)."""

    d: int = 20
    k: int = 2
    n: int = 10_000
    n_constraints: int = 1
    m: int = 2
    a: float = 0.5
    b: float = 0.5
    c: float = 0.0
    sweep: str = "anchor"

    def __post_init__(self) -> None:
        for field_name in ("d", "k", "n", "n_constraints", "m"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"{field_name} must be an integer, got {val!r}.")
        d_int = int(self.d)
        k_int = int(self.k)
        n_int = int(self.n)
        nc_int = int(self.n_constraints)
        m_int = int(self.m)

        if m_int < 0:
            raise ValueError(f"m must be >= 0, got {m_int}.")
        if d_int < 3 + m_int:
            raise ValueError(f"d ({d_int}) must be >= 3 + m ({3 + m_int}).")
        if k_int < 2:
            raise ValueError(f"k must be >= 2, got {k_int}.")
        if n_int < 1:
            raise ValueError(f"n must be >= 1, got {n_int}.")
        if nc_int < 1 or nc_int > (d_int - 2):
            raise ValueError(
                f"n_constraints must be in [1, d - 2 = {d_int - 2}], got {nc_int}."
            )

        object.__setattr__(self, "d", d_int)
        object.__setattr__(self, "k", k_int)
        object.__setattr__(self, "n", n_int)
        object.__setattr__(self, "n_constraints", nc_int)
        object.__setattr__(self, "m", m_int)
        object.__setattr__(self, "a", _validate_prob(self.a, "a"))
        object.__setattr__(self, "b", _validate_prob(self.b, "b"))
        object.__setattr__(self, "c", _validate_prob(self.c, "c"))
        object.__setattr__(self, "sweep", str(self.sweep))

    def to_dict(self) -> dict[str, Any]:
        return {
            "d": int(self.d),
            "k": int(self.k),
            "n": int(self.n),
            "n_constraints": int(self.n_constraints),
            "m": int(self.m),
            "a": float(self.a),
            "b": float(self.b),
            "c": float(self.c),
            "sweep": str(self.sweep),
        }


def b5_scenario_name(spec: B5Spec) -> str:
    """Return canonical filesystem-safe identifier for a B5Spec."""
    base = f"b5_d{spec.d}_k{spec.k}_n{spec.n}_c{spec.n_constraints}"
    if spec.m != 2:
        base += f"_m{spec.m}"
    return base


def parse_b5_spec(raw: Mapping[str, Any]) -> B5Spec:
    """Parse a YAML/JSON mapping into a validated B5Spec."""
    allowed = {"d", "k", "n", "n_constraints", "m", "a", "b", "c", "sweep"}
    kwargs = {key: raw[key] for key in raw if key in allowed}
    return B5Spec(**kwargs)


def build_b5_constraints(attrs: Sequence[str], n_constraints: int) -> tuple[CISpec, ...]:
    """Build `n_constraints` valid CI constraints over B4/B5 attributes (Z, X, Y, W..., UX..., UY..., N...)."""
    if isinstance(n_constraints, bool) or not isinstance(n_constraints, (int, np.integer)):
        raise ValueError(f"n_constraints must be an integer, got {n_constraints!r}.")
    nc = int(n_constraints)
    attr_list = tuple(str(a) for a in attrs)
    free_attrs = [a for a in attr_list if a not in {"X", "Y", "Z"}]
    max_c = 1 + len(free_attrs)
    if nc < 1 or nc > max_c:
        raise ValueError(
            f"n_constraints must be in [1, {max_c}] for attrs of size {len(attr_list)}, got {nc}."
        )

    constraints: list[CISpec] = [CISpec(name="main", X=("X",), Y=("Y",), Z=("Z",))]
    for idx in range(nc - 1):
        w = free_attrs[idx]
        constraints.append(CISpec(name=f"c{idx + 2}_{w}", X=(w,), Y=("Y",), Z=("Z", "X")))

    validate_constraints(constraints, attr_list)
    return tuple(constraints)


def generate_b5_dataset(spec: B5Spec, seed: int) -> SyntheticBenchmarkData:
    """Generate a B5 scalability dataset in O(n * d) time without k^d materialization."""
    b4_spec = B4Spec(a=spec.a, b=spec.b, c=spec.c, m=spec.m, k=spec.k, d=spec.d)
    attrs = b4_spec.attr_names()
    dom = Domain(attrs, [spec.k] * len(attrs))
    constraints = build_b5_constraints(attrs, spec.n_constraints)

    ds_name = b5_scenario_name(spec)
    ds_spec = DatasetSpec(
        name=ds_name,
        roles={"protected": ("X",), "outcome": ("Y",), "admissible": ("Z",)},
        constraints=constraints,
        ml={
            "inputs": [a for a in attrs if a != "Y"],
            "label": "Y",
            "protected": "X",
        },
        data_dir=None,
    )
    ds_spec.validate(dom.attrs)

    seed_state = set_global_seed(seed)
    model = SyntheticBNModel(b4_spec, dom)
    train_df = model.sample(spec.n, rng=seed_state.np_rng)

    return SyntheticBenchmarkData(
        dataset=ds_name,
        b4_spec=b4_spec,
        spec=ds_spec,
        domain=dom,
        train=Dataset(train_df, dom),
        test=None,
        true_model=model,
        true_opt_repair=None,
        truth={
            "d": int(spec.d),
            "k": int(spec.k),
            "n": int(spec.n),
            "n_constraints": int(spec.n_constraints),
            "sweep": str(spec.sweep),
        },
    )


def default_b5_scenarios(preset: Literal["fast", "base"] = "fast") -> list[B5Spec]:
    """Return deduplicated 1D scalability sweeps over d, |C|, k, and N."""
    if preset == "fast":
        specs = [
            B5Spec(d=10, k=2, n=5_000, n_constraints=1, sweep="dim"),
            B5Spec(d=20, k=2, n=5_000, n_constraints=1, sweep="anchor"),
            B5Spec(d=50, k=2, n=5_000, n_constraints=1, sweep="dim"),
            B5Spec(d=20, k=2, n=5_000, n_constraints=3, sweep="constraints"),
            B5Spec(d=20, k=2, n=5_000, n_constraints=5, sweep="constraints"),
            B5Spec(d=10, k=4, n=5_000, n_constraints=1, sweep="card"),
            B5Spec(d=20, k=2, n=1_000, n_constraints=1, sweep="n"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=1, sweep="n"),
        ]
    elif preset == "base":
        specs = [
            B5Spec(d=6, k=2, n=10_000, n_constraints=1, sweep="dim"),
            B5Spec(d=10, k=2, n=10_000, n_constraints=1, sweep="dim"),
            B5Spec(d=15, k=2, n=10_000, n_constraints=1, sweep="dim"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=1, sweep="anchor"),
            B5Spec(d=30, k=2, n=10_000, n_constraints=1, sweep="dim"),
            B5Spec(d=50, k=2, n=10_000, n_constraints=1, sweep="dim"),
            B5Spec(d=75, k=2, n=10_000, n_constraints=1, sweep="dim"),
            B5Spec(d=100, k=2, n=10_000, n_constraints=1, sweep="dim"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=2, sweep="constraints"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=3, sweep="constraints"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=4, sweep="constraints"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=5, sweep="constraints"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=8, sweep="constraints"),
            B5Spec(d=20, k=2, n=10_000, n_constraints=10, sweep="constraints"),
            B5Spec(d=10, k=3, n=10_000, n_constraints=1, sweep="card"),
            B5Spec(d=10, k=4, n=10_000, n_constraints=1, sweep="card"),
            B5Spec(d=10, k=6, n=10_000, n_constraints=1, sweep="card"),
            B5Spec(d=10, k=8, n=10_000, n_constraints=1, sweep="card"),
            B5Spec(d=10, k=12, n=10_000, n_constraints=1, sweep="card"),
            B5Spec(d=10, k=16, n=10_000, n_constraints=1, sweep="card"),
            B5Spec(d=20, k=2, n=1_000, n_constraints=1, sweep="n"),
            B5Spec(d=20, k=2, n=3_000, n_constraints=1, sweep="n"),
            B5Spec(d=20, k=2, n=30_000, n_constraints=1, sweep="n"),
            B5Spec(d=20, k=2, n=100_000, n_constraints=1, sweep="n"),
        ]
    else:
        raise ValueError(f"Unknown B5 preset {preset!r}; expected 'fast' or 'base'.")

    seen: set[str] = set()
    out: list[B5Spec] = []
    for sp in specs:
        key = b5_scenario_name(sp)
        if key not in seen:
            seen.add(key)
            out.append(sp)
    return out


def _legacy_path_admits(
    graph: nx.Graph,
    scope: Sequence[str],
    constraints: Sequence[CISpec],
) -> bool:
    """Reproduce legacy path-enumeration `violates_fairness` check (for d <= 20 microbench)."""
    added: list[tuple[str, str]] = []
    for u, v in itertools.combinations(scope, 2):
        if u != v and not graph.has_edge(u, v):
            graph.add_edge(u, v)
            added.append((u, v))
    try:
        for c in constraints:
            z_set = set(c.Z)
            for x in c.X:
                if x not in graph:
                    continue
                for y in c.Y:
                    if y not in graph or not nx.has_path(graph, x, y):
                        continue
                    for path in nx.all_simple_paths(graph, source=x, target=y):
                        if not any(node in z_set for node in path[1:-1]):
                            return False
        return True
    finally:
        if added:
            graph.remove_edges_from(added)


def benchmark_admission_overhead(
    d_list: Sequence[int] = (10, 20, 50, 100),
    n_constraints_list: Sequence[int] = (1, 2, 3, 5),
    *,
    n_queries: int = 200,
    seed: int = 0,
    repeats: int = 5,
    warmup: int = 20,
    legacy_max_d: int = 20,
    legacy_max_queries: int = 40,
) -> list[dict[str, Any]]:
    """Micro-benchmark MultiSepIndex.admits, DSepIndex.admits, and legacy path enumeration."""
    if n_queries < 1:
        raise ValueError(f"n_queries must be >= 1, got {n_queries!r}.")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats!r}.")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}.")

    rng = np.random.default_rng(int(seed))
    results: list[dict[str, Any]] = []

    for d_raw in d_list:
        d_int = int(d_raw)
        attrs = B4Spec(d=d_int, m=2, k=2).attr_names()
        n_skeleton = min(d_int // 2, 15)

        # Pre-generate deterministic candidate scopes and DAG parent pairs outside timed loops.
        scope_queries: list[tuple[str, ...]] = []
        dag_queries: list[tuple[str, tuple[str, ...]]] = []
        for q_idx in range(int(n_queries)):
            sz = 2 if (q_idx % 2 == 0) else min(3, d_int)
            picked = tuple(attrs[i] for i in rng.choice(d_int, size=sz, replace=False))
            scope_queries.append(picked)

            child_pos = int(rng.integers(2, d_int))
            pa_cnt = min(2, child_pos)
            pa_idx = sorted(int(i) for i in rng.choice(child_pos, size=pa_cnt, replace=False))
            dag_queries.append((attrs[child_pos], tuple(attrs[i] for i in pa_idx)))

        for nc_raw in n_constraints_list:
            nc_int = int(nc_raw)
            constraints = build_b5_constraints(attrs, nc_int)

            multi_sep = MultiSepIndex(attrs, constraints)
            legacy_graph = nx.Graph()
            legacy_graph.add_nodes_from(attrs)
            committed_sep = 0
            for i in range(len(attrs)):
                for j in range(i + 1, len(attrs)):
                    edge = (attrs[i], attrs[j])
                    if multi_sep.admits(edge):
                        multi_sep.commit(edge)
                        legacy_graph.add_edge(*edge)
                        committed_sep += 1
                        if committed_sep >= n_skeleton:
                            break
                if committed_sep >= n_skeleton:
                    break

            dsep = DSepIndex(attrs, constraints)
            dsep.commit((attrs[0], ()))
            committed_dag = 0
            for pos in range(1, len(attrs)):
                pa = (attrs[pos - 1],)
                if dsep.admits((attrs[pos], pa)):
                    dsep.commit((attrs[pos], pa))
                    committed_dag += 1
                    if committed_dag >= n_skeleton:
                        break

            for w_idx in range(int(warmup)):
                multi_sep.admits(scope_queries[w_idx % len(scope_queries)])
                dsep.admits(dag_queries[w_idx % len(dag_queries)])

            sep_runs: list[float] = []
            dsep_runs: list[float] = []
            for _ in range(int(repeats)):
                t0 = time.perf_counter()
                for sc in scope_queries:
                    multi_sep.admits(sc)
                sep_runs.append(time.perf_counter() - t0)

                t1 = time.perf_counter()
                for cand in dag_queries:
                    dsep.admits(cand)
                dsep_runs.append(time.perf_counter() - t1)

            sep_total_s = float(np.median(sep_runs))
            dsep_total_s = float(np.median(dsep_runs))

            sep_us = (sep_total_s / float(n_queries)) * 1e6
            dsep_us = (dsep_total_s / float(n_queries)) * 1e6

            legacy_total_s = math.nan
            legacy_us = math.nan
            legacy_ratio = math.nan
            if d_int <= int(legacy_max_d):
                leg_queries = scope_queries[: min(len(scope_queries), int(legacy_max_queries))]
                if leg_queries:
                    for w_idx in range(min(5, len(leg_queries))):
                        _legacy_path_admits(legacy_graph, leg_queries[w_idx], constraints)
                    leg_runs: list[float] = []
                    for _ in range(min(int(repeats), 3)):
                        t_l0 = time.perf_counter()
                        for sc in leg_queries:
                            _legacy_path_admits(legacy_graph, sc, constraints)
                        leg_runs.append(time.perf_counter() - t_l0)
                    legacy_total_s = float(np.median(leg_runs))
                    legacy_us = (legacy_total_s / float(len(leg_queries))) * 1e6
                    legacy_ratio = float(legacy_us / max(sep_us, 1e-12))

            results.append(
                {
                    "d": d_int,
                    "n_constraints": nc_int,
                    "n_queries": int(n_queries),
                    "multi_sep_total_s": float(sep_total_s),
                    "multi_sep_us_per_call": float(sep_us),
                    "dsep_total_s": float(dsep_total_s),
                    "dsep_us_per_call": float(dsep_us),
                    "dsep_over_sep_ratio": float(dsep_us / max(sep_us, 1e-12)),
                    "legacy_path_total_s": float(legacy_total_s),
                    "legacy_path_us_per_call": float(legacy_us),
                    "legacy_over_sep_ratio": float(legacy_ratio),
                }
            )

    return results
