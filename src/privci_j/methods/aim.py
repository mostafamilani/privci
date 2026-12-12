"""AIM and PrivCI-AIM synthesizers built on mbi 1.0.0 with zCDP ledger accounting."""

from __future__ import annotations

import itertools
import math
import time
from typing import Any, Iterable, Literal, Mapping, Sequence

from mbi import (
    Dataset,
    Domain,
    Factor,
    LinearMeasurement,
    MarkovRandomField,
    estimation,
    junction_tree,
    marginal_loss,
    marginal_oracles,
)
import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import softmax

from privci_j.admission import MultiSepIndex
from privci_j.constraints import CISpec, validate_constraints
from privci_j.ledger import PrivacyLedger
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.models import PGMModel, _normalize_domain
from privci_j.seeding import set_global_seed

AdmissionMode = Literal["sep", "direct_only", "triangulated", "planned"]


def _canonical_clique(
    clique: Iterable[str],
    attr_index: Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    """Normalize a clique into a deduplicated tuple in canonical domain/lex order."""
    if isinstance(clique, (str, bytes)):
        raise TypeError(f"Clique must be a sequence of attribute names, not {clique!r}.")
    items = [str(a) for a in clique]
    if not items:
        raise ValueError("Clique must be non-empty.")
    if attr_index is not None:
        unknown = [a for a in items if a not in attr_index]
        if unknown:
            raise ValueError(f"Unknown attribute(s) {unknown} in clique {items}.")
        return tuple(sorted(set(items), key=attr_index.__getitem__))
    return tuple(sorted(set(items)))


def default_workload(
    domain: Domain,
    degree: int = 3,
    max_cells: int = 10_000,
) -> list[tuple[tuple[str, ...], float]]:
    """Build AIM's equal-weight k-way workload bounded by max_cells per marginal."""
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree!r}.")
    if max_cells < 1:
        raise ValueError(f"max_cells must be >= 1, got {max_cells!r}.")

    dom = _normalize_domain(domain)
    deg = min(int(degree), len(dom.attrs))
    while deg >= 1:
        cliques = [
            tuple(cl)
            for cl in itertools.combinations(dom.attrs, deg)
            if dom.size(cl) <= max_cells
        ]
        if cliques:
            return [(cl, 1.0) for cl in cliques]
        deg -= 1
    return [((a,), 1.0) for a in dom.attrs]


def downward_closure(cliques: Iterable[Sequence[str]]) -> list[tuple[str, ...]]:
    """Return all non-empty sub-cliques sorted deterministically by (len, tuple)."""
    ans: set[tuple[str, ...]] = set()
    for proj in cliques:
        if isinstance(proj, (str, bytes)):
            raise TypeError(f"Expected sequence of attribute names, got {proj!r}.")
        proj_t = tuple(str(a) for a in proj)
        for r in range(1, len(proj_t) + 1):
            for sub in itertools.combinations(proj_t, r):
                ans.add(sub)
    return sorted(ans, key=lambda cl: (len(cl), cl))


def compile_workload(
    workload: Sequence[Any],
    domain: Domain | None = None,
) -> dict[tuple[str, ...], float]:
    """Compute downward-closed AIM candidate weights from a marginal workload."""
    if not workload:
        raise ValueError("workload must be non-empty.")

    attr_index: dict[str, int] | None = None
    if domain is not None:
        dom = _normalize_domain(domain)
        attr_index = {a: i for i, a in enumerate(dom.attrs)}

    weights: dict[tuple[str, ...], float] = {}
    for item in workload:
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and not isinstance(item[0], (str, bytes))
            and isinstance(item[1], (int, float, np.number))
            and not isinstance(item[1], bool)
        ):
            raw_cl, raw_wt = item
            wt = float(raw_wt)
        else:
            raw_cl = item
            wt = 1.0

        if not math.isfinite(wt) or wt < 0.0:
            raise ValueError(f"Workload weight must be finite and >= 0, got {wt!r}.")
        cl = _canonical_clique(raw_cl, attr_index)
        weights[cl] = weights.get(cl, 0.0) + wt

    if sum(weights.values()) <= 0.0:
        raise ValueError("Workload must have positive total weight.")

    workload_items = list(weights.items())
    closure = downward_closure(weights.keys())
    return {
        cl: float(
            sum(
                wt * len(set(cl) & set(w_cl))
                for w_cl, wt in workload_items
            )
        )
        for cl in closure
    }


def exponential_mechanism(
    qualities: Mapping[tuple[str, ...], float],
    eps: float,
    sensitivity: float,
    rng: np.random.Generator,
) -> tuple[str, ...]:
    """Sample a candidate clique via the Exponential Mechanism (zCDP cost eps^2 / 8)."""
    if not qualities:
        raise ValueError("exponential_mechanism received an empty candidate mapping.")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}.")
    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
        raise ValueError(f"sensitivity must be finite and > 0, got {sensitivity!r}.")

    keys = sorted(qualities.keys(), key=lambda cl: (len(cl), cl))
    scores = np.array([float(qualities[k]) for k in keys], dtype=np.float64)
    shifted = scores - np.max(scores)
    probs = softmax(0.5 * float(eps) / float(sensitivity) * shifted)
    probs = probs / float(np.sum(probs))
    idx = int(rng.choice(len(keys), p=probs))
    return keys[idx]


def compute_public_planned_sides(
    domain: Domain,
    constraints: Sequence[CISpec],
    workload: Sequence[Any] | None = None,
    *,
    max_exact_free: int = 16,
) -> dict[str, dict[str, str]]:
    """Choose deterministic L/R sides for free attributes using only public domain & workload.

    Uses zero private data (0 DP cost). On min-cut ties (including symmetric graphs),
    never trivially isolates Y when free attributes exist, preferring balanced (L, R)
    splits and keeping Y's highest-capacity non-X neighbors on R.
    """
    dom = _normalize_domain(domain)
    validate_constraints(constraints, dom.attrs)
    if not constraints:
        return {}

    raw_wl = (
        list(workload)
        if workload is not None and len(workload) > 0
        else default_workload(dom, degree=2)
    )
    attr_index = {a: i for i, a in enumerate(dom.attrs)}
    pair_caps: dict[tuple[str, str], float] = {}
    for item in raw_wl:
        if (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and not isinstance(item[0], (str, bytes))
            and isinstance(item[1], (int, float, np.number))
            and not isinstance(item[1], bool)
        ):
            cl = _canonical_clique(item[0], attr_index)
            wt = float(item[1])
        else:
            cl = _canonical_clique(item, attr_index)
            wt = 1.0
        if wt <= 0.0 or len(cl) < 2:
            continue
        for u, v in itertools.combinations(cl, 2):
            key = (u, v) if u < v else (v, u)
            pair_caps[key] = pair_caps.get(key, 0.0) + wt / float(max(1, dom.size((u, v))))

    def _cap(u: str, v: str) -> float:
        key = (u, v) if u < v else (v, u)
        return float(pair_caps.get(key, 0.0))

    planned: dict[str, dict[str, str]] = {}
    for c in constraints:
        free = sorted(c.free_attrs(dom.attrs))
        if not free:
            planned[c.name] = {}
            continue

        x_set = set(c.X)
        y_set = set(c.Y)
        z_set = set(c.Z)
        non_z = [a for a in dom.attrs if a not in z_set]

        # If workload has no multi-way weights on V \ Z, fall back to public 1/|dom(u,v)|.
        has_pos_cap = any(
            _cap(u, v) > 0.0 for u, v in itertools.combinations(non_z, 2)
        )
        eff_cap = (
            _cap
            if has_pos_cap
            else (lambda u, v: 1.0 / float(max(1, dom.size((u, v)))))
        )

        m = len(free)
        if m <= int(max_exact_free):
            # Precompute pairwise weights between free nodes and X, Y, and other free nodes
            free_x = [sum(eff_cap(w, x) for x in c.X) for w in free]
            free_y = [sum(eff_cap(w, y) for y in c.Y) for w in free]
            free_mat = [
                [eff_cap(free[i], free[j]) if i != j else 0.0 for j in range(m)]
                for i in range(m)
            ]
            xy_base = sum(eff_cap(x, y) for x in c.X for y in c.Y)

            best_score: tuple[float, int, int, float, tuple[str, ...]] | None = None
            best_sides: tuple[str, ...] = ()
            for mask in range(1 << m):
                in_r = [bool((mask >> i) & 1) for i in range(m)]
                cut_val = xy_base
                n_r = 0
                cap_r_y = 0.0
                sides_t: list[str] = []
                for i in range(m):
                    if in_r[i]:
                        n_r += 1
                        sides_t.append("R")
                        cut_val += free_x[i]
                        cap_r_y += free_y[i]
                    else:
                        sides_t.append("L")
                        cut_val += free_y[i]
                for i in range(m):
                    if in_r[i]:
                        continue
                    for j in range(m):
                        if in_r[j]:
                            cut_val += free_mat[i][j]
                n_l = m - n_r
                # Rank: (min_cut, avoid isolating Y, balanced split, higher R-Y affinity, lex)
                y_isolated = 1 if n_r == 0 else 0
                imbalance = abs(n_l - n_r)
                # Quantize cut_val at 1e-12 to apply tie-breakers cleanly across FP jitter
                cut_q = round(cut_val * 1e12) / 1e12
                score = (cut_q, y_isolated, imbalance, -cap_r_y, tuple(sides_t))
                if best_score is None or score < best_score:
                    best_score = score
                    best_sides = tuple(sides_t)

            planned[c.name] = {w: s for w, s in zip(free, best_sides)}
        else:
            g = nx.Graph()
            g.add_nodes_from(non_z)
            src = "__SRC_X__"
            snk = "__SNK_Y__"
            g.add_nodes_from([src, snk])
            total_w = sum(
                eff_cap(u, v) for u, v in itertools.combinations(non_z, 2)
            )
            inf_cap = max(1.0, total_w * 10.0 + 1.0)
            for x in c.X:
                g.add_edge(src, x, capacity=inf_cap)
            for y in c.Y:
                g.add_edge(y, snk, capacity=inf_cap)
            for u, v in itertools.combinations(non_z, 2):
                w_uv = eff_cap(u, v)
                if w_uv > 0.0:
                    g.add_edge(u, v, capacity=w_uv)

            cut1, (s1, t1) = nx.minimum_cut(g, src, snk)
            cut2, (t2, s2) = nx.minimum_cut(g, snk, src)

            cand1 = {w: ("R" if w in t1 else "L") for w in free}
            cand2 = {w: ("R" if w in t2 else "L") for w in free}
            candidates = [cand1]
            if abs(cut2 - cut1) <= 1e-12:
                candidates.append(cand2)

            def _cand_key(cmap: Mapping[str, str]) -> tuple[int, int, float, tuple[str, ...]]:
                r_nodes = [w for w, s in cmap.items() if s == "R"]
                l_nodes = [w for w, s in cmap.items() if s == "L"]
                cap_r_y = sum(eff_cap(w, y) for w in r_nodes for y in c.Y)
                return (
                    1 if len(r_nodes) == 0 else 0,
                    abs(len(l_nodes) - len(r_nodes)),
                    -cap_r_y,
                    tuple(cmap[w] for w in free),
                )

            chosen = min(candidates, key=_cand_key)
            if all(s == "L" for s in chosen.values()):
                # Guarantee Y is never trivially isolated on symmetric large-d complete graphs
                best_w = max(
                    free,
                    key=lambda w: (sum(eff_cap(w, y) for y in c.Y), w),
                )
                chosen = dict(chosen)
                chosen[best_w] = "R"
            planned[c.name] = chosen

    return planned


class _CIAdmission:
    """Internal CI admission gate supporting SepIndex, planned sides, and wrong-graph ablations."""

    def __init__(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
        *,
        mode: AdmissionMode = "sep",
        planned_sides: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        if mode not in ("sep", "direct_only", "triangulated", "planned"):
            raise ValueError(
                "admission_mode must be 'sep', 'direct_only', 'triangulated', or 'planned', "
                f"got {mode!r}."
            )
        self.domain = domain
        self.constraints = tuple(constraints)
        self.mode: AdmissionMode = mode
        validate_constraints(self.constraints, domain.attrs)

        self._sep_index = MultiSepIndex(domain.attrs, self.constraints)
        self._tri_base_index = (
            MultiSepIndex(domain.attrs, self.constraints)
            if mode == "triangulated"
            else None
        )
        self._planned_sides: dict[str, dict[str, str]] = {}
        if mode == "planned":
            if planned_sides is None:
                raise ValueError("planned_sides must be provided when mode='planned'.")
            for c in self.constraints:
                if c.name not in planned_sides:
                    raise ValueError(
                        f"planned_sides missing constraint '{c.name}'."
                    )
                free = c.free_attrs(domain.attrs)
                c_map = planned_sides[c.name]
                norm_map: dict[str, str] = {}
                for w in free:
                    if w not in c_map:
                        raise ValueError(
                            f"planned_sides['{c.name}'] missing free attribute '{w}'."
                        )
                    side = str(c_map[w]).strip().upper()
                    if side not in ("L", "R"):
                        raise ValueError(
                            f"planned_sides['{c.name}']['{w}'] must be 'L' or 'R', got {c_map[w]!r}."
                        )
                    norm_map[w] = side
                self._planned_sides[c.name] = norm_map

    def admits(
        self,
        clique: Sequence[str],
        current_cliques: Sequence[Sequence[str]] = (),
    ) -> bool:
        cl = tuple(str(a) for a in clique)
        if self.mode == "sep":
            return self._sep_index.admits(cl)

        if self.mode == "planned":
            for c in self.constraints:
                z_set = set(c.Z)
                x_set = set(c.X)
                y_set = set(c.Y)
                sides = self._planned_sides[c.name]
                has_l = False
                has_r = False
                for a in cl:
                    if a in z_set:
                        continue
                    if a in x_set or sides.get(a) == "L":
                        has_l = True
                    elif a in y_set or sides.get(a) == "R":
                        has_r = True
                    if has_l and has_r:
                        return False
            return True

        if self.mode == "direct_only":
            cl_set = set(cl)
            for c in self.constraints:
                if (cl_set & set(c.X)) and (cl_set & set(c.Y)):
                    return False
            return True

        # mode == "triangulated": check separation in the triangulated junction tree
        assert self._tri_base_index is not None
        cand_cliques = [tuple(str(a) for a in c) for c in current_cliques] + [cl]
        jtree, _ = junction_tree.make_junction_tree(self.domain, cand_cliques)
        jt_cliques = [tuple(c) for c in junction_tree.maximal_cliques(jtree)]
        return self._tri_base_index.admits_batch(jt_cliques)

    def commit(
        self,
        clique: Sequence[str],
        current_cliques: Sequence[Sequence[str]] = (),
    ) -> None:
        cl = tuple(str(a) for a in clique)
        if self.mode == "sep":
            self._sep_index.commit(cl)
            return

        if not self.admits(cl, current_cliques):
            raise ValueError(
                f"Clique {cl} violates '{self.mode}' CI admission and cannot be committed."
            )
        if self.mode in ("triangulated", "planned"):
            # Every triangulated- or planned-admissible clique is also scope-graph admissible.
            self._sep_index.commit(cl)

    def side_assignments(self) -> dict[str, dict[str, str]]:
        if self.mode == "direct_only":
            return {}
        if self.mode == "planned":
            return {k: dict(v) for k, v in self._planned_sides.items()}
        return self._sep_index.side_assignments()


def filter_candidates(
    candidates: Mapping[tuple[str, ...], float],
    model: MarkovRandomField,
    size_limit: float,
    admission: MultiSepIndex | _CIAdmission | None = None,
    timings_out: dict[str, float] | None = None,
) -> tuple[dict[tuple[str, ...], float], int]:
    """Filter candidates by CI admission (first, at zero privacy cost) then model size."""
    n_rejected_ci = 0
    ci_time = 0.0
    if admission is not None:
        t_ci = time.perf_counter()
        admissible: list[tuple[str, ...]] = []
        for cl in candidates:
            ok = (
                admission.admits(cl)
                if isinstance(admission, MultiSepIndex)
                else admission.admits(cl, model.cliques)
            )
            if not ok:
                n_rejected_ci += 1
                continue
            admissible.append(cl)
        ci_time = time.perf_counter() - t_ci
    else:
        admissible = list(candidates)

    t_size = time.perf_counter()
    free_cliques = set(downward_closure(model.cliques))
    existing_cliques = list(model.cliques)
    filtered: dict[tuple[str, ...], float] = {}
    for cl in admissible:
        if cl in free_cliques:
            filtered[cl] = candidates[cl]
            continue
        if (
            junction_tree.hypothetical_model_size(model.domain, existing_cliques + [cl])
            <= size_limit
        ):
            filtered[cl] = candidates[cl]
    size_time = time.perf_counter() - t_size

    if timings_out is not None:
        timings_out["admission"] = ci_time
        timings_out["size_filter"] = size_time

    return filtered, n_rejected_ci


def _merge_duplicate_measurements(
    measurements: Sequence[LinearMeasurement],
) -> list[LinearMeasurement]:
    """Losslessly merge repeated identity-query L2 measurements on identical cliques.

    Pure DP post-processing (0 privacy cost). Preserves deterministic first-seen
    order and passes custom-query measurements through untouched. Uses 1/stddev
    weighting so the resulting ``mbi`` L2 objective ``||mu - y||^2 / (2 * stddev)``
    and its gradient are algebraically identical to summing the unmerged terms.
    """
    ordered_entries: list[tuple[str, Any]] = []
    id_groups: dict[tuple[str, ...], list[LinearMeasurement]] = {}

    for m in measurements:
        if m.query == Factor.datavector:
            cl = tuple(m.clique)
            if cl not in id_groups:
                id_groups[cl] = []
                ordered_entries.append(("id", cl))
            id_groups[cl].append(m)
        else:
            ordered_entries.append(("custom", m))

    merged: list[LinearMeasurement] = []
    for kind, payload in ordered_entries:
        if kind == "custom":
            merged.append(payload)
            continue
        group = id_groups[payload]
        if len(group) == 1:
            merged.append(group[0])
            continue
        sigmas = [float(m.stddev) for m in group]
        if any(not math.isfinite(s) or s <= 0.0 for s in sigmas):
            raise ValueError(f"Measurement stddev must be finite and > 0, got {sigmas!r}.")
        weights = np.array([1.0 / s for s in sigmas], dtype=np.float64)
        total_weight = float(np.sum(weights))
        eff_std = 1.0 / total_weight
        ys = np.stack([np.asarray(m.noisy_measurement, dtype=np.float64) for m in group], axis=0)
        y_bar = np.tensordot(weights / total_weight, ys, axes=(0, 0))
        merged.append(LinearMeasurement(y_bar, payload, stddev=eff_std))
    return merged


def _fit_mrf(
    domain: Domain,
    measurements: Sequence[LinearMeasurement],
    *,
    iters: int,
    potentials: Any = None,
) -> MarkovRandomField:
    """Fit an MRF via mirror_descent while preserving clique pruning and skipping unused Lipschitz work."""
    raw_list = list(measurements)
    known_total = max(1.0, float(estimation.minimum_variance_unbiased_total(raw_list)))
    merged = _merge_duplicate_measurements(raw_list)
    loss_fn = marginal_loss.from_linear_measurements(merged, domain=None)
    if potentials is not None and tuple(potentials.cliques) != tuple(loss_fn.cliques):
        potentials = potentials.expand(loss_fn.cliques)
    return estimation.mirror_descent(
        domain,
        loss_fn,
        known_total=known_total,
        potentials=potentials,
        marginal_oracle=marginal_oracles.message_passing_stable,
        iters=iters,
        callback_fn=lambda *_: None,
    )


class AIM(Synthesizer):
    """Unconstrained AIM synthesizer (McKenna et al., PVLDB 2022) on mbi 1.0.0.

    Note on annealing: ``anneal_rho_factor`` defaults to ``4.0`` (``sigma /= 2``,
    ``eps *= 2``), matching the vendored/official ``aim.py`` implementation. Set
    ``anneal_rho_factor=2.0`` (``sigma /= sqrt(2)``, ``eps *= sqrt(2)``) for the
    exact per-round budget doubling written in Algorithm 1 of the AIM paper.
    """

    name: str = "aim"

    def __init__(
        self,
        *,
        workload: Sequence[Any] | None = None,
        degree: int = 3,
        max_cells: int = 10_000,
        rounds: int | None = None,
        max_model_size: float = 80.0,
        max_iters: int = 1000,
        final_iters: int | None = None,
        initial_cliques: Sequence[Sequence[str]] | None = None,
        anneal_rho_factor: float = 4.0,
    ) -> None:
        if degree < 1:
            raise ValueError(f"degree must be >= 1, got {degree!r}.")
        if max_cells < 1:
            raise ValueError(f"max_cells must be >= 1, got {max_cells!r}.")
        if rounds is not None and rounds < 1:
            raise ValueError(f"rounds must be >= 1 when specified, got {rounds!r}.")
        if not math.isfinite(max_model_size) or max_model_size <= 0.0:
            raise ValueError(f"max_model_size must be > 0, got {max_model_size!r}.")
        if max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {max_iters!r}.")
        if final_iters is not None and final_iters < 0:
            raise ValueError(f"final_iters must be >= 0, got {final_iters!r}.")
        if not math.isfinite(anneal_rho_factor) or anneal_rho_factor <= 1.0:
            raise ValueError(
                f"anneal_rho_factor must be finite and > 1.0, got {anneal_rho_factor!r}."
            )

        self.workload = list(workload) if workload is not None else None
        self.degree = int(degree)
        self.max_cells = int(max_cells)
        self.rounds = int(rounds) if rounds is not None else None
        self.max_model_size = float(max_model_size)
        self.max_iters = int(max_iters)
        self.final_iters = int(final_iters) if final_iters is not None else None
        self.initial_cliques = (
            [tuple(str(a) for a in cl) for cl in initial_cliques]
            if initial_cliques is not None
            else None
        )
        self.anneal_rho_factor = float(anneal_rho_factor)

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
        *,
        workload: Sequence[Any] | None = None,
    ) -> _CIAdmission | None:
        return None

    def fit(
        self,
        data: Dataset,
        domain: Domain,
        constraints: Sequence[CISpec],
        rho: float,
        seed: int,
    ) -> FitResult:
        t_start = time.perf_counter()
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"rho must be finite and > 0, got {rho!r}.")

        rho_budget = float(rho)
        dom = _normalize_domain(domain)
        if isinstance(data, Dataset):
            ds = data if data.domain == dom else Dataset(data.df, dom)
        elif isinstance(data, pd.DataFrame):
            ds = Dataset(data, dom)
        else:
            raise TypeError(f"data must be mbi.Dataset or pd.DataFrame, got {type(data)!r}.")

        missing_cols = [c for c in dom.attrs if c not in ds.df.columns]
        if missing_cols:
            raise ValueError(f"Dataset is missing domain columns {missing_cols}.")

        seed_state = set_global_seed(seed)
        ledger = PrivacyLedger(rho_budget)

        t_init_start = time.perf_counter()
        raw_workload = (
            self.workload
            if self.workload is not None
            else default_workload(dom, degree=self.degree, max_cells=self.max_cells)
        )
        admission = self._build_admission(dom, constraints, workload=raw_workload)
        if admission is not None and admission.mode == "planned":
            ledger.record_post_processing("plan_public_sides")
        candidates = compile_workload(raw_workload, domain=dom)

        attr_index = {a: i for i, a in enumerate(dom.attrs)}
        if self.initial_cliques is None:
            init_cliques = [(a,) for a in dom.attrs]
        else:
            init_cliques = list(
                dict.fromkeys(
                    _canonical_clique(cl, attr_index) for cl in self.initial_cliques
                )
            )
            if not init_cliques:
                raise ValueError("initial_cliques must not be empty.")

        admission_time = 0.0
        init_adm_time = 0.0
        if admission is not None:
            t_adm = time.perf_counter()
            committed_init: list[tuple[str, ...]] = []
            for cl in init_cliques:
                admission.commit(cl, committed_init)
                committed_init.append(cl)
            init_adm_time = time.perf_counter() - t_adm
            admission_time += init_adm_time

        rounds = self.rounds if self.rounds is not None else 16 * len(dom.attrs)
        sigma = math.sqrt(float(rounds) / (0.9 * rho_budget))
        eps = math.sqrt(8.0 * 0.1 * rho_budget / float(rounds))

        init_rho = float(len(init_cliques)) / (sigma * sigma)
        if init_rho > rho_budget + ledger.tol:
            raise ValueError(
                f"Initial {len(init_cliques)} measurements require rho={init_rho:.6g} "
                f"> budget {rho_budget:.6g}; increase rounds (currently {rounds})."
            )

        measurements: list[LinearMeasurement] = []
        for cl in init_cliques:
            x = np.asarray(ds.project(cl).datavector(), dtype=np.float64)
            y = x + seed_state.np_rng.normal(0.0, sigma, size=x.size)
            ledger.record_gaussian(
                f"init_measure_{'_'.join(cl)}",
                sigma,
                sensitivity=math.sqrt(2.0),
                count=1,
            )
            measurements.append(LinearMeasurement(y, cl, stddev=sigma))

        t_fit_start = time.perf_counter()
        # Under bounded DP N is public; _fit_mrf estimates known_total from noisy 1-way counts (0 DP cost post-processing).
        model = _fit_mrf(
            dom,
            measurements,
            iters=self.max_iters,
        )
        fit_time = time.perf_counter() - t_fit_start

        answers: dict[tuple[str, ...], np.ndarray] = {}

        def _get_answer(cl_key: tuple[str, ...]) -> np.ndarray:
            arr = answers.get(cl_key)
            if arr is None:
                arr = np.asarray(ds.project(cl_key).datavector(), dtype=np.float64)
                answers[cl_key] = arr
            return arr

        init_time = max(
            0.0, (time.perf_counter() - t_init_start) - fit_time - init_adm_time
        )

        select_time = 0.0
        measure_time = 0.0
        round_scopes: list[tuple[str, ...]] = []
        n_rejected_per_round: list[int] = []
        anneal_count = 0
        anneal_scale = math.sqrt(self.anneal_rho_factor)
        stopped_early_reason: str | None = None

        t = 0
        terminate = False
        while not terminate:
            remaining = ledger.remaining
            if remaining <= 1e-15:
                stopped_early_reason = "budget_exhausted"
                break

            rho_round = (eps * eps) / 8.0 + 1.0 / (sigma * sigma)
            if remaining < 2.0 * rho_round:
                # Clamp final round safely within remaining zCDP budget.
                rem_safe = remaining * (1.0 - 1e-12)
                sigma = math.sqrt(1.0 / (0.9 * rem_safe))
                eps = math.sqrt(8.0 * 0.1 * rem_safe)
                terminate = True
                projected_rho = ledger.spent + (eps * eps) / 8.0 + 1.0 / (sigma * sigma)
            else:
                projected_rho = ledger.spent + rho_round

            size_limit = self.max_model_size * min(1.0, projected_rho / rho_budget)

            filter_timings: dict[str, float] = {}
            small_candidates, n_rejected_ci = filter_candidates(
                candidates,
                model,
                size_limit,
                admission=admission,
                timings_out=filter_timings,
            )
            admission_time += filter_timings.get("admission", 0.0)
            select_time += filter_timings.get("size_filter", 0.0)
            n_rejected_per_round.append(n_rejected_ci)

            if not small_candidates:
                stopped_early_reason = "no_admissible_candidates"
                break

            t += 1

            t_sel = time.perf_counter()
            errors: dict[tuple[str, ...], float] = {}
            max_weight = 0.0
            for cand, wgt in small_candidates.items():
                bias = math.sqrt(2.0 / math.pi) * sigma * float(dom.size(cand))
                xest = np.asarray(model.project(cand).datavector(), dtype=np.float64)
                l1_err = float(np.linalg.norm(_get_answer(cand) - xest, 1))
                errors[cand] = float(wgt) * (l1_err - bias)
                max_weight = max(max_weight, abs(float(wgt)))

            if max_weight <= 0.0:
                raise ValueError(
                    "All admissible candidate weights are zero; cannot run Exponential Mechanism."
                )

            cl = exponential_mechanism(
                errors, eps, 2.0 * max_weight, seed_state.np_rng
            )
            ledger.record_exponential(f"round_{t}_select", eps, count=1)
            select_time += time.perf_counter() - t_sel

            if admission is not None:
                t_adm = time.perf_counter()
                admission.commit(cl, model.cliques)
                admission_time += time.perf_counter() - t_adm

            t_meas = time.perf_counter()
            n_cells = int(dom.size(cl))
            x = _get_answer(cl)
            y = x + seed_state.np_rng.normal(0.0, sigma, size=n_cells)
            ledger.record_gaussian(
                f"round_{t}_measure", sigma, sensitivity=math.sqrt(2.0), count=1
            )
            measurements.append(LinearMeasurement(y, cl, stddev=sigma))
            round_scopes.append(cl)
            measure_time += time.perf_counter() - t_meas

            t_refit = time.perf_counter()
            z = np.asarray(model.project(cl).datavector(), dtype=np.float64)
            model = _fit_mrf(
                dom,
                measurements,
                iters=self.max_iters,
                potentials=model.potentials,
            )
            w = np.asarray(model.project(cl).datavector(), dtype=np.float64)
            fit_time += time.perf_counter() - t_refit

            if float(np.linalg.norm(w - z, 1)) <= sigma * math.sqrt(2.0 / math.pi) * float(n_cells):
                sigma /= anneal_scale
                eps *= anneal_scale
                anneal_count += 1

        polish_iters = self.max_iters if self.final_iters is None else self.final_iters
        if polish_iters > 0:
            t_polish = time.perf_counter()
            model = _fit_mrf(
                dom,
                measurements,
                iters=polish_iters,
                potentials=model.potentials,
            )
            fit_time += time.perf_counter() - t_polish

        ledger.assert_within_budget()

        pgm_model = PGMModel(model, original_domain=dom)
        sample_rng = np.random.default_rng(int(seed_state.np_rng.integers(0, 2**63 - 1)))

        def _sample(n: int) -> pd.DataFrame:
            prev_state = np.random.get_state()
            np.random.seed(int(sample_rng.integers(0, 2**32 - 1)))
            try:
                return pgm_model.sample(n, method="sample", rng=sample_rng)
            finally:
                np.random.set_state(prev_state)

        scopes = list(dict.fromkeys(m.clique for m in measurements))
        edge_set: set[tuple[str, str]] = set()
        for cl in scopes:
            if len(cl) >= 2:
                for u, v in itertools.combinations(cl, 2):
                    edge_set.add((u, v))
        edges = sorted(edge_set)

        side_assignments = admission.side_assignments() if admission is not None else {}
        first_side = next(iter(side_assignments.values()), {})

        total_time = time.perf_counter() - t_start
        timings = {
            "init": float(init_time),
            "admission": float(admission_time),
            "select": float(select_time),
            "measure": float(measure_time),
            "fit": float(fit_time),
            "total": float(total_time),
        }

        structure: dict[str, Any] = {
            "scopes": [list(cl) for cl in scopes],
            "initial_scopes": [list(cl) for cl in init_cliques],
            "round_scopes": [list(cl) for cl in round_scopes],
            "edges": [list(e) for e in edges],
            "side": first_side,
            "side_assignments": side_assignments,
            "n_rejected_per_round": n_rejected_per_round,
            "n_rejected_total": int(sum(n_rejected_per_round)),
            "rounds_completed": t,
            "anneal_count": anneal_count,
            "stopped_early_reason": stopped_early_reason,
            "admission_mode": "none" if admission is None else admission.mode,
        }

        return FitResult(
            model=pgm_model,
            sample_fn=_sample,
            structure=structure,
            ledger=ledger,
            timings=timings,
        )


class PrivCIAIM(AIM):
    """Structurally CI-constrained AIM synthesizer using SepIndex (and wrong-graph ablations)."""

    name: str = "privci_aim"

    def __init__(
        self,
        *,
        admission_mode: AdmissionMode = "sep",
        **kwargs: Any,
    ) -> None:
        if admission_mode not in ("sep", "direct_only", "triangulated", "planned"):
            raise ValueError(
                "admission_mode must be 'sep', 'direct_only', 'triangulated', or 'planned', "
                f"got {admission_mode!r}."
            )
        super().__init__(**kwargs)
        self.admission_mode: AdmissionMode = admission_mode
        if admission_mode == "sep":
            self.name = "privci_aim"
        else:
            self.name = f"privci_aim_{admission_mode}"

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
        *,
        workload: Sequence[Any] | None = None,
    ) -> _CIAdmission:
        return _CIAdmission(domain, constraints, mode=self.admission_mode)


class PrivCIAIMPlanned(PrivCIAIM):
    """PrivCI-AIM ablation using pre-planned L/R free-attribute sides from public inputs."""

    name: str = "privci_aim_planned"

    def __init__(
        self,
        *,
        planned_sides: Mapping[str, Mapping[str, str]] | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("admission_mode", None)
        super().__init__(admission_mode="planned", **kwargs)
        self.planned_sides = (
            {str(k): {str(a): str(s) for a, s in v.items()} for k, v in planned_sides.items()}
            if planned_sides is not None
            else None
        )

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
        *,
        workload: Sequence[Any] | None = None,
    ) -> _CIAdmission:
        sides = (
            self.planned_sides
            if self.planned_sides is not None
            else compute_public_planned_sides(domain, constraints, workload)
        )
        return _CIAdmission(
            domain,
            constraints,
            mode="planned",
            planned_sides=sides,
        )
