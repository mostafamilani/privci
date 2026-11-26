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
import numpy as np
import pandas as pd
from scipy.special import softmax

from privci_j.admission import MultiSepIndex
from privci_j.constraints import CISpec, validate_constraints
from privci_j.ledger import PrivacyLedger
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.models import PGMModel, _normalize_domain
from privci_j.seeding import set_global_seed

AdmissionMode = Literal["sep", "direct_only", "triangulated"]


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


class _CIAdmission:
    """Internal CI admission gate supporting SepIndex and wrong-graph ablations."""

    def __init__(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
        *,
        mode: AdmissionMode = "sep",
    ) -> None:
        if mode not in ("sep", "direct_only", "triangulated"):
            raise ValueError(
                f"admission_mode must be 'sep', 'direct_only', or 'triangulated', got {mode!r}."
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

    def admits(
        self,
        clique: Sequence[str],
        current_cliques: Sequence[Sequence[str]] = (),
    ) -> bool:
        cl = tuple(str(a) for a in clique)
        if self.mode == "sep":
            return self._sep_index.admits(cl)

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
        if self.mode == "triangulated":
            # Every triangulated-admissible clique is also scope-graph admissible.
            self._sep_index.commit(cl)

    def side_assignments(self) -> dict[str, dict[str, str]]:
        if self.mode == "direct_only":
            return {}
        return self._sep_index.side_assignments()


def filter_candidates(
    candidates: Mapping[tuple[str, ...], float],
    model: MarkovRandomField,
    size_limit: float,
    admission: MultiSepIndex | _CIAdmission | None = None,
) -> tuple[dict[tuple[str, ...], float], int]:
    """Filter candidates by CI admission (first, at zero privacy cost) then model size."""
    admissible: list[tuple[str, ...]] = []
    n_rejected_ci = 0

    for cl in candidates:
        if admission is not None:
            ok = (
                admission.admits(cl)
                if isinstance(admission, MultiSepIndex)
                else admission.admits(cl, model.cliques)
            )
            if not ok:
                n_rejected_ci += 1
                continue
        admissible.append(cl)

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
        admission = self._build_admission(dom, constraints)

        t_init_start = time.perf_counter()
        raw_workload = (
            self.workload
            if self.workload is not None
            else default_workload(dom, degree=self.degree, max_cells=self.max_cells)
        )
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

        if admission is not None:
            committed_init: list[tuple[str, ...]] = []
            for cl in init_cliques:
                admission.commit(cl, committed_init)
                committed_init.append(cl)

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

        answers = {
            cl: np.asarray(ds.project(cl).datavector(), dtype=np.float64)
            for cl in candidates
        }
        init_time = (time.perf_counter() - t_init_start) - fit_time

        admission_time = 0.0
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

            t_adm = time.perf_counter()
            small_candidates, n_rejected_ci = filter_candidates(
                candidates,
                model,
                size_limit,
                admission=admission,
            )
            admission_time += time.perf_counter() - t_adm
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
                l1_err = float(np.linalg.norm(answers[cand] - xest, 1))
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
                admission.commit(cl, model.cliques)

            t_meas = time.perf_counter()
            n_cells = int(dom.size(cl))
            x = answers[cl]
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
        if admission_mode not in ("sep", "direct_only", "triangulated"):
            raise ValueError(
                f"admission_mode must be 'sep', 'direct_only', or 'triangulated', got {admission_mode!r}."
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
    ) -> _CIAdmission:
        return _CIAdmission(domain, constraints, mode=self.admission_mode)
