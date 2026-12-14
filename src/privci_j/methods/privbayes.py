"""PrivBayes and structurally CI-constrained PrivCI-PrivBayes (d-sep & moral ablation)."""

from __future__ import annotations

from collections import deque
import itertools
import math
import time
from typing import Any, Literal, Mapping, Sequence

from mbi import Dataset, Domain
import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import softmax

from privci_j.admission import DSepIndex, MultiSepIndex
from privci_j.constraints import CISpec, validate_constraints
from privci_j.ledger import PrivacyLedger
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.models import BNModel, _normalize_domain
from privci_j.seeding import set_global_seed

PrivBayesAdmissionMode = Literal["dsep", "moral"]
NoiseMechanism = Literal["gaussian", "laplace"]
OrderingMode = Literal["random", "ci_endpoints"]


def mi_sensitivity(n_tuples: int, child_card: int, parent_card: int) -> float:
    """Bounded-DP L1 sensitivity of empirical MI(child; parents) in nats (PrivBayes Lemma 4.1)."""
    if n_tuples <= 1 or child_card <= 1 or parent_card <= 1:
        return 0.0
    n = float(n_tuples)
    if child_card <= 2 or parent_card <= 2:
        a = math.log(n) / n
        b = ((n - 1.0) / n) * math.log(n / (n - 1.0))
        return float(a + b)
    a = (2.0 / n) * math.log((n + 1.0) / 2.0)
    b = ((n - 1.0) / n) * math.log((n + 1.0) / (n - 1.0))
    return float(a + b)


def empirical_mi_parent_set(
    codes: Mapping[str, np.ndarray],
    domain: Domain,
    child: str,
    parents: Sequence[str],
) -> float:
    """Compute exact unsmoothed empirical mutual information I(child; parents) in nats."""
    pa_list = tuple(str(p) for p in parents)
    if not pa_list:
        return 0.0
    child_arr = codes[child]
    n = int(child_arr.size)
    if n <= 0:
        return 0.0

    k_c = int(domain[child])
    pa_cards = tuple(int(domain[p]) for p in pa_list)
    k_pa = math.prod(pa_cards)
    if k_c <= 1 or k_pa <= 1:
        return 0.0

    if len(pa_list) == 1:
        pa_flat = codes[pa_list[0]]
    else:
        pa_flat = np.ravel_multi_index([codes[p] for p in pa_list], dims=pa_cards)

    if k_c * k_pa <= 500_000:
        joint_flat = pa_flat * k_c + child_arr
        counts = np.bincount(joint_flat, minlength=k_pa * k_c).reshape((k_pa, k_c)).astype(np.float64)
        p_xy = counts / float(n)
        p_x = p_xy.sum(axis=1, keepdims=True)
        p_y = p_xy.sum(axis=0, keepdims=True)
        mask = p_xy > 0.0
        denom = p_x * p_y
        mi = float(np.sum(p_xy[mask] * np.log(p_xy[mask] / denom[mask])))
        return max(0.0, mi)

    # Sparse fallback for very large parent product spaces.
    _, c_inv = np.unique(child_arr, return_inverse=True)
    _, p_inv = np.unique(pa_flat, return_inverse=True)
    u_c = int(c_inv.max()) + 1
    u_p = int(p_inv.max()) + 1
    joint_flat = p_inv * u_c + c_inv
    uniq, cnts = np.unique(joint_flat, return_counts=True)
    p_xy = cnts.astype(np.float64) / float(n)
    row_i = uniq // u_c
    col_j = uniq % u_c
    p_p = np.bincount(p_inv, minlength=u_p).astype(np.float64) / float(n)
    p_c = np.bincount(c_inv, minlength=u_c).astype(np.float64) / float(n)
    mi = float(np.sum(p_xy * np.log(p_xy / (p_p[row_i] * p_c[col_j]))))
    return max(0.0, mi)


class _MoralAdmission:
    """Moral-graph undirected separation gate for PrivCI-PrivBayes ablation.

    Moralizing a DAG connects each child to its parents and marries all parents
    within each family {child} U parents, which is exact clique insertion into
    MultiSepIndex plus DAG acyclicity enforcement.
    """

    def __init__(self, domain: Domain, constraints: Sequence[CISpec]) -> None:
        self._attrs = tuple(domain.attrs)
        self._attr_set = frozenset(self._attrs)
        validate_constraints(constraints, self._attrs)
        self._sep = MultiSepIndex(self._attrs, constraints)
        self._graph = nx.DiGraph()
        self._graph.add_nodes_from(self._attrs)

    @property
    def graph(self) -> nx.DiGraph:
        return self._graph.copy()

    def admits(self, candidate: tuple[str, Sequence[str]]) -> bool:
        child, parents = candidate
        child_s = str(child)
        if child_s not in self._attr_set:
            raise ValueError(f"Unknown child attribute {child_s!r}.")
        if isinstance(parents, (str, bytes)):
            raise TypeError(f"parents must be a sequence of attribute names, not {parents!r}.")
        parents_t = tuple(dict.fromkeys(str(p) for p in parents))
        unknown = [p for p in parents_t if p not in self._attr_set]
        if unknown:
            raise ValueError(f"Unknown parent attribute(s) {unknown} for child {child_s!r}.")
        if child_s in parents_t:
            return False

        all_parents = tuple(
            dict.fromkeys((*self._graph.predecessors(child_s), *parents_t))
        )
        new_edges = [(p, child_s) for p in parents_t if not self._graph.has_edge(p, child_s)]
        self._graph.add_edges_from(new_edges)
        try:
            if not nx.is_directed_acyclic_graph(self._graph):
                return False
            return self._sep.admits((child_s,) + all_parents)
        finally:
            self._graph.remove_edges_from(new_edges)

    def commit(self, candidate: tuple[str, Sequence[str]]) -> None:
        child, parents = candidate
        child_s = str(child)
        if isinstance(parents, (str, bytes)):
            raise TypeError(f"parents must be a sequence of attribute names, not {parents!r}.")
        parents_t = tuple(dict.fromkeys(str(p) for p in parents))
        if not self.admits((child_s, parents_t)):
            raise ValueError(
                f"Candidate ({child_s!r}, {parents_t!r}) violates moral-graph separation or acyclicity."
            )
        all_parents = tuple(
            dict.fromkeys((*self._graph.predecessors(child_s), *parents_t))
        )
        self._sep.commit((child_s,) + all_parents)
        self._graph.add_edges_from((p, child_s) for p in parents_t)

    def side_assignments(self) -> dict[str, dict[str, str]]:
        return self._sep.side_assignments()


def _proxy_colliders_for_constraint(
    dag_parents: Mapping[str, tuple[str, ...]],
    attrs: Sequence[str],
    constraint: CISpec,
) -> list[str]:
    """Identify free-attribute colliders reachable from both X and Y outside Z."""
    z_set = set(constraint.Z)
    x_set = set(constraint.X)
    y_set = set(constraint.Y)

    undirected: dict[str, set[str]] = {a: set() for a in attrs}
    for child, pa in dag_parents.items():
        for p in pa:
            undirected[child].add(p)
            undirected[p].add(child)

    def _reachable(seeds: set[str], blocked: set[str]) -> set[str]:
        seen = {s for s in seeds if s not in blocked}
        q = deque(seen)
        while q:
            u = q.popleft()
            for v in undirected[u]:
                if v not in blocked and v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    found: list[str] = []
    for w in constraint.free_attrs(attrs):
        pa = dag_parents.get(w, ())
        if len(pa) < 2:
            continue
        blocked = z_set | {w}
        reach_x = _reachable(x_set, blocked)
        reach_y = _reachable(y_set, blocked)
        pa_x = [p for p in pa if p in reach_x]
        pa_y = [p for p in pa if p in reach_y]
        if pa_x and pa_y and any(px != py for px in pa_x for py in pa_y):
            found.append(w)
    return sorted(found)


class PrivBayes(Synthesizer):
    """Unconstrained PrivBayes synthesizer (Zhang et al., ACM TODS 2017) with zCDP accounting."""

    name: str = "privbayes"

    def __init__(
        self,
        *,
        degree: int = 2,
        budget_split: tuple[float, float] = (0.5, 0.5),
        noise_mechanism: NoiseMechanism = "gaussian",
        max_family_cells: int | None = None,
        ordering_mode: OrderingMode = "random",
    ) -> None:
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) < 0:
            raise ValueError(f"degree must be an integer >= 0, got {degree!r}.")
        if len(budget_split) != 2:
            raise ValueError(f"budget_split must have 2 weights, got {budget_split!r}.")
        weights = (float(budget_split[0]), float(budget_split[1]))
        if any(not math.isfinite(w) or w <= 0.0 for w in weights):
            raise ValueError(f"budget_split weights must be finite and > 0, got {weights!r}.")
        if not math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"budget_split must sum to 1.0, got {sum(weights):.12g}.")
        if noise_mechanism not in ("gaussian", "laplace"):
            raise ValueError(
                f"noise_mechanism must be 'gaussian' or 'laplace', got {noise_mechanism!r}."
            )
        if max_family_cells is not None and int(max_family_cells) < 1:
            raise ValueError(f"max_family_cells must be >= 1, got {max_family_cells!r}.")
        if ordering_mode not in ("random", "ci_endpoints"):
            raise ValueError(
                f"ordering_mode must be 'random' or 'ci_endpoints', got {ordering_mode!r}."
            )

        self.degree = int(degree)
        self.budget_split = weights
        self.noise_mechanism: NoiseMechanism = noise_mechanism
        self.max_family_cells = int(max_family_cells) if max_family_cells is not None else None
        self.ordering_mode: OrderingMode = ordering_mode

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
    ) -> DSepIndex | _MoralAdmission | None:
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

        attrs = tuple(dom.attrs)
        d = len(attrs)
        if d == 0:
            raise ValueError("domain must contain at least one attribute.")
        missing_cols = [c for c in attrs if c not in ds.df.columns]
        if missing_cols:
            raise ValueError(f"Dataset is missing domain columns {missing_cols}.")
        n_tuples = len(ds.df)
        if n_tuples <= 0:
            raise ValueError("Cannot fit PrivBayes on an empty dataset.")

        attr_index = {a: i for i, a in enumerate(attrs)}
        codes: dict[str, np.ndarray] = {}
        for col in attrs:
            arr = ds.df[col].to_numpy(dtype=np.int64, copy=False)
            if np.any(arr < 0) or np.any(arr >= int(dom[col])):
                raise ValueError(
                    f"Column '{col}' contains values outside [0, {int(dom[col]) - 1}]."
                )
            codes[col] = arr

        seed_state = set_global_seed(seed)
        ledger = PrivacyLedger(rho_budget)
        admission = self._build_admission(dom, constraints)

        rho_safe = rho_budget * (1.0 - 1e-12)
        if d == 1:
            rho_struct = 0.0
            rho_cpt = rho_safe
        else:
            rho_struct = rho_safe * self.budget_split[0]
            rho_cpt = rho_safe * self.budget_split[1]

        # Step 1: Data-independent root attribute (0 DP cost)
        use_ci_tiers = self.ordering_mode == "ci_endpoints" and bool(constraints)
        if use_ci_tiers:
            z_all = {a for c in constraints for a in c.Z}
            xy_all = {a for c in constraints for a in (*c.X, *c.Y)} - z_all
            tier0_z = [a for a in attrs if a in z_all]
            tier1_xy = [a for a in attrs if a in xy_all]
            tier2_free = [a for a in attrs if a not in z_all and a not in xy_all]
            ci_tiers: tuple[set[str], ...] = (
                set(tier0_z),
                set(tier1_xy),
                set(tier2_free),
            )
            first_tier = tier0_z or tier1_xy or tier2_free
            root = first_tier[int(seed_state.np_rng.integers(0, len(first_tier)))]
        else:
            ci_tiers = ()
            root_idx = int(seed_state.np_rng.integers(0, d))
            root = attrs[root_idx]
        visited_order: list[str] = [root]
        dag_parents: dict[str, tuple[str, ...]] = {root: ()}
        remaining: list[str] = [a for a in attrs if a != root]

        admission_time = 0.0
        if admission is not None:
            t_adm = time.perf_counter()
            admission.commit((root, ()))
            admission_time += time.perf_counter() - t_adm

        # Step 2: Greedy Bayesian network construction
        select_time = 0.0
        n_rejected_per_round: list[int] = []
        eps_step = math.sqrt(8.0 * rho_struct / float(d - 1)) if d > 1 else 0.0

        for step in range(1, d):
            max_s = min(len(visited_order), self.degree)
            candidates: list[tuple[str, tuple[str, ...]]] = []
            n_rejected_round = 0

            if use_ci_tiers:
                rem_set = set(remaining)
                active_tier = next((t for t in ci_tiers if t & rem_set), rem_set)
                step_remaining = [a for a in remaining if a in active_tier]
            else:
                step_remaining = remaining

            t_enum_start = time.perf_counter()
            round_adm_time = 0.0
            for child in step_remaining:
                child_cands: list[tuple[str, tuple[str, ...]]] = []
                for s in range(max_s, -1, -1):
                    if s == 0:
                        cand_pa: tuple[str, ...] = ()
                        if admission is None:
                            ok = True
                        else:
                            t_adm = time.perf_counter()
                            ok = admission.admits((child, cand_pa))
                            round_adm_time += time.perf_counter() - t_adm
                        if ok:
                            child_cands.append((child, cand_pa))
                            break
                        n_rejected_round += 1
                    else:
                        for raw_pa in itertools.combinations(visited_order, s):
                            pa = tuple(sorted(raw_pa, key=attr_index.__getitem__))
                            if (
                                self.max_family_cells is not None
                                and int(dom.size((child,) + pa)) > self.max_family_cells
                            ):
                                continue
                            if admission is None:
                                ok = True
                            else:
                                t_adm = time.perf_counter()
                                ok = admission.admits((child, pa))
                                round_adm_time += time.perf_counter() - t_adm
                            if ok:
                                child_cands.append((child, pa))
                            elif s == max_s:
                                n_rejected_round += 1
                        if child_cands:
                            break
                candidates.extend(child_cands)
            admission_time += round_adm_time
            select_time += max(0.0, (time.perf_counter() - t_enum_start) - round_adm_time)
            n_rejected_per_round.append(n_rejected_round)

            if not candidates:
                raise RuntimeError(f"No admissible candidate (child, parents) found at step {step}.")

            candidates.sort(key=lambda item: (item[0], item[1]))

            t_sel_start = time.perf_counter()
            sens_list = [
                mi_sensitivity(
                    n_tuples,
                    int(dom[child]),
                    math.prod(int(dom[p]) for p in pa) if pa else 1,
                )
                for child, pa in candidates
            ]
            delta_max = max(sens_list)

            if len(candidates) == 1:
                chosen_child, chosen_pa = candidates[0]
                ledger.record_post_processing(f"select_attr_{step}_singleton")
            elif delta_max <= 0.0:
                idx = int(seed_state.np_rng.integers(0, len(candidates)))
                chosen_child, chosen_pa = candidates[idx]
                ledger.record_post_processing(f"select_attr_{step}_zero_sens")
            else:
                scores = np.array(
                    [
                        empirical_mi_parent_set(codes, dom, child, pa)
                        for child, pa in candidates
                    ],
                    dtype=np.float64,
                )
                shifted = scores - np.max(scores)
                logits = 0.5 * eps_step * shifted / delta_max
                probs = softmax(logits)
                probs = probs / float(np.sum(probs))
                idx = int(seed_state.np_rng.choice(len(candidates), p=probs))
                chosen_child, chosen_pa = candidates[idx]
                ledger.record_exponential(f"select_attr_{step}", eps_step, count=1)
            select_time += time.perf_counter() - t_sel_start

            if admission is not None:
                t_adm = time.perf_counter()
                admission.commit((chosen_child, chosen_pa))
                admission_time += time.perf_counter() - t_adm
            dag_parents[chosen_child] = chosen_pa
            visited_order.append(chosen_child)
            remaining.remove(chosen_child)

        # Step 3: Deduplicate families to maximal subsets and measure noisy marginals
        t_meas_start = time.perf_counter()
        node_families: dict[str, tuple[str, ...]] = {
            v: tuple(sorted((v,) + dag_parents[v], key=attr_index.__getitem__))
            for v in visited_order
        }
        unique_families = sorted(
            set(node_families.values()),
            key=lambda fam: (-len(fam), fam),
        )
        maximal_families: list[tuple[str, ...]] = []
        for fam in unique_families:
            fam_set = set(fam)
            if not any(fam_set.issubset(other) for other in maximal_families):
                maximal_families.append(fam)
        maximal_families.sort(key=lambda fam: (len(fam), fam))

        m_fams = len(maximal_families)
        noisy_tables: dict[tuple[str, ...], np.ndarray] = {}

        if self.noise_mechanism == "gaussian":
            sens_l2 = math.sqrt(2.0)
            sigma_cpt = math.sqrt(float(m_fams) * (sens_l2 ** 2) / (2.0 * rho_cpt))
            for fam in maximal_families:
                shape = tuple(int(dom[a]) for a in fam)
                flat_idx = np.ravel_multi_index([codes[a] for a in fam], dims=shape)
                counts = np.bincount(flat_idx, minlength=math.prod(shape)).reshape(shape).astype(
                    np.float64
                )
                noise = seed_state.np_rng.normal(0.0, sigma_cpt, size=counts.shape)
                noisy_tables[fam] = counts + noise
                ledger.record_gaussian(
                    f"cpt_{'_'.join(fam)}",
                    sigma_cpt,
                    sensitivity=sens_l2,
                    count=1,
                )
        else:
            sens_l1 = 2.0
            eps_lap = math.sqrt(2.0 * rho_cpt / float(m_fams))
            scale_lap = sens_l1 / eps_lap
            for fam in maximal_families:
                shape = tuple(int(dom[a]) for a in fam)
                flat_idx = np.ravel_multi_index([codes[a] for a in fam], dims=shape)
                counts = np.bincount(flat_idx, minlength=math.prod(shape)).reshape(shape).astype(
                    np.float64
                )
                noise = seed_state.np_rng.laplace(0.0, scale_lap, size=counts.shape)
                noisy_tables[fam] = counts + noise
                ledger.record_pure_dp(f"cpt_{'_'.join(fam)}", eps_lap, count=1)
        measure_time = time.perf_counter() - t_meas_start

        # Step 4: Derive noisy CPTs (sum raw unclamped counts, clip >= 0, normalize with uniform fallback)
        t_fit_start = time.perf_counter()
        cpts: dict[str, np.ndarray] = {}
        cpt_uniform_fallback_count = 0
        cpt_total_rows = 0
        for v in visited_order:
            fam_v = node_families[v]
            fam_v_set = set(fam_v)
            containing = [F for F in maximal_families if fam_v_set.issubset(F)]
            # Deterministic smallest-cell, then length, then lexicographic tie-break
            best_fam = min(containing, key=lambda F: (int(dom.size(F)), len(F), F))
            raw_tbl = noisy_tables[best_fam]

            drop_axes = tuple(i for i, a in enumerate(best_fam) if a not in fam_v_set)
            marg = raw_tbl.sum(axis=drop_axes) if drop_axes else raw_tbl
            kept_order = [a for a in best_fam if a in fam_v_set]
            target_order = dag_parents[v] + (v,)
            perm = [kept_order.index(a) for a in target_order]
            arranged = np.transpose(marg, perm) if perm != list(range(len(target_order))) else marg

            clipped = np.clip(arranged, 0.0, None)
            row_sums = clipped.sum(axis=-1, keepdims=True)
            k_v = int(dom[v])
            uniform = np.full(clipped.shape, 1.0 / float(k_v), dtype=np.float64)
            pos_mask = row_sums > 0.0
            cpt_total_rows += int(row_sums.size)
            cpt_uniform_fallback_count += int(np.sum(~pos_mask))
            cpts[v] = np.where(
                pos_mask,
                clipped / np.where(pos_mask, row_sums, 1.0),
                uniform,
            )

        cpt_uniform_fallback_rate = (
            float(cpt_uniform_fallback_count) / float(cpt_total_rows)
            if cpt_total_rows > 0
            else 0.0
        )

        bn_model = BNModel(dom, dag_parents, cpts, order=visited_order)
        fit_time = time.perf_counter() - t_fit_start

        ledger.assert_within_budget()

        sample_rng = np.random.default_rng(int(seed_state.np_rng.integers(0, 2**63 - 1)))

        def _sample(n: int) -> pd.DataFrame:
            return bn_model.sample(n, rng=sample_rng)

        directed_edges = [
            [p, v]
            for v in visited_order
            for p in dag_parents[v]
        ]
        skeleton_edges = sorted(
            (min(u, v), max(u, v))
            for u, v in ((p, v) for v in visited_order for p in dag_parents[v])
        )
        colliders = sorted(v for v, pa in dag_parents.items() if len(pa) >= 2)
        proxy_colliders_by_c = {
            c.name: _proxy_colliders_for_constraint(dag_parents, attrs, c)
            for c in constraints
        }
        proxy_colliders = sorted(
            {w for cols in proxy_colliders_by_c.values() for w in cols}
        )

        if isinstance(admission, _MoralAdmission):
            side_assignments = admission.side_assignments()
            first_side = next(iter(side_assignments.values()), {})
            adm_mode = "moral"
        elif isinstance(admission, DSepIndex):
            side_assignments = {}
            first_side = {}
            adm_mode = "dsep"
        else:
            side_assignments = {}
            first_side = {}
            adm_mode = "none"

        total_time = time.perf_counter() - t_start
        timings = {
            "admission": float(admission_time),
            "select": float(select_time),
            "measure": float(measure_time),
            "fit": float(fit_time),
            "total": float(total_time),
        }
        structure: dict[str, Any] = {
            "scopes": [list(F) for F in maximal_families],
            "edges": [list(e) for e in skeleton_edges],
            "directed_edges": directed_edges,
            "dag_parents": {v: list(dag_parents[v]) for v in visited_order},
            "dag_order": list(visited_order),
            "colliders": colliders,
            "proxy_colliders": proxy_colliders,
            "proxy_colliders_by_constraint": proxy_colliders_by_c,
            "side": first_side,
            "side_assignments": side_assignments,
            "n_rejected_per_round": n_rejected_per_round,
            "n_rejected_total": int(sum(n_rejected_per_round)),
            "admission_mode": adm_mode,
            "ordering_mode": self.ordering_mode,
            "degree": self.degree,
            "noise_mechanism": self.noise_mechanism,
            "cpt_uniform_fallback_count": int(cpt_uniform_fallback_count),
            "cpt_uniform_fallback_rate": float(cpt_uniform_fallback_rate),
        }

        return FitResult(
            model=bn_model,
            sample_fn=_sample,
            structure=structure,
            ledger=ledger,
            timings=timings,
        )


class PrivCIPrivBayes(PrivBayes):
    """Structurally CI-constrained PrivBayes using DSepIndex (or moral-graph ablation)."""

    name: str = "privci_privbayes"

    def __init__(
        self,
        *,
        admission_mode: PrivBayesAdmissionMode = "dsep",
        ordering_mode: OrderingMode = "ci_endpoints",
        **kwargs: Any,
    ) -> None:
        if admission_mode not in ("dsep", "moral"):
            raise ValueError(
                f"admission_mode must be 'dsep' or 'moral', got {admission_mode!r}."
            )
        super().__init__(ordering_mode=ordering_mode, **kwargs)
        self.admission_mode: PrivBayesAdmissionMode = admission_mode
        self.name = (
            "privci_privbayes" if admission_mode == "dsep" else "privci_privbayes_moral"
        )

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
    ) -> DSepIndex | _MoralAdmission:
        validate_constraints(constraints, domain.attrs)
        if self.admission_mode == "dsep":
            return DSepIndex(domain.attrs, constraints)
        return _MoralAdmission(domain, constraints)
