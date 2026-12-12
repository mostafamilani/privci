"""MST and PrivCI-MST synthesizers built on mbi 1.0.0 with zCDP ledger accounting."""

from __future__ import annotations

import itertools
import math
import time
from typing import Any, Sequence

import jax.numpy as jnp
from mbi import (
    Dataset,
    Domain,
    Factor,
    LinearMeasurement,
    estimation,
    marginal_oracles,
)
import numpy as np
import pandas as pd

from privci_j.admission import MultiSepIndex
from privci_j.constraints import CISpec, validate_constraints
from privci_j.ledger import PrivacyLedger
from privci_j.methods.aim import exponential_mechanism
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.models import PGMModel, _normalize_domain
from privci_j.seeding import set_global_seed


def _make_scaled_query(weights: jnp.ndarray):
    """Bind per-column scaling vector into an mbi 1.0.0 Factor query callable."""
    return lambda mu: mu.datavector() * weights


def compress_domain(
    data: Dataset,
    unary_measurements: Sequence[LinearMeasurement],
    threshold_std: float = 3.0,
) -> tuple[Dataset, list[LinearMeasurement], dict[str, np.ndarray]]:
    """Collapse low-support unary categories (< threshold_std * sigma) as DP post-processing.

    Tail counts are summed and divided by sqrt(k_tail) so the transformed noisy
    tail measurement retains variance sigma^2.
    """
    if not math.isfinite(threshold_std) or threshold_std < 0.0:
        raise ValueError(f"threshold_std must be finite and >= 0, got {threshold_std!r}.")

    df = data.df.copy()
    supports: dict[str, np.ndarray] = {}
    new_measurements: list[LinearMeasurement] = []
    new_dom_dict: dict[str, int] = {}

    for M in unary_measurements:
        if len(M.clique) != 1:
            raise ValueError(f"compress_domain expects 1-way measurements, got {M.clique}.")
        col = M.clique[0]
        y = np.asarray(M.noisy_measurement, dtype=np.float64)
        sigma = float(M.stddev)
        sup = y >= (float(threshold_std) * sigma)
        supports[col] = sup

        if sup.all():
            new_measurements.append(M)
            new_dom_dict[col] = int(sup.size)
            continue

        k_tail = int(np.sum(~sup))
        denom = math.sqrt(float(k_tail))
        kept = y[sup]
        tail_sum = float(y[~sup].sum()) / denom
        y2 = np.append(kept, tail_sum)

        I2 = np.ones(y2.size, dtype=np.float64)
        I2[-1] = 1.0 / denom
        query = _make_scaled_query(jnp.asarray(I2))
        new_measurements.append(LinearMeasurement(y2, M.clique, sigma, query=query))

        size_kept = int(kept.size)
        new_dom_dict[col] = size_kept + 1

        lut = np.full(sup.size, size_kept, dtype=np.int64)
        lut[np.where(sup)[0]] = np.arange(size_kept, dtype=np.int64)
        df[col] = lut[df[col].to_numpy(dtype=np.int64, copy=False)]

    new_dom = Domain(list(data.domain.attrs), [new_dom_dict[c] for c in data.domain.attrs])
    return Dataset(df, new_dom), new_measurements, supports


class MST(Synthesizer):
    """Unconstrained MST synthesizer (McKenna et al., JPC 2021) on mbi 1.0.0."""

    name: str = "mst"

    def __init__(
        self,
        *,
        budget_split: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        compress_domain: bool = True,
        threshold_std: float = 3.0,
        md_iters_select: int = 2500,
        md_iters_final: int = 10000,
    ) -> None:
        if len(budget_split) != 3:
            raise ValueError(f"budget_split must have 3 weights, got {budget_split!r}.")
        weights = tuple(float(w) for w in budget_split)
        if any(not math.isfinite(w) or w <= 0.0 for w in weights):
            raise ValueError(f"budget_split weights must be finite and > 0, got {weights!r}.")
        if not math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"budget_split must sum to 1.0, got {sum(weights):.12g}.")
        if not math.isfinite(threshold_std) or threshold_std < 0.0:
            raise ValueError(f"threshold_std must be finite and >= 0, got {threshold_std!r}.")
        if md_iters_select < 1:
            raise ValueError(f"md_iters_select must be >= 1, got {md_iters_select!r}.")
        if md_iters_final < 1:
            raise ValueError(f"md_iters_final must be >= 1, got {md_iters_final!r}.")

        self.budget_split = weights
        self.compress_domain = bool(compress_domain)
        self.threshold_std = float(threshold_std)
        self.md_iters_select = int(md_iters_select)
        self.md_iters_final = int(md_iters_final)

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
    ) -> MultiSepIndex | None:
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

        attrs = list(dom.attrs)
        if not attrs:
            raise ValueError("domain must contain at least one attribute.")
        missing_cols = [c for c in attrs if c not in ds.df.columns]
        if missing_cols:
            raise ValueError(f"Dataset is missing domain columns {missing_cols}.")

        seed_state = set_global_seed(seed)
        ledger = PrivacyLedger(rho_budget)
        admission = self._build_admission(dom, constraints)

        admission_time = 0.0
        unary_cliques = [(col,) for col in attrs]
        if admission is not None:
            t_adm = time.perf_counter()
            for cl in unary_cliques:
                admission.commit(cl)
            admission_time += time.perf_counter() - t_adm

        # Tiny FP guard ensures the 3 phases never exceed rho_budget + tol.
        rho_safe = rho_budget * (1.0 - 1e-12)
        rho_1 = rho_safe * self.budget_split[0]
        rho_sel = rho_safe * self.budget_split[1]
        rho_2 = rho_safe * self.budget_split[2]

        # Phase 1: 1-way Gaussian measurements (budget: rho_1, bounded DP delta_2 = sqrt(2))
        t_init_start = time.perf_counter()
        d = len(attrs)
        sigma_1 = math.sqrt(float(d) / rho_1)
        log1: list[LinearMeasurement] = []
        for cl in unary_cliques:
            x = np.asarray(ds.project(cl).datavector(), dtype=np.float64)
            y = x + seed_state.np_rng.normal(0.0, sigma_1, size=x.size)
            ledger.record_gaussian(
                f"unary_{cl[0]}", sigma_1, sensitivity=math.sqrt(2.0), count=1
            )
            log1.append(LinearMeasurement(y, cl, stddev=sigma_1))

        # Estimate dp_total from uncompressed 1-way measurements (post-processing, 0 cost).
        dp_total = max(1.0, float(estimation.minimum_variance_unbiased_total(log1)))
        init_time = time.perf_counter() - t_init_start

        # Phase 2: Optional unary domain compression (0 privacy cost)
        t_comp_start = time.perf_counter()
        if self.compress_domain:
            data_c, log1_c, supports = compress_domain(
                ds, log1, threshold_std=self.threshold_std
            )
            ledger.record_post_processing("compress_domain")
        else:
            data_c, log1_c, supports = ds, log1, None
        compress_time = time.perf_counter() - t_comp_start

        # Phase 3: DP Kruskal tree/forest selection (budget <= rho_sel)
        t_fit_sel_start = time.perf_counter()
        est_init = estimation.mirror_descent(
            data_c.domain,
            log1_c,
            known_total=dp_total,
            iters=self.md_iters_select,
            marginal_oracle=marginal_oracles.message_passing_stable,
            callback_fn=lambda *_: None,
        )
        fit_time = time.perf_counter() - t_fit_sel_start

        t_sel_start = time.perf_counter()
        pairs = list(itertools.combinations(attrs, 2))
        u_hat = {
            a: np.asarray(est_init.project((a,)).datavector(), dtype=np.float64)
            for a in attrs
        }
        total_hat = max(1e-12, float(est_init.total))
        weights: dict[tuple[str, str], float] = {}
        for a, b in pairs:
            # est_init only contains 1-way factors, so P(a, b) = P(a) P(b) / total exactly.
            xhat = np.outer(u_hat[a], u_hat[b]).ravel() / total_hat
            x = np.asarray(data_c.project((a, b)).datavector(), dtype=np.float64)
            weights[(a, b)] = float(np.linalg.norm(x - xhat, 1))

        uf_parent = {a: a for a in attrs}
        uf_rank = {a: 0 for a in attrs}

        def uf_find(v: str) -> str:
            while uf_parent[v] != v:
                uf_parent[v] = uf_parent[uf_parent[v]]
                v = uf_parent[v]
            return v

        def uf_union(u: str, v: str) -> None:
            ru, rv = uf_find(u), uf_find(v)
            if ru == rv:
                return
            if uf_rank[ru] < uf_rank[rv]:
                ru, rv = rv, ru
            uf_parent[rv] = ru
            if uf_rank[ru] == uf_rank[rv]:
                uf_rank[ru] += 1

        max_edges = max(0, d - 1)
        eps_step = math.sqrt(8.0 * rho_sel / float(max(1, max_edges)))
        selected_edges: list[tuple[str, str]] = []
        n_rejected_per_round: list[int] = []
        sel_admission_time = 0.0

        for step in range(1, max_edges + 1):
            non_cycle = [e for e in pairs if uf_find(e[0]) != uf_find(e[1])]
            if not non_cycle:
                break

            if admission is not None:
                t_adm = time.perf_counter()
                feasible = [e for e in non_cycle if admission.admits(e)]
                sel_admission_time += time.perf_counter() - t_adm
                n_rejected = len(non_cycle) - len(feasible)
            else:
                feasible = non_cycle
                n_rejected = 0
            n_rejected_per_round.append(n_rejected)

            if not feasible:
                break

            cand_scores = {e: weights[e] for e in feasible}
            chosen = exponential_mechanism(
                cand_scores,
                eps_step,
                2.0,
                seed_state.np_rng,
            )
            ledger.record_exponential(f"select_edge_{step}", eps_step, count=1)

            if admission is not None:
                t_adm = time.perf_counter()
                admission.commit(chosen)
                sel_admission_time += time.perf_counter() - t_adm

            uf_union(chosen[0], chosen[1])
            selected_edges.append((chosen[0], chosen[1]))

        admission_time += sel_admission_time
        select_time = max(0.0, (time.perf_counter() - t_sel_start) - sel_admission_time)

        # Phase 4: 2-way Gaussian measurements on selected edges (budget: rho_2 if edges else 0)
        t_meas_start = time.perf_counter()
        log2: list[LinearMeasurement] = []
        if selected_edges:
            sigma_2 = math.sqrt(float(len(selected_edges)) / rho_2)
            for u, v in selected_edges:
                cl = (u, v)
                x = np.asarray(data_c.project(cl).datavector(), dtype=np.float64)
                y = x + seed_state.np_rng.normal(0.0, sigma_2, size=x.size)
                ledger.record_gaussian(
                    f"pair_{u}_{v}", sigma_2, sensitivity=math.sqrt(2.0), count=1
                )
                log2.append(LinearMeasurement(y, cl, stddev=sigma_2))
        measure_time = time.perf_counter() - t_meas_start

        # Phase 5: Final Private-PGM reconstruction (0 privacy cost)
        t_fit_final_start = time.perf_counter()
        est = estimation.mirror_descent(
            data_c.domain,
            log1_c + log2,
            known_total=dp_total,
            iters=self.md_iters_final,
            marginal_oracle=marginal_oracles.message_passing_stable,
            callback_fn=lambda *_: None,
        )
        fit_time += time.perf_counter() - t_fit_final_start

        ledger.assert_within_budget()

        pgm_model = PGMModel(est, original_domain=dom, supports=supports)
        sample_rng = np.random.default_rng(int(seed_state.np_rng.integers(0, 2**63 - 1)))

        def _sample(n: int) -> pd.DataFrame:
            prev_state = np.random.get_state()
            np.random.seed(int(sample_rng.integers(0, 2**32 - 1)))
            try:
                return pgm_model.sample(n, method="sample", rng=sample_rng)
            finally:
                np.random.set_state(prev_state)

        scopes = unary_cliques + selected_edges
        side_assignments = admission.side_assignments() if admission is not None else {}
        first_side = next(iter(side_assignments.values()), {})
        compressed_columns = (
            [col for col, sup in supports.items() if not sup.all()]
            if supports is not None
            else []
        )

        total_time = time.perf_counter() - t_start
        timings = {
            "init": float(init_time),
            "compress": float(compress_time),
            "admission": float(admission_time),
            "select": float(select_time),
            "measure": float(measure_time),
            "fit": float(fit_time),
            "total": float(total_time),
        }

        structure: dict[str, Any] = {
            "scopes": [list(cl) for cl in scopes],
            "edges": [list(e) for e in selected_edges],
            "side": first_side,
            "side_assignments": side_assignments,
            "n_rejected_per_round": n_rejected_per_round,
            "n_rejected_total": int(sum(n_rejected_per_round)),
            "compressed_columns": compressed_columns,
            "dp_total": float(dp_total),
        }

        return FitResult(
            model=pgm_model,
            sample_fn=_sample,
            structure=structure,
            ledger=ledger,
            timings=timings,
        )


class PrivCIMST(MST):
    """Structurally CI-constrained MST synthesizer using SepIndex / MultiSepIndex."""

    name: str = "privci_mst"

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
    ) -> MultiSepIndex:
        validate_constraints(constraints, domain.attrs)
        return MultiSepIndex(domain.attrs, constraints)
