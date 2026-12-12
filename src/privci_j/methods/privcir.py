"""Constrained-reconstruction PrivCIR wrapper with single-pass zCDP ledger accounting."""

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
)
import numpy as np
import pandas as pd

from privci.ppgm.src import mbi as vendored_mbi
from privci_j.constraints import CISpec, validate_constraints
from privci_j.ledger import PrivacyLedger
from privci_j.methods.aim import exponential_mechanism
from privci_j.methods.base import FitResult, Synthesizer
from privci_j.methods.mst import compress_domain
from privci_j.models import PGMModel, _normalize_domain
from privci_j.seeding import set_global_seed


def _to_vendored_measurements(
    measurements: Sequence[LinearMeasurement],
    compressed_domain: Domain,
    supports: dict[str, np.ndarray] | None,
) -> list[vendored_mbi.LinearMeasurement]:
    """Convert mbi 1.0.0 LinearMeasurements to vendored privci.ppgm.src.mbi equivalents."""
    out: list[vendored_mbi.LinearMeasurement] = []
    for m in measurements:
        y = np.asarray(m.noisy_measurement, dtype=np.float64)
        cl = tuple(str(a) for a in m.clique)
        stddev = float(m.stddev)
        if m.query == Factor.datavector or supports is None or len(cl) != 1:
            out.append(vendored_mbi.LinearMeasurement(y, cl, stddev))
            continue

        sup = supports[cl[0]]
        if sup.all():
            out.append(vendored_mbi.LinearMeasurement(y, cl, stddev))
            continue

        k_tail = int(np.sum(~sup))
        denom = math.sqrt(float(k_tail))
        I2 = np.ones(int(compressed_domain[cl[0]]), dtype=np.float64)
        I2[-1] = 1.0 / denom
        w_jax = jnp.asarray(I2)
        query = (lambda weights: lambda mu: mu * weights)(w_jax)
        out.append(vendored_mbi.LinearMeasurement(y, cl, stddev, query=query))
    return out


class PrivCIR(Synthesizer):
    """CI-regularized MST reconstruction (PrivCIR) under single-pass zCDP accounting.

    Uses the legacy vendored ``proximal_mirror_descent`` solver as zero-cost
    post-processing on top of single-pass MST Gaussian measurements
    (rho/3 unary + rho/3 selection + rho/3 pairwise <= rho), avoiding the
    5*rho/3 double-measurement bug in legacy ``src/privci/privcir.py``.
    """

    name: str = "privcir"
    variant: str = "soft"

    def __init__(
        self,
        *,
        budget_split: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        compress_domain: bool = True,
        threshold_std: float = 3.0,
        md_iters_select: int = 2500,
        pmd_iters: int = 3000,
        cmi_ratio: float = 0.1,
        degree: int = 250,
        lambda_max: float = 1.0,
        reg_method: str = "CMI",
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
        if pmd_iters < 1:
            raise ValueError(f"pmd_iters must be >= 1, got {pmd_iters!r}.")
        if not math.isfinite(cmi_ratio) or cmi_ratio < 0.0:
            raise ValueError(f"cmi_ratio must be finite and >= 0, got {cmi_ratio!r}.")
        if degree < 1:
            raise ValueError(f"degree must be >= 1, got {degree!r}.")
        if not math.isfinite(lambda_max) or lambda_max < 0.0:
            raise ValueError(f"lambda_max must be finite and >= 0, got {lambda_max!r}.")
        if reg_method not in ("CMI", "TVD", "MI", "HLD"):
            raise ValueError(
                f"reg_method must be one of {{'CMI', 'TVD', 'MI', 'HLD'}}, got {reg_method!r}."
            )

        self.budget_split = weights
        self.compress_domain = bool(compress_domain)
        self.threshold_std = float(threshold_std)
        self.md_iters_select = int(md_iters_select)
        self.pmd_iters = int(pmd_iters)
        self.cmi_ratio = float(cmi_ratio)
        self.degree = int(degree)
        self.lambda_max = float(lambda_max)
        self.reg_method = str(reg_method)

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

        constraints_list = list(constraints)
        validate_constraints(constraints_list, attrs)
        if len(constraints_list) > 1:
            raise ValueError(
                f"PrivCIR supports at most 1 CI constraint, got {len(constraints_list)}."
            )
        if len(constraints_list) == 1:
            c0 = constraints_list[0]
            if len(c0.X) != 1 or len(c0.Y) != 1:
                raise ValueError(
                    f"PrivCIR requires singleton X and Y endpoints, got X={c0.X}, Y={c0.Y}."
                )

        seed_state = set_global_seed(seed)
        ledger = PrivacyLedger(rho_budget)

        rho_safe = rho_budget * (1.0 - 1e-12)
        rho_1 = rho_safe * self.budget_split[0]
        rho_sel = rho_safe * self.budget_split[1]
        rho_2 = rho_safe * self.budget_split[2]

        # Phase 1: 1-way Gaussian measurements (budget: rho_1, bounded DP delta_2 = sqrt(2))
        t_init_start = time.perf_counter()
        d = len(attrs)
        unary_cliques = [(col,) for col in attrs]
        sigma_1 = math.sqrt(float(d) / rho_1)
        log1: list[LinearMeasurement] = []
        for cl in unary_cliques:
            x = np.asarray(ds.project(cl).datavector(), dtype=np.float64)
            y = x + seed_state.np_rng.normal(0.0, sigma_1, size=x.size)
            ledger.record_gaussian(
                f"unary_{cl[0]}", sigma_1, sensitivity=math.sqrt(2.0), count=1
            )
            log1.append(LinearMeasurement(y, cl, stddev=sigma_1))

        dp_total = max(1.0, float(estimation.minimum_variance_unbiased_total(log1)))
        init_time = time.perf_counter() - t_init_start

        # Phase 2: Optional unary domain compression (0 DP cost)
        t_comp_start = time.perf_counter()
        if self.compress_domain:
            data_c, log1_c, supports = compress_domain(
                ds, log1, threshold_std=self.threshold_std
            )
            ledger.record_post_processing("compress_domain")
        else:
            data_c, log1_c, supports = ds, log1, None
        compress_time = time.perf_counter() - t_comp_start

        # Phase 3: Unconstrained DP Kruskal tree selection (budget: <= rho_sel)
        t_fit_sel_start = time.perf_counter()
        est_init = estimation.mirror_descent(
            data_c.domain,
            log1_c,
            known_total=dp_total,
            iters=self.md_iters_select,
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
        for step in range(1, max_edges + 1):
            non_cycle = [e for e in pairs if uf_find(e[0]) != uf_find(e[1])]
            if not non_cycle:
                break
            chosen = exponential_mechanism(
                {e: weights[e] for e in non_cycle},
                eps_step,
                2.0,
                seed_state.np_rng,
            )
            ledger.record_exponential(f"select_edge_{step}", eps_step, count=1)
            uf_union(chosen[0], chosen[1])
            selected_edges.append((chosen[0], chosen[1]))
        select_time = time.perf_counter() - t_sel_start

        # Phase 4: 2-way Gaussian measurements on selected edges (budget: rho_2)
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

        # Phase 5: CI-regularized proximal mirror descent (0 DP cost post-processing)
        collapsed_constraint_cols: list[str] = []
        constraint_dict: dict[str, Any] | None = None
        if len(constraints_list) == 1:
            c0 = constraints_list[0]
            collapsed_constraint_cols = [
                col for col in c0.all_attrs() if int(data_c.domain[col]) <= 1
            ]
            # Guard against domain compression collapsing X or Y to cardinality 1
            if int(data_c.domain[c0.X[0]]) > 1 and int(data_c.domain[c0.Y[0]]) > 1:
                active_z = [z for z in c0.Z if int(data_c.domain[z]) > 1]
                constraint_dict = {
                    "protected": c0.X[0],
                    "target": c0.Y[0],
                    "admissibles": active_z,
                }

        t_pmd_start = time.perf_counter()
        v_dom = vendored_mbi.Domain(
            list(data_c.domain.attrs),
            [int(data_c.domain[a]) for a in data_c.domain.attrs],
        )
        v_meas = _to_vendored_measurements(
            log1_c + log2,
            data_c.domain,
            supports,
        )
        est, pmd_logs = vendored_mbi.estimation.proximal_mirror_descent(
            v_dom,
            v_meas,
            known_total=dp_total,
            iters=self.pmd_iters,
            cmi_ratio=self.cmi_ratio,
            degree=self.degree,
            lambda_max=self.lambda_max,
            constraint=constraint_dict,
            reg_method=self.reg_method,
            tv_method="L1",
        )
        ledger.record_post_processing("privcir_pmd")
        fit_time += time.perf_counter() - t_pmd_start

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
        compressed_columns = (
            [col for col, sup in supports.items() if not sup.all()]
            if supports is not None
            else []
        )
        total_time = time.perf_counter() - t_start
        timings = {
            "init": float(init_time),
            "compress": float(compress_time),
            "admission": 0.0,
            "select": float(select_time),
            "measure": float(measure_time),
            "fit": float(fit_time),
            "total": float(total_time),
        }
        structure: dict[str, Any] = {
            "variant": "soft",
            "enforcement": "soft",
            "scopes": [list(cl) for cl in scopes],
            "edges": [list(e) for e in selected_edges],
            "side": {},
            "side_assignments": {},
            "n_rejected_per_round": [],
            "n_rejected_total": 0,
            "compressed_columns": compressed_columns,
            "collapsed_constraint_cols": collapsed_constraint_cols,
            "dp_total": float(dp_total),
            "pmd_iters": self.pmd_iters,
            "cmi_ratio": self.cmi_ratio,
            "degree": self.degree,
            "lambda_max": self.lambda_max,
            "reg_method": self.reg_method,
            "pmd_loss_marg": float(pmd_logs[0]),
            "pmd_loss_reg": float(pmd_logs[1]),
            "pmd_grad_norm": float(pmd_logs[2]),
            "pmd_lambda": float(pmd_logs[3]),
        }

        return FitResult(
            model=pgm_model,
            sample_fn=_sample,
            structure=structure,
            ledger=ledger,
            timings=timings,
        )
