"""Unit tests for zCDP PrivacyLedger and budget enforcement (E0.5)."""

from __future__ import annotations

import json
import math

import pytest

from privci_j.ledger import (
    BudgetExceededError,
    PrivacyLedger,
    eps_delta_to_rho,
    rho_to_eps,
)


def test_mechanism_charges_and_collection_views() -> None:
    ledger = PrivacyLedger(rho_budget=5.0)

    e_gauss = ledger.record_gaussian("unary", sigma=2.0, sensitivity=1.0, count=3)
    assert math.isclose(e_gauss.rho_cost, 3.0 * (1.0 ** 2) / (2.0 * 4.0), rel_tol=1e-12)

    e_gauss_sens = ledger.record_gaussian("sens2", sigma=2.0, sensitivity=2.0, count=1)
    assert math.isclose(e_gauss_sens.rho_cost, (2.0 ** 2) / (2.0 * 4.0), rel_tol=1e-12)

    e_gauss_bounded = ledger.record_gaussian(
        "bounded", sigma=2.0, sensitivity=math.sqrt(2.0), count=3
    )
    assert math.isclose(e_gauss_bounded.rho_cost, 3.0 / (2.0 ** 2), rel_tol=1e-12)

    e_exp = ledger.record_exponential("select_edge", eps=0.5, count=4)
    assert math.isclose(e_exp.rho_cost, 4.0 * (0.5 ** 2) / 8.0, rel_tol=1e-12)

    e_pure = ledger.record_pure_dp("privbayes_cpt", eps=1.0, count=1)
    assert math.isclose(e_pure.rho_cost, 0.5, rel_tol=1e-12)

    e_post = ledger.record_post_processing("admission_filter")
    assert e_post.rho_cost == 0.0

    expected_spent = (
        e_gauss.rho_cost
        + e_gauss_sens.rho_cost
        + e_gauss_bounded.rho_cost
        + e_exp.rho_cost
        + e_pure.rho_cost
    )
    assert math.isclose(ledger.spent, expected_spent, rel_tol=1e-12)
    assert math.isclose(ledger.remaining, 5.0 - expected_spent, rel_tol=1e-12)
    assert len(ledger) == 6

    tuples_iter = list(ledger)
    tuples_method = ledger.as_tuples()
    assert tuples_iter == tuples_method
    assert tuples_method == [
        ("unary", e_gauss.rho_cost),
        ("sens2", e_gauss_sens.rho_cost),
        ("bounded", e_gauss_bounded.rho_cost),
        ("select_edge", e_exp.rho_cost),
        ("privbayes_cpt", e_pure.rho_cost),
        ("admission_filter", 0.0),
    ]

    ledger.assert_within_budget()
    payload = ledger.to_dict()
    encoded = json.dumps(payload)
    assert '"entries"' in encoded
    assert len(json.loads(encoded)["entries"]) == 6


def test_budget_exceeded_is_atomic_and_tol_respected() -> None:
    ledger = PrivacyLedger(rho_budget=1.0, tol=1e-12)
    ledger.charge("step1", 0.6)
    with pytest.raises(BudgetExceededError):
        ledger.charge("step2", 0.5)

    # Ledger state must remain unchanged after rejected charge
    assert len(ledger) == 1
    assert math.isclose(ledger.spent, 0.6, rel_tol=1e-12)

    # Tiny floating-point overshoot within tol is permitted
    ledger.charge("step2_fp", 0.4 + 5e-13)
    ledger.assert_within_budget()

    # Beyond tol fails
    with pytest.raises(BudgetExceededError):
        ledger.charge("step3_over", 1e-11)


def test_eps_delta_conversion_and_validation() -> None:
    eps, delta = 1.0, 1e-9
    rho = eps_delta_to_rho(eps, delta)
    assert rho > 0.0
    eps_back = rho_to_eps(rho, delta)
    assert math.isclose(eps_back, eps, rel_tol=1e-5, abs_tol=1e-5)

    ledger = PrivacyLedger.from_eps_delta(eps, delta)
    assert math.isclose(ledger.budget, rho, rel_tol=1e-12)
    assert math.isclose(ledger.tol, 1e-12, rel_tol=0.0, abs_tol=0.0)
    with pytest.raises(AttributeError):
        ledger.tol = 1e-9  # type: ignore[misc]

    with pytest.raises(TypeError):
        ledger.record_gaussian("missing_sens", sigma=1.0)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        PrivacyLedger(-0.1)
    with pytest.raises(ValueError):
        ledger.charge("bad", -1.0)
    with pytest.raises(ValueError):
        ledger.charge("bad_nan", float("nan"))
    with pytest.raises(ValueError):
        ledger.record_gaussian("bad_sig", sigma=0.0, sensitivity=math.sqrt(2.0))
    with pytest.raises(ValueError):
        ledger.record_exponential("bad_eps", eps=-0.1)
