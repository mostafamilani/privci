"""Privacy budget accounting under zCDP enforcing total spend <= rho."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterator

from privci.ppgm.mechanisms.cdp2adp import cdp_eps, cdp_rho


class BudgetExceededError(RuntimeError):
    """Raised when an operation would push total zCDP spend past rho_budget."""


def eps_delta_to_rho(eps: float, delta: float) -> float:
    """Convert (epsilon, delta)-DP parameters to zCDP parameter rho."""
    if not math.isfinite(eps) or eps < 0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}.")
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta!r}.")
    return float(cdp_rho(float(eps), float(delta)))


def rho_to_eps(rho: float, delta: float) -> float:
    """Convert zCDP parameter rho and delta to epsilon."""
    if not math.isfinite(rho) or rho < 0:
        raise ValueError(f"rho must be finite and >= 0, got {rho!r}.")
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta!r}.")
    return float(cdp_eps(float(rho), float(delta)))


@dataclass(frozen=True)
class LedgerEntry:
    """Single privacy accounting entry."""

    operation: str
    rho_cost: float
    mechanism: str = "custom"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "rho_cost": float(self.rho_cost),
            "mechanism": self.mechanism,
            "params": dict(self.params),
        }


class PrivacyLedger:
    """Track zCDP spend across steps and enforce total spend <= rho_budget."""

    def __init__(self, rho_budget: float, *, tol: float = 1e-12) -> None:
        if not math.isfinite(rho_budget) or rho_budget < 0.0:
            raise ValueError(f"rho_budget must be finite and >= 0, got {rho_budget!r}.")
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {tol!r}.")
        self._budget: float = float(rho_budget)
        self._tol: float = float(tol)
        self._spent: float = 0.0
        self._entries: list[LedgerEntry] = []

    @classmethod
    def from_eps_delta(
        cls, eps: float, delta: float, *, tol: float = 1e-12
    ) -> "PrivacyLedger":
        """Construct a ledger whose budget is cdp_rho(eps, delta)."""
        return cls(eps_delta_to_rho(eps, delta), tol=tol)

    @property
    def budget(self) -> float:
        return self._budget

    @property
    def spent(self) -> float:
        return self._spent

    @property
    def remaining(self) -> float:
        return max(0.0, self._budget - self._spent)

    @property
    def tol(self) -> float:
        return self._tol

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[tuple[str, float]]:
        for entry in self._entries:
            yield (entry.operation, entry.rho_cost)

    def as_tuples(self) -> list[tuple[str, float]]:
        """Return [(operation, rho_cost), ...] view of recorded entries."""
        return list(self)

    def charge(
        self,
        operation: str,
        rho_cost: float,
        *,
        mechanism: str = "custom",
        params: dict[str, Any] | None = None,
    ) -> LedgerEntry:
        """Charge rho_cost for a private operation, failing if budget is exceeded."""
        if not operation or not str(operation).strip():
            raise ValueError("operation must be a non-empty string.")
        if not math.isfinite(rho_cost) or rho_cost < 0.0:
            raise ValueError(f"rho_cost must be finite and >= 0, got {rho_cost!r}.")

        rho_val = float(rho_cost)
        projected = self._spent + rho_val
        if projected > self._budget + self._tol:
            raise BudgetExceededError(
                f"Privacy budget exceeded on '{operation}': "
                f"spent ({self._spent:.12g}) + charge ({rho_val:.12g}) = {projected:.12g} "
                f"> budget ({self._budget:.12g}) + tol ({self._tol:.3g})."
            )

        entry = LedgerEntry(
            operation=str(operation),
            rho_cost=rho_val,
            mechanism=str(mechanism),
            params=dict(params) if params is not None else {},
        )
        self._entries.append(entry)
        self._spent = projected
        return entry

    def record_gaussian(
        self,
        operation: str,
        sigma: float,
        *,
        sensitivity: float,
        count: int = 1,
    ) -> LedgerEntry:
        """Charge Gaussian mechanism: count * sensitivity^2 / (2 * sigma^2)."""
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(f"sigma must be finite and > 0, got {sigma!r}.")
        if not math.isfinite(sensitivity) or sensitivity < 0.0:
            raise ValueError(f"sensitivity must be finite and >= 0, got {sensitivity!r}.")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}.")

        rho_cost = float(count) * (float(sensitivity) ** 2) / (2.0 * float(sigma) ** 2)
        return self.charge(
            operation,
            rho_cost,
            mechanism="gaussian",
            params={
                "sigma": float(sigma),
                "sensitivity": float(sensitivity),
                "count": count,
            },
        )

    def record_exponential(
        self,
        operation: str,
        eps: float,
        *,
        count: int = 1,
    ) -> LedgerEntry:
        """Charge Exponential mechanism: count * eps^2 / 8."""
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"eps must be finite and >= 0, got {eps!r}.")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}.")

        rho_cost = float(count) * (float(eps) ** 2) / 8.0
        return self.charge(
            operation,
            rho_cost,
            mechanism="exponential",
            params={"eps": float(eps), "count": count},
        )

    def record_pure_dp(
        self,
        operation: str,
        eps: float,
        *,
        count: int = 1,
    ) -> LedgerEntry:
        """Charge pure eps-DP step via zCDP bound: count * eps^2 / 2."""
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"eps must be finite and >= 0, got {eps!r}.")
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}.")

        rho_cost = float(count) * (float(eps) ** 2) / 2.0
        return self.charge(
            operation,
            rho_cost,
            mechanism="pure_dp",
            params={"eps": float(eps), "count": count},
        )

    def record_post_processing(self, operation: str) -> LedgerEntry:
        """Record a zero-cost post-processing or public-structure step."""
        return self.charge(operation, 0.0, mechanism="post_processing", params={})

    def assert_within_budget(self) -> None:
        """Verify summed entries do not exceed budget + tol."""
        total = sum(e.rho_cost for e in self._entries)
        if total > self._budget + self._tol:
            raise BudgetExceededError(
                f"Total ledger spend ({total:.12g}) exceeds budget ({self._budget:.12g})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize ledger summary and entries to a JSON-compatible dictionary."""
        return {
            "budget": self._budget,
            "spent": self._spent,
            "remaining": self.remaining,
            "tol": self._tol,
            "entries": [e.to_dict() for e in self._entries],
        }
