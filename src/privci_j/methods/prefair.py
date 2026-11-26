"""PreFair-G wrapper built on single-pass MST with zCDP ledger accounting."""

from __future__ import annotations

from typing import Iterable, Sequence

from mbi import Domain

from privci_j.admission import MultiSepIndex
from privci_j.constraints import CISpec, validate_constraints
from privci_j.methods.mst import MST


class _PreFairAdmission:
    """Admissibility filter matching PreFair-G: forbid edges from Y to non-Z."""

    def __init__(self, attrs: Iterable[str], constraints: Sequence[CISpec]) -> None:
        self._attrs = tuple(dict.fromkeys(str(a) for a in attrs))
        self._constraints = tuple(constraints)
        validate_constraints(self._constraints, self._attrs)
        self._sep = MultiSepIndex(self._attrs, self._constraints)

    def admits(self, scope: Iterable[str]) -> bool:
        scope_t = tuple(str(v) for v in scope)
        if len(scope_t) <= 1:
            return True
        if len(scope_t) == 2:
            u, v = scope_t
            for c in self._constraints:
                y_set = set(c.Y)
                z_set = set(c.Z)
                if (u in y_set and v not in z_set) or (v in y_set and u not in z_set):
                    return False
            return True
        return self._sep.admits(scope_t)

    def commit(self, scope: Iterable[str]) -> None:
        scope_t = tuple(str(v) for v in scope)
        if not self.admits(scope_t):
            raise ValueError(f"Scope {scope_t!r} violates PreFair-G admissibility.")
        self._sep.commit(scope_t)

    def side_assignments(self) -> dict[str, dict[str, str]]:
        return self._sep.side_assignments()


class PreFairG(MST):
    """PreFair greedy MST baseline with single-pass zCDP accounting and deterministic seeding."""

    name: str = "prefair_g"

    def _build_admission(
        self,
        domain: Domain,
        constraints: Sequence[CISpec],
    ) -> _PreFairAdmission:
        validate_constraints(constraints, domain.attrs)
        return _PreFairAdmission(domain.attrs, constraints)
