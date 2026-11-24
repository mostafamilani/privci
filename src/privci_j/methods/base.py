"""Common synthesizer interface and FitResult container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from mbi import Dataset, Domain
import pandas as pd

from privci_j.constraints import CISpec
from privci_j.ledger import PrivacyLedger
from privci_j.models import ProbModel


@dataclass
class FitResult:
    """Standardized output returned by every synthesizer."""

    model: ProbModel | None
    sample_fn: Callable[[int], pd.DataFrame]
    structure: dict[str, Any]
    ledger: PrivacyLedger
    timings: dict[str, float] = field(default_factory=dict)

    def sample(self, n: int) -> pd.DataFrame:
        """Draw n synthetic records in the original encoded domain."""
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}.")
        return self.sample_fn(int(n))


class Synthesizer(ABC):
    """Abstract base class for all PrivCI journal synthesizers and baselines."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        data: Dataset,
        domain: Domain,
        constraints: Sequence[CISpec],
        rho: float,
        seed: int,
    ) -> FitResult:
        """Fit a private (or repaired) synthesizer on `data` within zCDP budget `rho`."""
        raise NotImplementedError
