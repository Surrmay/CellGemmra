"""Predictor protocol and core condition/score types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

GeneScores = dict[str, float]


@dataclass(frozen=True)
class Condition:
    """Evaluation condition for a held-out vaccine (and optional proxy/context)."""

    condition_id: str
    vaccine_id: str
    vaccine_type: str = ""
    platform_class: str = ""
    adjuvant: bool = False
    gene_universe: tuple[str, ...] = ()
    baseline_context: str = "cohort_prevax"
    baseline_expression: dict[str, float] = field(default_factory=dict)
    proxy_id: str | None = None
    proxy_tier: str | None = None
    cytokines: tuple[str, ...] = ()


@runtime_checkable
class Predictor(Protocol):
    """Protocol implemented by all CPU baselines and cached CellGemma predictors."""

    name: str

    def predict(self, condition: Condition) -> GeneScores:
        """Return a score per gene: positive = predicted up, negative = predicted down."""
        ...
