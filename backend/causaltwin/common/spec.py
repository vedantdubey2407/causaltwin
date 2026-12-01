"""Data contract shared by the simulator (A) and the inference engine (B).

A SystemSpec contains only what a plant operator would know: variable names,
units, which knobs can be turned, their limits and costs, and the protection
trip limits. It deliberately contains NO causal edges and NO equations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

VarKind = Literal["exogenous", "actionable", "sensor"]


@dataclass(frozen=True)
class VariableInfo:
    name: str
    unit: str
    kind: VarKind
    description: str


@dataclass(frozen=True)
class ActionableInfo:
    """An operator knob. Cost is per unit of absolute change from its current value."""
    name: str
    lower: float
    upper: float
    cost_per_unit: float
    step: float  # grid resolution for the optimizer


@dataclass(frozen=True)
class TripRule:
    """Failure = variable crosses `limit` (direction 'above') at any step of the horizon."""
    variable: str
    limit: float
    direction: Literal["above", "below"] = "above"


@dataclass(frozen=True)
class SystemSpec:
    variables: tuple[VariableInfo, ...]
    actionable: tuple[ActionableInfo, ...]
    trip_rules: tuple[TripRule, ...]
    step_seconds: int = 60
    horizon_steps: int = 120

    @property
    def names(self) -> list[str]:
        return [v.name for v in self.variables]

    def actionable_names(self) -> list[str]:
        return [a.name for a in self.actionable]

    def tripped(self, frame: pd.DataFrame | dict[str, np.ndarray]) -> np.ndarray:
        """Boolean array: did any trip rule fire at each row/element?"""
        out = None
        for r in self.trip_rules:
            x = np.asarray(frame[r.variable], dtype=float)
            hit = x > r.limit if r.direction == "above" else x < r.limit
            hit = np.where(np.isnan(x), False, hit)
            out = hit if out is None else (out | hit)
        return out


@dataclass(frozen=True)
class Episode:
    """An operating episode both systems can be asked about: exogenous levels (e.g. forecast load and
    ambient temperature) before and during the episode. Interventions start when the episode starts."""
    pre: dict[str, float]
    during: dict[str, float]
    burn_in: int = 300
    horizon: int = 120


@dataclass
class ObservationalDataset:
    """Everything the inference engine is allowed to see."""
    df: pd.DataFrame  # rows = time steps, columns = observed variables (may contain NaN)
    spec: SystemSpec
    meta: dict = field(default_factory=dict)  # seed, scenario name, sampling info; never ground truth
