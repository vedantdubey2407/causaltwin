"""Intervention description shared by the true simulator and the estimated SCM."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Kind = Literal["set", "shift", "scale"]


@dataclass(frozen=True)
class Intervention:
    """do() on one variable from step `start` onwards.

    set   : hard intervention, X := value (its structural equation is replaced by a constant,
            which also cuts any feedback into X).
    shift : soft intervention, X := f_X(parents, noise) + value (policy shifted by a constant).
    scale : soft intervention, X := f_X(parents, noise) * (1 + value).
    """
    variable: str
    kind: Kind
    value: float
    start: int = 0

    def apply(self, natural: np.ndarray) -> np.ndarray:
        if self.kind == "set":
            return np.full_like(natural, self.value, dtype=float)
        if self.kind == "shift":
            return natural + self.value
        if self.kind == "scale":
            return natural * (1.0 + self.value)
        raise ValueError(f"unknown intervention kind {self.kind!r}")


@dataclass(frozen=True)
class FailureEstimate:
    p: float
    ci_low: float
    ci_high: float
    n: int


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    phat = k / n
    den = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / den
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / den
    return max(0.0, centre - half), min(1.0, centre + half)
