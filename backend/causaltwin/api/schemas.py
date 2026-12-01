"""Request schemas (Pydantic v2). Responses are plain JSON documented in the OpenAPI page (/docs)."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ScenarioName = Literal["clean", "high_noise", "hidden_confounder", "regime_shift", "unseen_params", "missing_data",
                       "strong_nonlinearity"]


class GenerateRequest(BaseModel):
    scenario: ScenarioName = "clean"
    n_steps: int = Field(10000, ge=2000, le=30000, description="Minutes of history to simulate")
    seed: int = Field(0, ge=0, le=10_000_000)


class EpisodeIn(BaseModel):
    """Forecast operating episode; actions start when it starts."""
    load: float = Field(92.0, ge=10, le=100, description="Forecast production load during the episode (%)")
    ambient_temp: float = Field(38.0, ge=-10, le=55, description="Forecast ambient temperature (°C)")
    normal_load: float = Field(65.0, ge=10, le=100)
    normal_ambient_temp: float = Field(30.0, ge=-10, le=55)
    horizon: int = Field(120, ge=30, le=480, description="Minutes")


class DiscoverRequest(BaseModel):
    dataset_id: str | None = None
    method: Literal["pcmci+", "granger"] = "pcmci+"
    tau_max: int = Field(2, ge=1, le=5)
    alpha: float = Field(0.01, gt=0, lt=0.2)
    adaptive: bool = Field(False, description="If a regime change is detected, learn only from data after it")


class EffectCheckRequest(BaseModel):
    dataset_id: str | None = None
    treatment: str = "pump_speed"
    outcome: str = "temperature"
    horizon: int = Field(10, ge=1, le=120)


class Action(BaseModel):
    variable: str
    kind: Literal["set", "shift", "scale"] = "shift"
    value: float

    @field_validator("value")
    @classmethod
    def finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("value must be finite")
        return v


class SimulateRequest(BaseModel):
    dataset_id: str | None = None
    actions: list[Action] = Field(default_factory=list, max_length=4)
    episode: EpisodeIn = Field(default_factory=EpisodeIn)
    n_runs: int = Field(300, ge=50, le=2000)
    seed: int = Field(1, ge=0)
    uncertainty: bool = Field(True, description="Bootstrap refits + history calibration")
    verify_in_simulator: bool = Field(False, description="Also run the action in the GROUND-TRUTH simulator")


class RecommendRequest(BaseModel):
    dataset_id: str | None = None
    target: float = Field(0.2, gt=0, lt=1, description="Maximum acceptable failure probability")
    max_actions: int = Field(2, ge=1, le=3)
    knobs: list[str] | None = None
    quantile: float = Field(0.9, ge=0.5, le=0.99)
    history_check: bool = True
    episode: EpisodeIn = Field(default_factory=EpisodeIn)
    verify_in_simulator: bool = False


class CompareRequest(BaseModel):
    dataset_id: str | None = None
    target: float = Field(0.2, gt=0, lt=1)
    episode: EpisodeIn = Field(default_factory=EpisodeIn)
    n_runs_true: int = Field(400, ge=100, le=2000)


class EvaluationRunRequest(BaseModel):
    scenario: ScenarioName = "clean"
    seed: int = Field(0, ge=0)
