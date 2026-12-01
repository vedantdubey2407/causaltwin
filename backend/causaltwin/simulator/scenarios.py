"""Named data-generation scenarios. Ground truth stays here; only the observational
dataset is handed to the inference engine."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from causaltwin.common.spec import ObservationalDataset

from .equations import SimParams
from .graph import Edge, true_edges
from .system import CoolingSystem, OperatingConditions, SimResult, build_spec, observe


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    noise_scale: float = 1.0
    rel_meas_noise: float = 0.02
    missing_rate: float = 0.0
    hide: tuple[str, ...] = ()
    regime_shift: bool = False
    perturb_params: float = 0.0  # ±fraction applied to physics coefficients ("unseen parameters")
    overrides: tuple[tuple[str, float], ...] = ()  # explicit SimParams overrides


SCENARIOS: dict[str, ScenarioConfig] = {
    "clean": ScenarioConfig("clean"),
    "high_noise": ScenarioConfig("high_noise", noise_scale=2.0, rel_meas_noise=0.15),
    "hidden_confounder": ScenarioConfig("hidden_confounder", hide=("load", "motor_current")),
    "regime_shift": ScenarioConfig("regime_shift", regime_shift=True),
    "unseen_params": ScenarioConfig("unseen_params", perturb_params=0.25),
    "missing_data": ScenarioConfig("missing_data", missing_rate=0.10),
    # Damage only above 60 °C / 6 mm/s: a strong threshold nonlinearity inside the operating range.
    "strong_nonlinearity": ScenarioConfig("strong_nonlinearity", overrides=(
        ("degr_base", 0.05), ("degr_temp_knee", 60.0), ("degr_per_temp", 0.02),
        ("degr_vib_knee", 6.0), ("degr_per_vib", 0.03))),
}

_PHYSICS = ("pump_to_flow", "heat_per_load", "cool_per_flow", "cool_per_fan", "heat_per_vib",
            "vib_per_load", "vib_per_dry", "vib_per_degr", "degr_per_temp", "degr_per_vib")


def scenario_params(cfg: ScenarioConfig, seed: int) -> SimParams:
    p = replace(SimParams(), noise_scale=cfg.noise_scale, **dict(cfg.overrides))
    if cfg.perturb_params:
        rng = np.random.default_rng(seed + 777)
        p = replace(p, **{k: getattr(p, k) * (1 + rng.uniform(-cfg.perturb_params, cfg.perturb_params))
                          for k in _PHYSICS})
    return p


def operating_schedule(n_steps: int, seed: int, block: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Production load changes every `block` minutes; ambient follows a daily cycle."""
    rng = np.random.default_rng(seed + 31)
    levels = rng.uniform(50, 96, size=n_steps // block + 1)
    load_mean = np.repeat(levels, block)[:n_steps]
    t = np.arange(n_steps)
    ambient_mean = 32 + 6 * np.sin(2 * np.pi * t / 1440) + rng.uniform(-2, 2)
    return load_mean, ambient_mean


@dataclass
class GroundTruth:
    """Never passed to the inference engine. Used only for evaluation and the dashboard's
    'ground truth' overlay (clearly labelled)."""
    edges: set[Edge]
    result: SimResult
    params: SimParams
    conditions: OperatingConditions
    config: ScenarioConfig
    true_df: pd.DataFrame = field(repr=False, default=None)


def generate(scenario: str | ScenarioConfig = "clean", n_steps: int = 3000, seed: int = 0
             ) -> tuple[ObservationalDataset, GroundTruth]:
    cfg = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    params = scenario_params(cfg, seed)
    load_mean, ambient_mean = operating_schedule(n_steps, seed)
    cond = OperatingConditions(load_mean, ambient_mean, fouling_from=n_steps // 2 if cfg.regime_shift else None)
    res = CoolingSystem(params).simulate(n_steps, cond, seed=seed)
    obs = observe(res, rel_meas_noise=cfg.rel_meas_noise, missing_rate=cfg.missing_rate, hide=cfg.hide, seed=seed)
    meta = {"scenario": cfg.name, "seed": seed, "n_steps": n_steps, "step_seconds": 60,
            "data_origin": "SIMULATED"}
    gt = GroundTruth(true_edges(), res, params, cond, cfg, true_df=res.frame())
    return ObservationalDataset(obs, build_spec(), meta), gt
