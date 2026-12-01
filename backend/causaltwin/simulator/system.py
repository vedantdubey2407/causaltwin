"""Ground-truth cooling system: runs the structural equations, executes REAL interventions.

Noise is pre-drawn for every (run, step, variable) from the seed, so an intervened run and
its un-intervened twin share identical disturbances (common random numbers). This makes
before/after comparisons low-variance and guarantees that non-descendants of an
intervened variable are bit-for-bit unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from causaltwin.common.interventions import FailureEstimate, Intervention, wilson_interval
from causaltwin.common.spec import ActionableInfo, Episode, SystemSpec, TripRule, VariableInfo

from .equations import NODES, VAR_NAMES, Ctx, SimParams

INDEX = {n: i for i, n in enumerate(VAR_NAMES)}


@dataclass
class OperatingConditions:
    """Exogenous operating point. Scalars or per-step arrays."""
    load_mean: float | np.ndarray = 65.0
    ambient_mean: float | np.ndarray = 30.0
    fouling_from: int | None = None  # step at which coolant-line fouling starts (regime 2)

    def at(self, t: int) -> tuple[float, float]:
        lm = self.load_mean[t] if np.ndim(self.load_mean) else self.load_mean
        am = self.ambient_mean[t] if np.ndim(self.ambient_mean) else self.ambient_mean
        return float(lm), float(am)


# Normal operating point (used for burn-in before a risk episode).
NORMAL_CONDITIONS = OperatingConditions(load_mean=65.0, ambient_mean=30.0)
# Upcoming risk episode used for intervention experiments: heavy production on a hot afternoon.
RISK_CONDITIONS = OperatingConditions(load_mean=92.0, ambient_mean=38.0)
# The same episode in the engine-facing vocabulary (levels of observed variables).
RISK_EPISODE = Episode(pre={"load": 65.0, "ambient_temp": 30.0}, during={"load": 92.0, "ambient_temp": 38.0})


def conditions(levels: dict[str, float]) -> OperatingConditions:
    return OperatingConditions(load_mean=levels.get("load", 65.0), ambient_mean=levels.get("ambient_temp", 30.0))


def build_spec() -> SystemSpec:
    """Operator-level knowledge handed to the inference engine (no causal structure)."""
    variables = tuple(VariableInfo(n.name, n.unit, n.kind, n.why.split(";")[0]) for n in NODES)
    actionable = (
        ActionableInfo("pump_speed", 0, 100, cost_per_unit=1.0, step=5),   # energy + pump wear
        ActionableInfo("fan_speed", 20, 100, cost_per_unit=0.5, step=5),   # fan energy
        ActionableInfo("lube_rate", 0, 100, cost_per_unit=0.3, step=5),    # lubricant consumption
        ActionableInfo("load", 10, 100, cost_per_unit=5.0, step=2),        # lost production
    )
    trips = (TripRule("temperature", 80.0), TripRule("degradation", 0.5), TripRule("vibration", 12.5))
    return SystemSpec(variables, actionable, trips, step_seconds=60, horizon_steps=120)


@dataclass
class SimResult:
    states: np.ndarray            # (n_runs, n_steps, n_vars) true values
    fouled: np.ndarray            # (n_steps,) bool regime indicator
    names: list[str] = field(default_factory=lambda: list(VAR_NAMES))

    def frame(self, run: int = 0) -> pd.DataFrame:
        return pd.DataFrame(self.states[run], columns=self.names)


class CoolingSystem:
    def __init__(self, params: SimParams | None = None):
        self.params = params or SimParams()

    def simulate(self, n_steps: int, conditions: OperatingConditions | None = None,
                 interventions: Sequence[Intervention] = (), n_runs: int = 1, seed: int = 0,
                 track: dict[str, set] | None = None) -> SimResult:
        cond = conditions or OperatingConditions()
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((n_runs, n_steps, len(VAR_NAMES)))
        buf = np.empty((n_runs, n_steps, len(VAR_NAMES)))
        lm0, am0 = cond.at(0)
        for n in NODES:
            buf[:, 0, INDEX[n.name]] = n.init
        buf[:, 0, INDEX["load"]] = lm0
        buf[:, 0, INDEX["ambient_temp"]] = am0
        by_var: dict[str, list[Intervention]] = {}
        for iv in interventions:
            if iv.variable not in INDEX:
                raise ValueError(f"unknown variable {iv.variable!r}")
            by_var.setdefault(iv.variable, []).append(iv)
        latent = {v: buf[:, :, INDEX[v]].copy() for v, ivs in by_var.items()
                  if any(i.kind != "set" for i in ivs)}
        fouled_t = np.zeros(n_steps, dtype=bool)
        if cond.fouling_from is not None:
            fouled_t[cond.fouling_from:] = True
        for t in range(1, n_steps):
            lm, am = cond.at(t)
            fouled = np.full(n_runs, fouled_t[t])
            for node in NODES:
                tracker = None if track is None else track.setdefault(node.name, set())
                ctx = Ctx(buf, INDEX, t, noise, self.params, fouled, lm, am, tracker, latent)
                ctx.node = node.name
                val = node.fn(ctx)
                if node.name in latent:
                    latent[node.name][:, t] = val
                for iv in by_var.get(node.name, ()):
                    if t >= iv.start:
                        val = iv.apply(val)
                buf[:, t, INDEX[node.name]] = np.clip(val, *node.bounds)
        return SimResult(buf, fouled_t)

    def failure_probability(self, spec: SystemSpec, conditions: OperatingConditions,
                            interventions: Sequence[Intervention] = (), n_runs: int = 400,
                            burn_in: int = 300, horizon: int | None = None, seed: int = 0,
                            pre_conditions: OperatingConditions | None = None,
                            ) -> tuple[FailureEstimate, SimResult]:
        """TRUE P(failure within horizon | do(interventions)) by Monte Carlo.

        Pre-emptive setting: the unit runs under `pre_conditions` (normal operation) for
        `burn_in` steps; then the episode `conditions` (e.g. heavy load on a hot day) begins
        and the interventions are applied at that same step (their own `start` is overridden).
        A trip at any step of the horizon counts as failure.
        """
        horizon = horizon or spec.horizon_steps
        pre = pre_conditions or NORMAL_CONDITIONS
        steps = burn_in + horizon
        lm = np.array([pre.at(t)[0] if t < burn_in else conditions.at(t - burn_in)[0] for t in range(steps)])
        am = np.array([pre.at(t)[1] if t < burn_in else conditions.at(t - burn_in)[1] for t in range(steps)])
        fouling = 0 if conditions.fouling_from is not None else None
        ivs = [Intervention(i.variable, i.kind, i.value, start=burn_in) for i in interventions]
        res = self.simulate(steps, OperatingConditions(lm, am, fouling), ivs, n_runs=n_runs, seed=seed)
        window = res.states[:, burn_in:, :]
        frame = {n: window[:, :, INDEX[n]] for n in VAR_NAMES}
        failed = spec.tripped(frame).any(axis=1)
        k = int(failed.sum())
        lo, hi = wilson_interval(k, n_runs)
        return FailureEstimate(k / n_runs, lo, hi, n_runs), res


def observe(result: SimResult, run: int = 0, rel_meas_noise: float = 0.02, missing_rate: float = 0.0,
            hide: Sequence[str] = (), seed: int = 0) -> pd.DataFrame:
    """Turn true states into what sensors report: measurement noise, dropouts, hidden variables."""
    rng = np.random.default_rng(seed + 10_007)
    df = result.frame(run)
    sd = df.std(ddof=0).replace(0, 1.0)
    df = df + rng.standard_normal(df.shape) * (rel_meas_noise * sd.values)
    if missing_rate > 0:
        mask = rng.random(df.shape) < missing_rate
        df = df.mask(mask)
    return df.drop(columns=list(hide))
