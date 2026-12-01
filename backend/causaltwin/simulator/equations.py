"""Ground-truth structural equations of a simulated industrial cooling / rotating-machine unit.

Time step = 1 minute. Every node declares its parents as (variable, lag). The true
causal graph is DERIVED from these declarations (see graph.py), and a test verifies
that each equation reads exactly its declared parents, so graph and equations
cannot drift apart.

Deliberate traps for correlation-based reasoning:
  * load is a CONFOUNDER: it drives both temperature (heat) and vibration (mechanical stress).
  * fan_speed is under a CLOSED-LOOP controller that raises it when the machine is hot,
    so in observational data high fan speed co-occurs with high risk, although raising
    the fan truly cools the machine.
  * acoustic_emission and oil_temp are SYMPTOM sensors (effects of degradation/temperature):
    strongly predictive of failure, causally inert.
  * humidity is an irrelevant exogenous sensor (false-positive check).
  * REGIME SHIFT: coolant-line fouling reduces how much flow the pump delivers, weakening
    the pump -> coolant_flow edge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class SimParams:
    # exogenous processes
    ambient_ar: float = 0.98
    ambient_sd: float = 0.3
    humidity_mean: float = 55.0
    load_ar: float = 0.95
    load_sd: float = 2.0
    # operator policies (observational regime)
    pump_mean: float = 60.0
    pump_ar: float = 0.9
    pump_sd: float = 3.0
    lube_mean: float = 50.0
    lube_ar: float = 0.9
    lube_sd: float = 4.0
    fan_base: float = 50.0
    fan_gain: float = 3.0       # % per °C above setpoint
    fan_setpoint: float = 60.0
    fan_sd: float = 3.0
    # hydraulics
    pump_to_flow: float = 0.8   # L/min per % pump speed (affinity law: flow ∝ speed)
    fouling_efficiency: float = 0.45
    flow_sd: float = 1.0
    # thermal
    temp_relax: float = 0.2
    heat_per_load: float = 0.6
    heat_load_curv: float = 0.5
    cool_per_flow: float = 0.35
    cool_per_fan: float = 0.10
    heat_per_vib: float = 0.30
    temp_sd: float = 0.4
    # mechanical
    vib_relax: float = 0.3
    vib_per_load: float = 0.05
    vib_per_dry: float = 0.04   # per % lubrication below 100
    vib_per_degr: float = 6.0
    vib_sd: float = 0.25
    # degradation
    degr_relax: float = 0.05
    degr_base: float = 0.04
    # Knees sit below the normal operating range, so damage accrues at any operating temperature
    # and vibration and grows with them (mild nonlinearity). The `strong_nonlinearity` scenario
    # moves the knees into the operating range to test the linear CI test's limits.
    degr_temp_knee: float = 30.0
    degr_per_temp: float = 0.006
    degr_vib_knee: float = 3.0
    degr_per_vib: float = 0.017
    degr_sd: float = 0.01
    # sensor noise
    noise_scale: float = 1.0    # multiplies every process-noise sd (high-noise scenario)


class Ctx:
    """Read access to the simulation buffer for one time step (vectorised over runs)."""

    def __init__(self, buf: np.ndarray, index: dict[str, int], t: int, noise: np.ndarray,
                 p: SimParams, fouled: np.ndarray, load_mean: float, ambient_mean: float,
                 track: set | None = None, latent: dict[str, np.ndarray] | None = None):
        self._buf, self._index, self.t = buf, index, t
        self._latent = latent or {}
        self._noise = noise
        self.p, self.fouled = p, fouled
        self.load_mean, self.ambient_mean = load_mean, ambient_mean
        self._track = track
        self.node: str = ""

    def x(self, name: str, lag: int) -> np.ndarray:
        if self._track is not None:
            self._track.add((name, lag))
        if name == self.node and name in self._latent:
            # A soft (shift/scale) intervention perturbs what the rest of the system sees,
            # while the variable's own dynamics evolve on its natural value; otherwise a
            # constant shift on an AR(1) policy would compound to shift / (1 - ar).
            return self._latent[name][:, self.t - lag]
        return self._buf[:, self.t - lag, self._index[name]]

    def e(self, sd: float) -> np.ndarray:
        """Process noise for the current node, pre-drawn (common random numbers)."""
        return sd * self.p.noise_scale * self._noise[:, self.t, self._index[self.node]]


relu = lambda z: np.maximum(z, 0.0)  # noqa: E731


@dataclass(frozen=True)
class Node:
    name: str
    unit: str
    kind: str                      # exogenous | actionable | sensor
    parents: tuple[tuple[str, int], ...]
    fn: Callable[[Ctx], np.ndarray]
    init: float                    # nominal initial value
    bounds: tuple[float, float]
    why: str                       # physical justification


def _ambient(c: Ctx):
    p = c.p
    return c.ambient_mean + p.ambient_ar * (c.x("ambient_temp", 1) - c.ambient_mean) + c.e(p.ambient_sd)


def _humidity(c: Ctx):
    return c.p.humidity_mean + 0.97 * (c.x("humidity", 1) - c.p.humidity_mean) + c.e(1.0)


def _load(c: Ctx):
    p = c.p
    v = c.load_mean + p.load_ar * (c.x("load", 1) - c.load_mean) + c.e(p.load_sd)
    return np.clip(v, 10, 100)


def _current(c: Ctx):
    return 4.0 + 0.22 * c.x("load", 0) + c.e(0.5)


def _pump(c: Ctx):
    p = c.p
    return np.clip(p.pump_mean + p.pump_ar * (c.x("pump_speed", 1) - p.pump_mean) + c.e(p.pump_sd), 0, 100)


def _lube(c: Ctx):
    p = c.p
    return np.clip(p.lube_mean + p.lube_ar * (c.x("lube_rate", 1) - p.lube_mean) + c.e(p.lube_sd), 0, 100)


def _flow(c: Ctx):
    p = c.p
    eff = np.where(c.fouled, p.fouling_efficiency, 1.0)
    return np.clip(eff * p.pump_to_flow * c.x("pump_speed", 0) + c.e(p.flow_sd), 0, None)


def _pressure(c: Ctx):
    return 1.0 + 0.04 * c.x("coolant_flow", 0) + c.e(0.05)


def _temperature(c: Ctx):
    p = c.p
    load = c.x("load", 1)
    t_eq = (c.x("ambient_temp", 1)
            + p.heat_per_load * load * (1 + p.heat_load_curv * (load - 70) / 100)
            - p.cool_per_flow * c.x("coolant_flow", 1)
            - p.cool_per_fan * c.x("fan_speed", 1)
            + p.heat_per_vib * c.x("vibration", 1))
    prev = c.x("temperature", 1)
    return prev + p.temp_relax * (t_eq - prev) + c.e(p.temp_sd)


def _fan(c: Ctx):
    p = c.p
    return np.clip(p.fan_base + p.fan_gain * (c.x("temperature", 1) - p.fan_setpoint) + c.e(p.fan_sd), 20, 100)


def _vibration(c: Ctx):
    p = c.p
    v_eq = (1.0 + p.vib_per_load * c.x("load", 1) + p.vib_per_dry * (100 - c.x("lube_rate", 1))
            + p.vib_per_degr * c.x("degradation", 1))
    prev = c.x("vibration", 1)
    return prev + p.vib_relax * (v_eq - prev) + c.e(p.vib_sd)


def _degradation(c: Ctx):
    p = c.p
    stress = (p.degr_per_temp * relu(c.x("temperature", 1) - p.degr_temp_knee)
              + p.degr_per_vib * relu(c.x("vibration", 1) - p.degr_vib_knee))
    prev = c.x("degradation", 1)
    return np.clip(prev + p.degr_relax * (p.degr_base + stress - prev) + c.e(p.degr_sd), 0, 1)


def _acoustic(c: Ctx):
    return 40.0 + 30.0 * c.x("degradation", 0) + c.e(0.6)


def _oil(c: Ctx):
    prev = c.x("oil_temp", 1)
    return prev + 0.3 * ((c.x("temperature", 1) - 4.0) - prev) + c.e(0.3)


def _outlet(c: Ctx):
    amb = c.x("ambient_temp", 1)
    return amb + 0.5 * (c.x("temperature", 1) - amb) * 40.0 / (c.x("coolant_flow", 0) + 20.0) + c.e(0.3)


# Order matters only for contemporaneous (lag-0) parents: they must come earlier.
NODES: tuple[Node, ...] = (
    Node("ambient_temp", "°C", "exogenous", (("ambient_temp", 1),), _ambient, 30, (-10, 60),
         "Weather-driven, slowly varying (AR(1)); nothing in the plant affects it."),
    Node("humidity", "%RH", "exogenous", (("humidity", 1),), _humidity, 55, (0, 100),
         "Logged by the building system; has no physical effect here (null variable)."),
    Node("load", "%", "exogenous", (("load", 1),), _load, 65, (10, 100),
         "Production demand; persistent, set by schedule. Confounder of heat and vibration."),
    Node("motor_current", "A", "sensor", (("load", 0),), _current, 18, (0, 40),
         "Motor current is proportional to mechanical load, measured instantly."),
    Node("pump_speed", "%", "actionable", (("pump_speed", 1),), _pump, 60, (0, 100),
         "Coolant pump setpoint; operators adjust it irregularly (observational policy)."),
    Node("lube_rate", "%", "actionable", (("lube_rate", 1),), _lube, 50, (0, 100),
         "Lubricant injection rate setpoint; operators adjust it irregularly."),
    Node("coolant_flow", "L/min", "sensor", (("pump_speed", 0),), _flow, 48, (0, 120),
         "Pump affinity law: flow ∝ pump speed; fouling (regime 2) cuts delivered flow."),
    Node("coolant_pressure", "bar", "sensor", (("coolant_flow", 0),), _pressure, 2.9, (0, 10),
         "Line pressure rises with flow through fixed hydraulic resistance; a side effect."),
    Node("temperature", "°C", "sensor",
         (("temperature", 1), ("ambient_temp", 1), ("load", 1), ("coolant_flow", 1),
          ("fan_speed", 1), ("vibration", 1)), _temperature, 55, (-10, 200),
         "First-order heat balance: relaxes toward ambient + load heat (mildly convex) + friction "
         "heat − coolant and fan heat removal."),
    Node("fan_speed", "%", "actionable", (("temperature", 1),), _fan, 35, (20, 100),
         "Proportional controller: fan rises with last temperature reading (feedback loop)."),
    Node("vibration", "mm/s", "sensor",
         (("vibration", 1), ("load", 1), ("lube_rate", 1), ("degradation", 1)), _vibration, 7.5, (0, 50),
         "Rotor vibration grows with load, poor lubrication and bearing degradation."),
    Node("degradation", "index", "sensor",
         (("degradation", 1), ("temperature", 1), ("vibration", 1)), _degradation, 0.05, (0, 1),
         "Bearing condition index: damage rate grows with temperature and vibration above low "
         "knees (hinge); partially recovers via lubricant film renewal (keeps the series stationary)."),
    Node("acoustic_emission", "dB", "sensor", (("degradation", 0),), _acoustic, 41.5, (0, 120),
         "Acoustic emission is a symptom of bearing damage; it cannot cause anything."),
    Node("oil_temp", "°C", "sensor", (("oil_temp", 1), ("temperature", 1)), _oil, 51, (-10, 200),
         "Oil sump lags machine temperature (thermal inertia); symptom only."),
    Node("coolant_outlet_temp", "°C", "sensor",
         (("ambient_temp", 1), ("temperature", 1), ("coolant_flow", 0)), _outlet, 37, (-10, 200),
         "Outlet temperature rises with heat picked up; more flow means a smaller temperature rise."),
)

NODE_BY_NAME = {n.name: n for n in NODES}
VAR_NAMES = [n.name for n in NODES]
MAX_LAG = max(lag for n in NODES for _, lag in n.parents)
