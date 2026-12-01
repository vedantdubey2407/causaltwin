"""Estimated structural causal model, fitted on the DISCOVERED graph from observational data.

For every observed variable Y with discovered directed parents pa(Y) (lags >= 0):
    Y_t = b0 + sum_k b_k * X_k,t-lag_k + u_t
fitted by least squares. Disturbances u_t are resampled jointly across variables from the
fitted residuals (a time index is drawn and all residuals at that index are used), which keeps
their empirical distribution and cross-correlation without assuming Gaussian noise.

do() on the fitted model replaces Y's equation (hard `set`) or perturbs its output (`shift`/`scale`,
with Y's own dynamics running on its natural value, matching the simulator's semantics), then
rolls the whole model forward. This is the engine's ESTIMATE of P(failure | do(a)); it never calls
the true simulator.

Honest limits:
  * Linear equations: mild nonlinearity in the real system shows up as model error.
  * Links the discovery missed are absent here; their effects are lost or absorbed by proxies.
  * Undirected contemporaneous links are NOT used (their direction is unknown) and are reported.
  * Actionable variables are clipped to their operating limits; other variables to a padded
    version of the range seen in the data (to avoid runaway extrapolation, reported if hit).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import networkx as nx
import numpy as np
import pandas as pd

from causaltwin.common.interventions import FailureEstimate, Intervention, wilson_interval
from causaltwin.common.spec import Episode, ObservationalDataset, SystemSpec

from .graph_model import CausalGraph


@dataclass
class NodeModel:
    name: str
    parents: list[tuple[str, int]]   # (variable, lag)
    coef: np.ndarray                 # [intercept, b_1..b_k, (c_1..c_k for squared terms)]
    r2: float
    n_obs: int
    self_coef: float = 0.0           # coefficient on own lag 1
    level_ar: float = 0.0            # robust AR(1) persistence (used when the variable is given a forecast level)
    level_sd: float = 0.0            # robust innovation sd for the same
    quadratic: bool = False          # squared parent terms selected by held-out error
    centers: np.ndarray | None = None  # parent means used to centre squared terms


@dataclass
class Rollout:
    states: np.ndarray               # (n_runs, steps, n_vars)
    names: list[str]
    burn_in: int
    clipped: dict[str, float] = field(default_factory=dict)  # fraction of steps clipped per variable

    def window(self, var: str) -> np.ndarray:
        return self.states[:, self.burn_in:, self.names.index(var)]


def _design(P: np.ndarray, centers: np.ndarray, quadratic: bool) -> np.ndarray:
    cols = [np.ones(len(P)), *P.T]
    if quadratic:
        cols += list(((P - centers) ** 2).T)
    return np.column_stack(cols)


def _robust_ar1(x: pd.Series, window: int = 101) -> tuple[float, float]:
    """Persistence and innovation sd of a driver's DEVIATION from its local operating level
    (rolling median), ignoring rare jumps. Used to simulate a driver around a forecast level: pooling
    across different historical operating levels would otherwise look like near-unit-root persistence."""
    level = x.rolling(window, center=True, min_periods=window // 5).median()
    dev = (x - level)
    d = pd.DataFrame({"y": dev, "x": dev.shift(1)}).dropna()
    keep = np.ones(len(d), dtype=bool)
    for _ in range(3):
        a, c = np.polyfit(d["x"][keep], d["y"][keep], 1)
        r = d["y"] - (a * d["x"] + c)
        mad = np.median(np.abs(r - np.median(r))) * 1.4826
        keep = (np.abs(r) <= 4 * mad).to_numpy()
    return float(np.clip(a, 0.0, 0.995)), float(r[keep].std())


class FittedSCM:
    def __init__(self, spec: SystemSpec, graph: CausalGraph, nodes: dict[str, NodeModel],
                 order: list[str], residuals: np.ndarray, bounds: dict[str, tuple[float, float]],
                 warnings: list[str], obs_means: dict[str, float], obs_sd: dict[str, float] | None = None):
        self.spec, self.graph, self.nodes, self.order = spec, graph, nodes, order
        self.obs_means = obs_means
        self.obs_sd = obs_sd or {v: 1.0 for v in obs_means}
        self.names = list(graph.variables)
        self.residuals = residuals        # (n_rows, n_vars), joint residual vectors
        self.bounds, self.warnings = bounds, warnings
        self.max_lag = max([lag for n in nodes.values() for _, lag in n.parents] + [1])

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, dataset: ObservationalDataset, graph: CausalGraph, *, bootstrap_seed: int | None = None,
            block: int = 50, quadratic_choice: dict[str, bool] | None = None) -> "FittedSCM":
        """Fit every node on its discovered parents.

        With `bootstrap_seed`, each node's regression rows are resampled with a moving-block
        bootstrap (blocks of `block` steps, respecting autocorrelation) and `quadratic_choice`
        fixes the model form, giving one draw of parameter uncertainty for a FIXED graph.
        Residuals are always computed on the original rows so they stay jointly aligned."""
        df = dataset.df[graph.variables]
        brng = np.random.default_rng(bootstrap_seed) if bootstrap_seed is not None else None
        names = list(graph.variables)
        warnings: list[str] = []
        nodes: dict[str, NodeModel] = {}
        resid = pd.DataFrame(index=df.index, columns=names, dtype=float)
        for y in names:
            parents = graph.parents(y)
            cols = {f"{x}@{lag}": df[x].shift(lag) for x, lag in parents}
            d = pd.DataFrame({"__y": df[y], **cols}).dropna()
            P = np.column_stack([d[c].to_numpy() for c in cols]) if cols else np.empty((len(d), 0))
            centers = P.mean(axis=0) if cols else np.empty(0)
            Y = d["__y"].to_numpy()
            # model selection on a chronological hold-out (last 20%): linear vs linear + squared terms
            quad = False
            if quadratic_choice is not None:
                quad = quadratic_choice.get(y, False)
            elif cols and not (len(parents) == 1 and parents[0] == (y, 1)):
                cut = int(0.8 * len(d))
                err = {}
                for q in (False, True):
                    X = _design(P, centers, q)
                    c, *_ = np.linalg.lstsq(X[:cut], Y[:cut], rcond=None)
                    err[q] = float(np.mean((Y[cut:] - X[cut:] @ c) ** 2))
                quad = err[True] < 0.97 * err[False]  # require a clear gain
            X = _design(P, centers, quad)
            if brng is not None:
                n_rows = len(Y)
                starts = brng.integers(0, max(n_rows - block, 1), size=int(np.ceil(n_rows / block)))
                rows = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_rows]
                rows = np.clip(rows, 0, n_rows - 1)
                coef, *_ = np.linalg.lstsq(X[rows], Y[rows], rcond=None)
            else:
                coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
            r = Y - X @ coef
            r2 = 1 - r.var() / max(Y.var(), 1e-12)
            resid.loc[d.index, y] = r
            self_coef = next((coef[i + 1] for i, p in enumerate(parents) if p == (y, 1)), 0.0)
            nodes[y] = NodeModel(y, parents, coef, float(r2), len(d), float(self_coef),
                                 *_robust_ar1(df[y]), quadratic=quad, centers=centers)
            if not parents:
                warnings.append(f"'{y}' has no discovered causes; modelled as independent noise around its mean.")
        unresolved = graph.unresolved()
        if unresolved:
            warnings.append("Not used in the model because direction is unknown: " +
                            ", ".join(f"{e.source} — {e.target}" for e in unresolved))
        # contemporaneous order
        g0 = nx.DiGraph()
        g0.add_nodes_from(names)
        g0.add_edges_from((x, y) for y, n in nodes.items() for x, lag in n.parents if lag == 0 and x != y)
        if not nx.is_directed_acyclic_graph(g0):
            cyc = nx.find_cycle(g0)
            warnings.append(f"Contemporaneous cycle {cyc} broken by dropping its last link.")
            g0.remove_edge(*cyc[-1][:2])
            nodes[cyc[-1][1]].parents = [p for p in nodes[cyc[-1][1]].parents if p != (cyc[-1][0], 0)]
        order = list(nx.topological_sort(g0))
        joint = resid.dropna()
        if len(joint) < 200:
            warnings.append("Few complete rows; residuals resampled per variable instead of jointly.")
            joint = resid.apply(lambda c: c.dropna().sample(len(df), replace=True, random_state=0).to_numpy())
        act = {a.name: (a.lower, a.upper) for a in dataset.spec.actionable}
        bounds = {}
        for v in names:
            lo, hi = df[v].min(), df[v].max()
            pad = 0.5 * (hi - lo)
            bounds[v] = act.get(v, (lo - pad, hi + pad))
        return cls(dataset.spec, graph, nodes, order, joint.to_numpy(dtype=float), bounds, warnings,
                   {v: float(df[v].mean()) for v in names}, {v: float(df[v].std()) or 1.0 for v in names})

    # ------------------------------------------------------------------ simulation
    def _check(self, interventions: Sequence[Intervention]) -> None:
        for iv in interventions:
            if iv.variable not in self.names:
                raise ValueError(f"cannot intervene on '{iv.variable}': not in the model")
            if iv.kind not in ("set", "shift", "scale"):
                raise ValueError(f"unknown intervention kind {iv.kind!r}")

    def _rollout(self, episode: Episode, action_sets: Sequence[Sequence[Intervention]], n_runs: int,
                 seed: int, record: bool):
        """Core loop. The burn-in (no actions yet) is simulated once with `n_runs` rows; at the start
        of the episode the state is copied to every candidate, so rows = candidates x runs. All
        candidates reuse the same disturbances (common random numbers), so differences between
        candidates come from the actions only.
        Returns (full buffer or None, per-row 'tripped during episode' flags, clip stats)."""
        names, idx = self.names, {n: i for i, n in enumerate(self.names)}
        for acts in action_sets:
            self._check(acts)
        n_cand, V = len(action_sets), len(names)
        N = n_cand * n_runs
        steps = episode.burn_in + episode.horizon
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(self.residuals), size=(n_runs, steps))
        level_noise = rng.standard_normal((n_runs, steps, V))
        L = self.max_lag + 1
        # During burn-in there is one copy of each run; rows are expanded at the episode start.
        buf = np.empty((n_runs, steps, V)) if record else np.empty((L, n_runs, V))
        for v in names:
            for t in range(self.max_lag):
                if record:
                    buf[:, t, idx[v]] = self.obs_means[v]
                else:
                    buf[t % L, :, idx[v]] = self.obs_means[v]

        def get(t, j):
            return buf[:, t, j] if record else buf[t % L, :, j]

        ivs: dict[str, dict[str, np.ndarray]] = {}
        for c, acts in enumerate(action_sets):
            rows = slice(c * n_runs, (c + 1) * n_runs)
            for iv in acts:
                a = ivs.setdefault(iv.variable, {"set_mask": np.zeros(N, bool), "set_val": np.zeros(N),
                                                 "shift": np.zeros(N), "scale": np.zeros(N)})
                if iv.kind == "set":
                    a["set_mask"][rows], a["set_val"][rows] = True, iv.value
                elif iv.kind == "shift":
                    a["shift"][rows] += iv.value
                else:
                    a["scale"][rows] += iv.value
        # natural (pre-intervention, clipped) values of intervened variables drive their own dynamics
        latent = {v: np.empty((n_runs, steps)) for v in ivs}
        for v in ivs:
            latent[v][:, : self.max_lag] = self.obs_means[v]
        levels_pre = {k: v for k, v in episode.pre.items() if k in idx}
        levels_dur = {k: v for k, v in episode.during.items() if k in idx}
        trip_vars = [(idx[r.variable], r) for r in self.spec.trip_rules if r.variable in idx]
        # severity = max over the episode and trip rules of (distance past the limit) / (variable's sd);
        # tripped <=> severity > 0. Kept continuous so a safety margin can be applied afterwards.
        severity = np.full(N, -np.inf)
        clip_hits = np.zeros(V)
        reps = 1
        for t in range(self.max_lag, steps):
            if t == episode.burn_in and n_cand > 1:  # expand to candidates x runs
                reps = n_cand
                buf = np.tile(buf, (n_cand, 1, 1)) if record else np.tile(buf, (1, n_cand, 1))
                latent = {v: np.tile(a, (n_cand, 1)) for v, a in latent.items()}
            active = t >= episode.burn_in
            levels = levels_dur if active else levels_pre
            prev_levels = levels_pre if t - 1 < episode.burn_in else levels_dur
            noise_t = self.residuals[draws[:, t]]
            lnoise_t = level_noise[:, t, :]
            if reps > 1:
                noise_t, lnoise_t = np.tile(noise_t, (reps, 1)), np.tile(lnoise_t, (reps, 1))
            R = n_runs * reps
            for v in self.order:
                j = idx[v]
                node = self.nodes[v]
                if v in levels:  # forecast driver: level-shift model, deviation from level is AR(1)
                    prev = latent[v][:, t - 1] if v in latent else get(t - 1, j)
                    prev_level = prev_levels.get(v, levels[v])
                    val = levels[v] + node.level_ar * (prev - prev_level) + node.level_sd * lnoise_t[:, j]
                else:
                    val = np.full(R, node.coef[0])
                    kp = len(node.parents)
                    for k, (x, lag) in enumerate(node.parents):
                        src = latent[x][:, t - lag] if (x == v and x in latent) else get(t - lag, idx[x])
                        val = val + node.coef[k + 1] * src
                        if node.quadratic:
                            val = val + node.coef[1 + kp + k] * (src - node.centers[k]) ** 2
                    val = val + noise_t[:, j]
                lo, hi = self.bounds[v]
                if v in latent:
                    latent[v][:, t] = np.clip(val, lo, hi)
                    if active:
                        a = ivs[v]
                        val = np.where(a["set_mask"], a["set_val"], val * (1.0 + a["scale"]) + a["shift"])
                clip_hits[j] += np.count_nonzero((val < lo) | (val > hi))
                val = np.clip(val, lo, hi)
                if record:
                    buf[:, t, j] = val
                else:
                    buf[t % L, :, j] = val
            if active:
                for j, r in trip_vars:
                    x = get(t, j)
                    d = (x - r.limit) if r.direction == "above" else (r.limit - x)
                    np.maximum(severity, d / self.obs_sd[r.variable], out=severity)
        total = n_runs * (episode.burn_in - self.max_lag) + N * episode.horizon
        act = {a.name for a in self.spec.actionable}
        clipped = {v: float(clip_hits[idx[v]] / total) for v in names
                   if clip_hits[idx[v]] / total > 0.01 and v not in act}
        return (buf if record else None), severity, clipped

    def simulate(self, episode: Episode, interventions: Sequence[Intervention] = (), n_runs: int = 400,
                 seed: int = 0) -> Rollout:
        """Full trajectories of the fitted model under do(interventions) during the episode."""
        buf, _, clipped = self._rollout(episode, [list(interventions)], n_runs, seed, record=True)
        return Rollout(buf, self.names, episode.burn_in, clipped)

    def batch_severity(self, episode: Episode, action_sets: Sequence[Sequence[Intervention]],
                       n_runs: int = 200, seed: int = 0) -> np.ndarray:
        """Per candidate and run: how far (in sd units) the worst trip variable went past its limit."""
        missing = [r.variable for r in self.spec.trip_rules if r.variable not in self.names]
        if missing:
            raise ValueError(f"trip variables not observed: {missing}")
        _, sev, _ = self._rollout(episode, action_sets, n_runs, seed, record=False)
        return sev.reshape(len(action_sets), n_runs)

    def batch_failure(self, episode: Episode, action_sets: Sequence[Sequence[Intervention]],
                      n_runs: int = 200, seed: int = 0, calibration: tuple[float, float] = (0.0, 1.0)
                      ) -> list[FailureEstimate]:
        """ESTIMATED P(failure | do(a)) for many candidate action sets in one vectorised pass.
        `calibration` = (a, b): a run counts as failed if a + b * severity > 0 (identity = (0, 1))."""
        a, b = calibration
        tripped = (a + b * self.batch_severity(episode, action_sets, n_runs, seed) > 0).ravel()
        out = []
        for c in range(len(action_sets)):
            k = int(tripped[c * n_runs:(c + 1) * n_runs].sum())
            lo, hi = wilson_interval(k, n_runs)
            out.append(FailureEstimate(k / n_runs, lo, hi, n_runs))
        return out

    def failure_probability(self, episode: Episode, interventions: Sequence[Intervention] = (),
                            n_runs: int = 400, seed: int = 0) -> tuple[FailureEstimate, Rollout]:
        """ESTIMATED P(any trip during the episode | do(interventions)) under the fitted model."""
        roll = self.simulate(episode, interventions, n_runs, seed)
        frame = {r.variable: roll.window(r.variable) for r in self.spec.trip_rules if r.variable in self.names}
        missing = [r.variable for r in self.spec.trip_rules if r.variable not in self.names]
        if missing:
            raise ValueError(f"trip variables not observed: {missing}")
        failed = self.spec.tripped(frame).any(axis=1)
        k = int(failed.sum())
        lo, hi = wilson_interval(k, n_runs)
        return FailureEstimate(k / n_runs, lo, hi, n_runs), roll

    def bootstrap(self, dataset: ObservationalDataset, n_boot: int = 10, seed: int = 0) -> list["FittedSCM"]:
        """Refits of this model on block-bootstrap resamples (same graph, same model form)."""
        q = {v: n.quadratic for v, n in self.nodes.items()}
        return [FittedSCM.fit(dataset, self.graph, bootstrap_seed=seed + b, quadratic_choice=q)
                for b in range(n_boot)]

    def describe(self) -> list[dict]:
        return [{"variable": n.name, "parents": [f"{x}(t-{lag})" if lag else f"{x}(t)" for x, lag in n.parents],
                 "model": "quadratic" if n.quadratic else "linear", "r2": round(n.r2, 3), "n_obs": n.n_obs}
                for n in self.nodes.values()]
