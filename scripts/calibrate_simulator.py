"""Sanity/calibration report for the ground-truth simulator (dev use)."""
import time
import numpy as np
from causaltwin.common.interventions import Intervention as I
from causaltwin.simulator.scenarios import generate
from causaltwin.simulator.system import CoolingSystem, OperatingConditions, RISK_CONDITIONS, build_spec

spec = build_spec(); sim = CoolingSystem()
t0 = time.time(); ds, gt = generate("clean", 3000, seed=0); print(f"generate 3000 steps: {time.time()-t0:.2f}s")
print(gt.true_df.describe().T[["mean", "std", "min", "max"]].round(2))
trip = spec.tripped(gt.true_df); print("observational trip rate per step:", trip.mean().round(3))
for r in spec.trip_rules: print("  ", r.variable, (gt.true_df[r.variable] > r.limit).mean().round(3))
normal = OperatingConditions(65, 30)
for name, cond in [("normal", normal), ("risk", RISK_CONDITIONS)]:
    t0 = time.time(); fe, _ = sim.failure_probability(spec, cond, n_runs=400); print(name, fe, f"{time.time()-t0:.1f}s")
print("--- true do() effects at RISK ---")
for iv in [I("pump_speed","shift",20), I("pump_speed","shift",10), I("fan_speed","shift",-30), I("fan_speed","shift",20),
           I("lube_rate","shift",30), I("lube_rate","shift",15), I("load","shift",-10), I("load","shift",-5),
           I("acoustic_emission","set",40), I("oil_temp","set",40), I("coolant_pressure","set",5)]:
    fe, _ = sim.failure_probability(spec, RISK_CONDITIONS, [iv], n_runs=400); print(f"{iv.variable:18s} {iv.kind:5s} {iv.value:6.1f} -> p={fe.p:.3f} [{fe.ci_low:.2f},{fe.ci_high:.2f}]")
df = gt.true_df; H = 120
fut = np.array([trip[i+1:i+1+H].any() for i in range(len(df)-H)])
print("--- observational correlation with failure-within-120 ---")
print(df.iloc[:len(fut)].corrwith(__import__('pandas').Series(fut.astype(float))).round(3).sort_values())
