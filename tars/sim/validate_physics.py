#!/usr/bin/env python3
"""Physics sanity checks for the TARS-mini MuJoCo model.

    nix develop .#sim
    python tars/sim/validate_physics.py

Each check prints PASS/FAIL with the measured number, so a wrong model shows
up as evidence instead of a vibe.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_sim import CTRL_HZ, TarsSim, scripted_gait  # noqa: E402

results = []


def check(name: str, ok: bool, detail: str):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:32s} {detail}")


# 1. mass and gravity -------------------------------------------------------
sim = TarsSim()
sim.reset()
mass = float(sim.model.body_mass[1:].sum())
weight = mass * 9.81
support = float(sim.data.qfrc_constraint[2])   # vertical constraint force
check("mass / gravity balance", abs(support - weight) < 0.05 * weight,
      f"m={mass:.2f} kg  weight={weight:.2f} N  support={support:.2f} N")

# 2. free-fall acceleration ------------------------------------------------
sim = TarsSim()
d = sim.data
mujoco.mj_resetData(sim.model, d)
d.qpos[2] = 0.5
d.qvel[:] = 0
mujoco.mj_forward(sim.model, d)
t = 0.2
for _ in range(int(t / sim.model.opt.timestep)):
    mujoco.mj_step(sim.model, d)
vz = float(d.qvel[2])
check("free-fall acceleration", abs(vz + 9.81 * t) < 0.05,
      f"vz after {t}s = {vz:.3f} m/s (expect {-9.81 * t:.3f})")

# 3. energy conservation (no contacts, no actuation) -----------------------
sim = TarsSim()
d = sim.data
mujoco.mj_resetData(sim.model, d)
d.qpos[2] = 0.5
mujoco.mj_forward(sim.model, d)
mujoco.mj_energyPos(sim.model, d)
mujoco.mj_energyVel(sim.model, d)
e0 = float(d.energy[0] + d.energy[1])
for _ in range(int(0.2 / sim.model.opt.timestep)):   # stay airborne
    mujoco.mj_step(sim.model, d)
mujoco.mj_energyPos(sim.model, d)
mujoco.mj_energyVel(sim.model, d)
e1 = float(d.energy[0] + d.energy[1])
drift = abs(e1 - e0) / max(abs(e0), 1e-9)
check("energy conservation (0.2 s)", drift < 0.02,
      f"E0={e0:.4f} J  E1={e1:.4f} J  drift={drift * 100:.3f}%")

# 4. timestep convergence --------------------------------------------------
def run_gait(step: float):
    s = TarsSim(timestep=step)
    s.reset()
    for k in range(int(2.0 * CTRL_HZ)):
        s.step(scripted_gait(s, k * s.dt_ctrl, 0.9, 0.25, 0.02, 0.9))
    return s.pose()[0]

p1 = run_gait(0.001)
p2 = run_gait(0.0005)
dx = abs(p1[0] - p2[0])
check("timestep convergence (2 s)", dx < 0.02,
      f"x(1ms)={p1[0]:.4f}  x(0.5ms)={p2[0]:.4f}  diff={dx * 1000:.1f} mm")

# 5. actuator saturation ---------------------------------------------------
sim = TarsSim()
sim.reset()
sim.set_ctrl(0, 0, 1.0, 0, 0, 0)
sim.data.qvel[:] = 0
mujoco.mj_forward(sim.model, sim.data)          # one evaluation, no integration
peak = float(abs(sim.data.actuator_force[2]))   # swing_l only
limit = float(sim.model.actuator_forcerange[2, 1])
check("servo torque limit", abs(peak - limit) < 0.01,
      f"swing force={peak:.2f} Nm  limit={limit:.2f} Nm")

# 6. determinism -----------------------------------------------------------
a = TarsSim(); a.reset()
b = TarsSim(); b.reset()
for k in range(100):
    c = scripted_gait(a, k * a.dt_ctrl, 0.9, 0.25, 0.02, 0.9)
    a.step(c)
    b.step(scripted_gait(b, k * b.dt_ctrl, 0.9, 0.25, 0.02, 0.9))
same = bool(np.allclose(a.pose()[0], b.pose()[0], atol=0))
check("determinism (same run twice)", same,
      f"|dx|={abs(a.pose()[0][0] - b.pose()[0][0]):.2e} m")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
