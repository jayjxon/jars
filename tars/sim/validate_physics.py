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

# 7. centre of mass over the support polygon ------------------------------
sim = TarsSim()
sim.reset()
mujoco.mj_forward(sim.model, sim.data)
com = sim.data.subtree_com[0].copy()
feet = [sim.data.geom_xpos[g] for g in sim.foot_geoms]
xmin = min(p[0] for p in feet) - 0.045
xmax = max(p[0] for p in feet) + 0.045
ymin = min(p[1] for p in feet) - 0.025
ymax = max(p[1] for p in feet) + 0.025
inside = xmin <= com[0] <= xmax and ymin <= com[1] <= ymax
check("CoM over support polygon", inside,
      f"com=({com[0]:+.3f},{com[1]:+.3f})  "
      f"support x[{xmin:.3f},{xmax:.3f}] y[{ymin:.3f},{ymax:.3f}]")

# 8. contact penetration ---------------------------------------------------
pen = min((float(sim.data.contact[i].dist) for i in range(sim.data.ncon)),
          default=0.0)
check("contact penetration", pen > -0.0005,
      f"min contact dist = {pen * 1000:.2f} mm (want < 0.5 mm)")

# 9. optional servo non-idealities ----------------------------------------
sim = TarsSim(speed_torque=True)
sim.reset()
sim.data.qvel[:] = 0
sim.data.qvel[sim._dof["swing_l"]] = 3.0
tgt = np.zeros(sim.model.nu)
tgt[2] = 1.0
q = sim.data.qpos[sim._qpos["swing_l"]]
# net actuator force = kp*err - kv*v (the envelope limits the NET force)
tau = ((sim._torque_speed_target(tgt)[2] - q) * sim.act_kp[2]
       - sim.act_kv[2] * 3.0)
want = 1.08 * (1 - 3.0 / 5.9)
check("speed-torque envelope", abs(tau - want) < 0.02,
      f"tau(3 rad/s)={tau:.2f} Nm  expect={want:.2f} Nm")

sim = TarsSim(backlash_deg=2.0)
sim.reset()
up, down = np.zeros(sim.model.nu), np.zeros(sim.model.nu)
up[2], down[2] = 0.5, -0.5
a = sim._servo_target(up)[2]
b = sim._servo_target(down)[2]
lost = (0.5 - a) + (b + 0.5)
check("backlash hysteresis", abs(lost - math.radians(2.0)) < 1e-6,
      f"lost motion on reversal = {math.degrees(lost):.2f} deg")

sim = TarsSim(armature=0.02)
check("reflected armature", np.allclose(sim.model.dof_armature[6:], 0.02),
      f"armature = {sim.model.dof_armature[6:].max():.3f} kg m^2 "
      f"(default 0.002)")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
