#!/usr/bin/env python3
"""Evaluation/realism regression checks for the TARS-mini simulation.

    nix develop .#sim
    python tars/sim/validate_eval.py

Pins the behaviours that made earlier real-robot results misleading:

  * policy JSON env_options are reproduced (and CLI overrides win),
  * benchmark and eval_report use the same environment/seed,
  * replay is deterministic for a given policy,
  * a true standing pose latches the getup true-standing criterion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_policy import benchmark, make_act_fn  # noqa: E402
from eval_report import run_policy as eval_run  # noqa: E402
from tars_sim import (CTRL_HZ, GETUP, TarsEnv, TarsSim,  # noqa: E402
                      full_realism_gaps, has_surface_dr,
                      policy_env_options, run_policy)

HERE = Path(__file__).resolve().parent
POLICIES = HERE / "policies"
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name:44s} {detail}")


# 1. env-option merge / legacy fallback / override precedence ----------------
legacy_getup = {
    "task": "getup", "torque_nm": 2.0, "sensor_noise": True,
    "latency_range": [1, 3], "env_options": {"torque_nm": 1.5},
}
opts = policy_env_options(legacy_getup, {
    "torque_nm": 1.08, "friction_range": (0.4, 1.0), "noop": 1,
    "softness_range": None,
})
check("legacy getup defaults to roll observations",
      opts.get("obs_features") == "roll", str(opts.get("obs_features")))
check("explicit override beats stored env_options",
      opts.get("torque_nm") == 1.08, str(opts.get("torque_nm")))
check("tuple options are converted for TarsEnv",
      opts.get("latency_range") == (1, 3)
      and opts.get("friction_range") == (0.4, 1.0),
      f"{opts.get('latency_range')} {opts.get('friction_range')}")
check("None/unknown overrides do not leak",
      "softness_range" not in opts and "noop" not in opts)

legacy_t108 = policy_env_options({"task": "walk", "torque_nm": 1.08})
check("legacy top-level torque is reproduced",
      legacy_t108.get("torque_nm") == 1.08,
      str(legacy_t108.get("torque_nm")))
explicit_null = policy_env_options({
    "task": "walk", "latency_range": [1, 3],
    "env_options": {"latency_range": None},
})
check("stored env_options null beats top-level fallback",
      "latency_range" not in explicit_null, str(explicit_null))
check("heading_obs metadata round-trips",
      policy_env_options({"task": "walk", "heading_obs": True})
      .get("heading_obs") is True)

walk_data = json.loads((POLICIES / "ppo_walk_robust_t20.mlp.json").read_text())
full_opts = policy_env_options(walk_data)
gaps = full_realism_gaps(full_opts)
check("stored walk policy: no servo/world/nonpriv gaps",
      all("hardware_obs" in g for g in gaps) and has_surface_dr(full_opts),
      f"gaps={gaps} dr={has_surface_dr(full_opts)}")
hw_opts = policy_env_options(walk_data, {"hardware_obs": True})
check("full realism passes with hardware observations",
      not full_realism_gaps(hw_opts), f"gaps={full_realism_gaps(hw_opts)}")

getup_data = json.loads((POLICIES / "ppo_getup_wide_t20.mlp.json").read_text())
getup_opts = policy_env_options(getup_data)
check("legacy getup policy stays 19-channel roll",
      getup_opts.get("obs_features") == "roll"
      and len(getup_data["obs_mean"]) == 19)

# 2. stored env options in benchmark/eval/replay -----------------------------
walk_path = POLICIES / "ppo_walk_robust_t20.mlp.json"
row = benchmark(walk_path, episodes=1, duration=0.2, seed0=1000)
ev = eval_run(walk_path, episodes=1, duration=0.2, seed0=1000)
check("benchmark applies stored env options",
      all("hardware_obs" in g for g in row["realism_gaps"])
      and row["surface_dr"],
      f"gaps={row['realism_gaps']} dr={row['surface_dr']}")
row_hw = benchmark(walk_path, episodes=1, duration=0.2, seed0=1000,
                   hardware_obs=True)
check("benchmark hardware_obs override closes obs gap",
      not row_hw["realism_gaps"], f"gaps={row_hw['realism_gaps']}")
check("eval_report reproduces benchmark episode",
      abs(float(ev["dist"][0]) - row["dist_mean"]) < 1e-12
      and bool(ev["surv"][0]) == (row["survival_pct"] == 100.0),
      f"{float(ev['dist'][0]):.6f} vs {row['dist_mean']:.6f}")

overridden = benchmark(walk_path, episodes=1, duration=0.2, seed0=1000,
                       torque_nm=1.08, noise=False)
check("CLI override still reports realism gaps",
      any("torque_nm=1.08" in g for g in overridden["realism_gaps"])
      and any("sensor_noise=False" in g for g in overridden["realism_gaps"]),
      "; ".join(overridden["realism_gaps"]))

r1 = run_policy(walk_path, duration=0.2)
r2 = run_policy(walk_path, duration=0.2)
check("run_policy replay is deterministic",
      r1["distance_m"] == r2["distance_m"]
      and r1["duration_s"] == r2["duration_s"],
      f"dist={r1['distance_m']:.4f} m")

# 3. true-standing getup criterion ------------------------------------------
env = TarsEnv(max_steps=200, task="getup", wide=True)
env.reset()
stand = TarsSim(wide=True)
stand.reset()
env.sim.data.qpos[:] = stand.data.qpos
env.sim.data.qvel[:] = 0.0
env.sim.data.ctrl[:] = 0.0
env.n_steps = 0
env._stage_reached = [False] * len(env.stage_thresholds)
env._stage_counts = [0] * len(env.stage_thresholds)
env._upright_count = 0
import mujoco  # noqa: E402
mujoco.mj_forward(env.sim.model, env.sim.data)
info = {}
for _ in range(30):
    _, _, done, info = env.step(np.zeros(env.act_dim))
    if done:
        break
check("settled standing pose latches true standing",
      bool(info.get("standing_ok")) and bool(info.get("success"))
      and info.get("stage") == len(env.stage_thresholds),
      f"up={info.get('up'):.3f} z={info.get('z'):.3f} "
      f"loads={info.get('foot_loads')}")
check("true-standing threshold is 0.95 not old 0.9",
      GETUP["stand_up"] > 0.9 and env.stage_thresholds[-1] == 0.95)

# 4. heading observations + v6 reward --------------------------------------
base_env = TarsEnv(max_steps=50, task="walk", sensor_noise=False,
                   randomize=False, obs_features="full")
head_env = TarsEnv(max_steps=50, task="walk", sensor_noise=False,
                   randomize=False, obs_features="full", heading_obs=True,
                   hardware_obs=True, reward_preset="v6")
base_env.reset()
head_env.reset()
check("heading_obs appends exactly two channels",
      head_env.obs_dim == base_env.obs_dim + 2,
      f"{head_env.obs_dim} vs {base_env.obs_dim}")
obs = head_env.obs()
yaw_now = head_env.sim.yaw() - head_env._heading_yaw0
yaw_err = (yaw_now + np.pi) % (2 * np.pi) - np.pi
check("heading channels match yaw error and yaw rate",
      abs(float(obs[-4]) - yaw_err) < 1e-6
      and abs(float(obs[-3]) - float(head_env.sim.data.qvel[5])) < 1e-6,
      f"obs={obs[-4:].tolist()}")
obs6, r6, d6, _ = head_env.step(np.zeros(head_env.act_dim))
check("v6 reward is finite on a masked-heading env",
      np.isfinite(r6) and obs6.shape == (head_env.obs_dim,),
      f"r={r6:.3f} dim={len(obs6)}")

# 5. height sensor + hybrid settle rule -------------------------------------
check("height_sensor metadata round-trips",
      policy_env_options({"task": "getup", "height_sensor": True})
      .get("height_sensor") is True)
hs_env = TarsEnv(max_steps=20, task="getup", sensor_noise=False,
                 randomize=False, hardware_obs=True, height_sensor=True)
hs_env.reset()
hs_obs = hs_env.obs()
true_h = float(hs_env.sim.pose()[0][2] - hs_env.sim.standing_h)     if hasattr(hs_env.sim, "standing_h") else None
true_height_err = float(hs_env.sim.pose()[0][2] - hs_env.sim.standing_z)
check("height_sensor keeps measured height under hardware_obs",
      abs(float(hs_obs[0]) - true_height_err) < 1e-6,
      f"{hs_obs[0]} vs {true_height_err}")

getup_path = POLICIES / "ppo_getup_fix24_t20.mlp.json"
getup_data = json.loads(getup_path.read_text())
gopts = policy_env_options(getup_data)
genv = TarsEnv(max_steps=20, task="getup", **gopts)
gact = make_act_fn(getup_data, genv)
zero_obs = np.zeros(genv.obs_dim, dtype=np.float32)
g_action = gact(zero_obs)
check("hybrid settle rule outputs neutral actions when upright",
      bool(getup_data.get("settle_rule")) and np.allclose(g_action, 0.0),
      f"action={np.round(g_action, 3).tolist()}")
check("getup hybrid policy has no realism gaps",
      not full_realism_gaps(gopts),
      f"gaps={full_realism_gaps(gopts)}")

n = len(results)
print(f"\n{sum(results)}/{n} checks passed")
sys.exit(0 if all(results) else 1)
