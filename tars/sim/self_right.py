#!/usr/bin/env python3
"""Get up, then walk: chain the getup policy into the walk policy (sim only).

Starts from a random fallen pose, runs the self-righting policy until the
torso is upright (or a timeout), then hands the exact MuJoCo state over to
the walk policy and lets it walk for --duration seconds. No hardware state
is involved: on the real robot the handover would be the gait MCU taking over
once the IMU says upright.

    nix develop .#sim
    python tars/sim/self_right.py --getup tars/sim/policies/getup_ars.json \\
        --walk tars/sim/policies/forward_ars16_basic.json --episodes 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_policy import make_act_fn  # noqa: E402
from tars_sim import (CTRL_HZ, TarsEnv, full_realism_gaps,  # noqa: E402
                      policy_env_options)


def handover(src: TarsEnv, dst: TarsEnv):
    """Copy the full MuJoCo state from the getup env into the walk env."""
    dst.sim.data.qpos[:] = src.sim.data.qpos
    dst.sim.data.qvel[:] = src.sim.data.qvel
    dst.sim.data.ctrl[:] = 0.0
    dst.sim._ctrl_prev = np.zeros(dst.sim.model.nu)
    dst.sim._delay.clear()
    mujoco.mj_forward(dst.sim.model, dst.sim.data)
    dst.n_steps = 0
    dst._last_action = np.zeros(dst.act_dim)
    dst._last_ctrl = np.zeros(dst.act_dim)


def run_chain(getup_path: Path, walk_path: Path, duration: float = 8.0,
              seed: int = 0, max_getup_s: float = 8.0,
              mass_kg: float | None = None,
              torque_nm: float | None = None) -> dict:
    """Self-right from a seeded fallen pose, then walk with the walk policy."""
    gdata = json.loads(Path(getup_path).read_text())
    wdata = json.loads(Path(walk_path).read_text())

    gopts = policy_env_options(gdata)
    if mass_kg is not None:
        gopts["mass_kg"] = mass_kg
    if torque_nm is not None:
        gopts["torque_nm"] = torque_nm
    if "sensor_noise" not in gopts:
        gopts["sensor_noise"] = True
    genv = TarsEnv(max_steps=int(max_getup_s * CTRL_HZ), task="getup",
                   **gopts)
    gact = make_act_fn(gdata, genv)
    genv.rng = np.random.default_rng(seed)
    obs = genv.reset()
    info: dict = {}
    steps = 0
    while steps < genv.max_steps:
        obs, _, done, info = genv.step(gact(obs))
        steps += 1
        if done:
            break
    got_up = bool(info.get("success"))
    out = {"seed": seed,
           "getup": {"success": got_up,
                     "init_up": round(genv.init_up, 3),
                     "final_up": round(float(info.get("up", 0.0)), 3),
                     "time_s": round(steps / CTRL_HZ, 2)}}
    if not got_up:
        out["walk"] = None
        return out

    # Same model config (mass/torque), so the two sims share the state layout.
    wopts = policy_env_options(wdata)
    if mass_kg is not None:
        wopts["mass_kg"] = mass_kg
    if torque_nm is not None:
        wopts["torque_nm"] = torque_nm
    if "sensor_noise" not in wopts:
        wopts["sensor_noise"] = True
    wenv = TarsEnv(max_steps=int(duration * CTRL_HZ), task="walk", **wopts)
    wenv.reset()                       # initializes standing_z and servo state
    handover(genv, wenv)

    wact = make_act_fn(wdata, wenv)
    obs = wenv.obs()
    x0 = wenv.sim.pose()[0][0]
    loads, done, steps = [], False, 0
    while steps < wenv.max_steps and not done:
        obs, _, done, _ = wenv.step(wact(obs))
        loads.append(wenv.sim.servo_load())
        steps += 1
    pos, _ = wenv.sim.pose()
    out["walk"] = {
        "distance_m": round(float(pos[0] - x0), 3),
        "duration_s": round(steps / CTRL_HZ, 2),
        "survived": bool(not wenv.sim.fallen()),
        "max_servo_load": round(float(max(loads)) if loads else 0.0, 2),
    }
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--getup", type=Path, required=True)
    ap.add_argument("--walk", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--duration", type=float, default=8.0,
                    help="walk seconds after the handover")
    ap.add_argument("--max-getup", type=float, default=8.0,
                    help="give up (no walk) if not upright within this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    for p in (args.getup, args.walk):
        gaps = full_realism_gaps(policy_env_options(
            json.loads(p.read_text())))
        if gaps:
            print(f"WARNING {p.name}: realism gaps: " + "; ".join(gaps),
                  flush=True)
    rows = []
    for ep in range(args.episodes):
        row = run_chain(args.getup, args.walk, args.duration, args.seed + ep,
                        args.max_getup, args.mass, args.torque)
        rows.append(row)
        w = row["walk"]
        walk_txt = (f"walk {w['distance_m']:+.3f} m in {w['duration_s']:.2f} s, "
                    f"{'survived' if w['survived'] else 'fell'}"
                    if w else "walk skipped (not upright)")
        print(f"seed {row['seed']:4d}  getup {'ok' if row['getup']['success'] else 'FAIL'}"
              f"  up {row['getup']['final_up']:+.2f}"
              f"  {row['getup']['time_s']:.2f} s  {walk_txt}", flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
