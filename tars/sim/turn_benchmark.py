#!/usr/bin/env python3
"""Turn benchmark: how far a policy turns, in which direction, and whether it stays up.

Replays a policy in ``task="turn"`` for many seeded episodes with sensor noise
(the IMU bias + white noise the real robot has), and reports:

  * total yaw change (deg), signed mean +- std, and |yaw| mean,
  * the dominant direction and the signed direction consistency (fraction of
    episodes that agree with it) - a policy that turns sometimes left and
    sometimes right is not a turn policy even if the mean looks fine,
  * survival % (episode ended without falling; a v4 success counts as
    survived), success % when the reward preset reports it,
  * planar displacement from the start (turning should not walk away).

    nix develop .#sim
    python tars/sim/turn_benchmark.py tars/sim/policies/ppo_turn_v4.mlp.json
    python tars/sim/turn_benchmark.py tars/sim/policies/ppo_turn2_t20.mlp.json --episodes 50
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_policy import make_act_fn  # noqa: E402
from tars_sim import (CTRL_HZ, TarsEnv, full_realism_gaps,  # noqa: E402
                      has_surface_dr, policy_env_options)


def benchmark(path: Path, episodes: int, duration: float, seed0: int,
              mass_kg=None, torque_nm=None, roll_torque_nm=None,
              noise=None, reward: str | None = None,
              speed_torque=None, deadband_deg=None, backlash_deg=None,
              armature=None, latency_range=None, friction_range=None,
              softness_range=None, hardware_obs=None, noise_scale=None,
              torque_range=None, jitter_scale=None) -> dict:
    data = json.loads(Path(path).read_text())
    opts = policy_env_options(data, {
        "mass_kg": mass_kg, "torque_nm": torque_nm,
        "roll_torque_nm": roll_torque_nm, "speed_torque": speed_torque,
        "deadband_deg": deadband_deg, "backlash_deg": backlash_deg,
        "armature": armature, "latency_range": latency_range,
        "friction_range": friction_range, "softness_range": softness_range,
        "hardware_obs": hardware_obs, "reward_preset": reward,
        "noise_scale": noise_scale, "torque_range": torque_range,
        "jitter_scale": jitter_scale,
    })
    if noise is not None:
        opts["sensor_noise"] = bool(noise)
    elif "sensor_noise" not in opts:
        opts["sensor_noise"] = True
    env = TarsEnv(max_steps=int(round(duration * CTRL_HZ)), task="turn",
                  **opts)
    act = make_act_fn(data, env)

    yaws, survived, success, drift = [], [], [], []
    for ep in range(episodes):
        env.rng = np.random.default_rng(seed0 + ep)
        obs = env.reset()
        yaw0 = env.sim.yaw()
        xy0 = env.sim.pose()[0][:2].copy()
        info: dict = {}
        while env.n_steps < env.max_steps:
            obs, _, done, info = env.step(act(obs))
            if done:
                break
        pos = env.sim.pose()[0]
        yaws.append(math.degrees(math.atan2(
            math.sin(env.sim.yaw() - yaw0),
            math.cos(env.sim.yaw() - yaw0))))
        survived.append(not env.sim.fallen())
        drift.append(float(np.hypot(*(pos[:2] - xy0))))
        if "success" in info:
            success.append(bool(info["success"]))

    y = np.asarray(yaws)
    signs = np.sign(np.round(y, 6))
    n_pos, n_neg = int((signs > 0).sum()), int((signs < 0).sum())
    dominant = "+" if n_pos >= n_neg else "-"
    nonzero = max(1, n_pos + n_neg)
    preset = opts.get("reward_preset", "v1")
    return {
        "policy": Path(path).name,
        "reward": preset,
        "episodes": episodes,
        "yaw_deg_mean": round(float(y.mean()), 1),
        "yaw_deg_std": round(float(y.std()), 1),
        "abs_yaw_deg_mean": round(float(np.abs(y).mean()), 1),
        "direction": dominant,
        "direction_consistency_pct": round(
            100.0 * max(n_pos, n_neg) / nonzero, 1),
        "survival_pct": round(100.0 * float(np.mean(survived)), 1),
        "success_pct": (round(100.0 * float(np.mean(success)), 1)
                        if success else None),
        "planar_displacement_m_mean": round(float(np.mean(drift)), 3),
        "planar_displacement_m_max": round(float(np.max(drift)), 3),
        "surface_dr": has_surface_dr(opts),
        "realism_gaps": full_realism_gaps(opts),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", type=Path)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--duration", type=float, default=8.0,
                    help="max seconds per episode")
    ap.add_argument("--seed", type=int, default=3000,
                    help="episode n uses seed + n, so runs are reproducible")
    ap.add_argument("--reward", choices=["v1", "v2", "v4"], default=None,
                    help="override the reward preset recorded in the policy")
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--roll-torque", type=float, default=None)
    ap.add_argument("--speed-torque", action=argparse.BooleanOptionalAction,
                    default=None)
    ap.add_argument("--deadband", type=float, default=None)
    ap.add_argument("--backlash", type=float, default=None)
    ap.add_argument("--armature", type=float, default=None)
    ap.add_argument("--latency-range", type=int, nargs=2, default=None)
    ap.add_argument("--friction-range", type=float, nargs=2, default=None)
    ap.add_argument("--softness-range", type=float, nargs=2, default=None)
    ap.add_argument("--hardware-obs", action=argparse.BooleanOptionalAction,
                    default=None)
    ap.add_argument("--noise-scale", type=float, default=None)
    ap.add_argument("--torque-range", type=float, nargs=2, default=None)
    ap.add_argument("--jitter-scale", type=float, default=None)
    ap.add_argument("--noise", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored sensor noise (default: on if unrecorded)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = []
    if args.episodes < 100:
        print(f"WARNING: --episodes {args.episodes} < 100 is noisy; decisions "
              "require >=100 episodes", flush=True)
    for p in args.policies:
        row = benchmark(p, args.episodes, args.duration, args.seed,
                        mass_kg=args.mass, torque_nm=args.torque,
                        roll_torque_nm=args.roll_torque, noise=args.noise,
                        reward=args.reward, speed_torque=args.speed_torque,
                        deadband_deg=args.deadband, backlash_deg=args.backlash,
                        armature=args.armature,
                        latency_range=tuple(args.latency_range) if args.latency_range else None,
                        friction_range=tuple(args.friction_range) if args.friction_range else None,
                        softness_range=tuple(args.softness_range) if args.softness_range else None,
                        hardware_obs=args.hardware_obs,
                        noise_scale=args.noise_scale,
                        torque_range=tuple(args.torque_range) if args.torque_range else None,
                        jitter_scale=args.jitter_scale)
        rows.append(row)
        if row["realism_gaps"]:
            print(f"WARNING {row['policy']}: full-realism gaps: "
                  + "; ".join(row["realism_gaps"]), flush=True)
        succ = ("  success %5.1f%%" % row["success_pct"]
                if row["success_pct"] is not None else "")
        print(f"{row['policy']:34s} yaw {row['yaw_deg_mean']:+7.1f} "
              f"+-{row['yaw_deg_std']:5.1f} deg  |yaw| {row['abs_yaw_deg_mean']:6.1f}  "
              f"dir {row['direction']} {row['direction_consistency_pct']:5.1f}%  "
              f"survive {row['survival_pct']:5.1f}%{succ}  "
              f"drift {row['planar_displacement_m_mean']:.3f} m  "
              f"dr={'yes' if row['surface_dr'] else 'no'}  "
              f"realism={'full' if not row['realism_gaps'] else 'GAPS'}",
              flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
