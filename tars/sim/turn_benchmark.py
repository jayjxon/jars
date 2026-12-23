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
from tars_sim import CTRL_HZ, TarsEnv  # noqa: E402


def benchmark(path: Path, episodes: int, duration: float, seed0: int,
              mass_kg=None, torque_nm=None, roll_torque_nm=None,
              noise: bool = True, reward: str | None = None,
              speed_torque: bool = False, deadband_deg: float = 0.0,
              backlash_deg: float = 0.0, armature=None,
              latency_range=None) -> dict:
    data = json.loads(Path(path).read_text())
    # Replay on the reward the policy was trained on (v4 enables the success
    # stop and its info field); --reward overrides for comparison.
    preset = reward or data.get("reward_preset") or data.get("reward") or "v1"
    env = TarsEnv(max_steps=int(duration * CTRL_HZ), task="turn",
                  sensor_noise=noise, reward_preset=preset,
                  obs_features=data.get("obs_features", "full"),
                  mass_kg=mass_kg, torque_nm=torque_nm,
                  roll_torque_nm=roll_torque_nm, speed_torque=speed_torque,
                  deadband_deg=deadband_deg, backlash_deg=backlash_deg,
                  armature=armature, latency_range=latency_range)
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
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", type=Path)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--duration", type=float, default=8.0,
                    help="max seconds per episode")
    ap.add_argument("--seed", type=int, default=3000,
                    help="episode n uses seed + n, so runs are reproducible")
    ap.add_argument("--reward", choices=["v1", "v2", "v4"], default=None,
                    help="override the reward preset recorded in the policy")
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--roll-torque", type=float, default=None)
    ap.add_argument("--speed-torque", action="store_true")
    ap.add_argument("--deadband", type=float, default=0.0)
    ap.add_argument("--backlash", type=float, default=0.0)
    ap.add_argument("--armature", type=float, default=None)
    ap.add_argument("--latency-range", type=int, nargs=2, default=None)
    ap.add_argument("--noise", action=argparse.BooleanOptionalAction,
                    default=True, help="sensor noise (default: on)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in args.policies:
        row = benchmark(p, args.episodes, args.duration, args.seed,
                        mass_kg=args.mass, torque_nm=args.torque,
                        roll_torque_nm=args.roll_torque, noise=args.noise,
                        reward=args.reward, speed_torque=args.speed_torque,
                        deadband_deg=args.deadband, backlash_deg=args.backlash,
                        armature=args.armature,
                        latency_range=tuple(args.latency_range) if args.latency_range else None)
        rows.append(row)
        succ = ("  success %5.1f%%" % row["success_pct"]
                if row["success_pct"] is not None else "")
        print(f"{row['policy']:34s} yaw {row['yaw_deg_mean']:+7.1f} "
              f"+-{row['yaw_deg_std']:5.1f} deg  |yaw| {row['abs_yaw_deg_mean']:6.1f}  "
              f"dir {row['direction']} {row['direction_consistency_pct']:5.1f}%  "
              f"survive {row['survival_pct']:5.1f}%{succ}  "
              f"drift {row['planar_displacement_m_mean']:.3f} m", flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
