#!/usr/bin/env python3
"""Robustness benchmark for trained policies.

A single eval episode says nothing about whether a policy is real: this runs
many episodes with randomized initial states and sensor noise and reports the
survival rate and the distance distribution, so a lucky policy shows up as
high variance / low survival instead of one good number.

    nix develop .#sim
    python tars/sim/benchmark_policy.py tars/sim/policies/forward_ars16_basic.json
    python tars/sim/benchmark_policy.py tars/sim/policies/retest_t20.json --torque 2.0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_sim import CTRL_HZ, TarsEnv  # noqa: E402


def make_act_fn(data: dict, env: TarsEnv):
    """Same forward pass as run_policy(): linear / phase-binned / MLP."""
    if data.get("kind") == "mlp":
        layers = [(np.array(layer["W"]), np.array(layer["b"]))
                  for layer in data["layers"]]

        obs_mean = np.array(data.get("obs_mean", 0.0))
        obs_std = np.array(data.get("obs_std", 1.0))

        def act(obs):
            x = obs.astype(np.float64)
            if "obs_mean" in data:   # VecNormalize statistics from PPO
                x = np.clip((x - obs_mean) / (obs_std + 1e-8), -10.0, 10.0)
            for i, (W, b) in enumerate(layers):
                x = W @ x + b
                if i < len(layers) - 1:
                    x = np.tanh(x)
            return np.clip(x, -1.0, 1.0)
        return act

    A = np.array(data["A"])
    mean = np.array(data["mean"])
    std = np.array(data["std"])
    bins = max(1, int(data.get("policy_bins", 1)))
    if A.shape[1] != env.obs_dim or A.shape[0] % env.act_dim != 0:
        raise SystemExit(f"policy {A.shape} does not match env "
                         f"{env.act_dim}x{env.obs_dim}")

    def act(obs):
        x = (obs - mean) / (std + 1e-8)
        if bins > 1:
            act_n = A.shape[0] // bins
            ang = (math.atan2(x[-2], x[-1]) + 2 * math.pi) % (2 * math.pi)
            b = min(bins - 1, int(ang / (2 * math.pi / bins)))
            return np.clip(A[b * act_n:(b + 1) * act_n] @ x, -1.0, 1.0)
        return np.clip(A @ x, -1.0, 1.0)
    return act


def benchmark(path: Path, episodes: int, duration: float, seed0: int,
              mass_kg=None, torque_nm=None, roll_torque_nm=None,
              battery_kg=None, noise: bool = True, speed_torque: bool = False,
              deadband_deg: float = 0.0, backlash_deg: float = 0.0,
              armature=None, latency_range=None, friction_range=None,
              softness_range=None) -> dict:
    data = json.loads(Path(path).read_text())
    task = data.get("task", "walk")
    env = TarsEnv(max_steps=int(duration * CTRL_HZ), task=task,
                  sensor_noise=noise,
                  obs_features=data.get("obs_features", "full"),
                  mass_kg=mass_kg, torque_nm=torque_nm,
                  roll_torque_nm=roll_torque_nm, battery_kg=battery_kg,
                  speed_torque=speed_torque, deadband_deg=deadband_deg,
                  backlash_deg=backlash_deg, armature=armature,
                  latency_range=latency_range,
                  friction_range=friction_range,
                  softness_range=softness_range)
    act = make_act_fn(data, env)

    dists, speeds, survived, loads = [], [], [], []
    laterals, yaws, straights = [], [], []
    for ep in range(episodes):
        env.rng = np.random.default_rng(seed0 + ep)
        obs = env.reset(randomize=True)
        x0 = env.sim.pose()[0][0]
        y0 = env.sim.pose()[0][1]
        yaw0 = env.sim.yaw()
        prev_xy = np.array([x0, y0])
        path_len = 0.0
        over70 = 0
        steps = 0
        done = False
        while not done and steps < env.max_steps:
            obs, _, done, _ = env.step(act(obs))
            steps += 1
            over70 += env.sim.servo_load_pct() > 0.7 if hasattr(env.sim, "servo_load_pct") else 0
            cur_xy = env.sim.pose()[0][:2]
            path_len += float(np.hypot(*(cur_xy - prev_xy)))
            prev_xy = cur_xy
        pos = env.sim.pose()[0]
        dists.append(pos[0] - x0)
        laterals.append(pos[1] - y0)
        yaws.append(math.atan2(math.sin(env.sim.yaw() - yaw0),
                               math.cos(env.sim.yaw() - yaw0)))
        straights.append(math.hypot(pos[0] - x0, pos[1] - y0) / max(path_len, 1e-9))
        speeds.append((pos[0] - x0) / (steps / CTRL_HZ))
        # done is also True at the time limit - survival means not fallen
        survived.append(not env.sim.fallen())
        loads.append(over70 / max(steps, 1))

    d = np.array(dists)
    return {"policy": Path(path).name, "episodes": episodes,
            "survival_pct": 100.0 * np.mean(survived),
            "dist_mean": float(d.mean()), "dist_std": float(d.std()),
            "dist_min": float(d.min()), "dist_max": float(d.max()),
            "speed_mean": float(np.mean(speeds)),
            "lateral_mean": float(np.mean(laterals)),
            "lateral_abs_mean": float(np.mean(np.abs(laterals))),
            "yaw_end_deg_mean": float(np.degrees(np.mean(yaws))),
            "yaw_end_abs_mean_deg": float(np.degrees(np.mean(np.abs(yaws)))),
            "straightness_mean": float(np.mean(straights))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", type=Path)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--battery", type=float, default=None,
                    help="override only the battery pack mass in kg")
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--roll-torque", type=float, default=None)
    ap.add_argument("--no-noise", action="store_true",
                    help="keep randomized starts but no sensor noise")
    ap.add_argument("--speed-torque", action="store_true",
                    help="MG996R speed-torque envelope instead of full torque")
    ap.add_argument("--deadband", type=float, default=0.0, metavar="DEG",
                    help="servo deadband in degrees")
    ap.add_argument("--backlash", type=float, default=0.0, metavar="DEG",
                    help="gear backlash in degrees")
    ap.add_argument("--armature", type=float, default=None, metavar="KG_M2",
                    help="joint armature (reflected rotor inertia)")
    ap.add_argument("--latency-range", type=int, nargs=2, default=None,
                    metavar=("MIN", "MAX"),
                    help="per-episode control latency range in control steps")
    ap.add_argument("--friction-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"))
    ap.add_argument("--softness-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in args.policies:
        row = benchmark(p, args.episodes, args.duration, args.seed,
                        mass_kg=args.mass, torque_nm=args.torque,
                        roll_torque_nm=args.roll_torque,
                        battery_kg=args.battery, noise=not args.no_noise,
                        speed_torque=args.speed_torque,
                        deadband_deg=args.deadband,
                        backlash_deg=args.backlash, armature=args.armature,
                        latency_range=tuple(args.latency_range) if args.latency_range else None,
                        friction_range=tuple(args.friction_range) if args.friction_range else None,
                        softness_range=tuple(args.softness_range) if args.softness_range else None)
        rows.append(row)
        print(f"{row['policy']:34s} survive {row['survival_pct']:5.1f}%  "
              f"dist {row['dist_mean']:+.3f} ± {row['dist_std']:.3f} m  "
              f"[min {row['dist_min']:+.3f}, max {row['dist_max']:+.3f}]  "
              f"speed {row['speed_mean']:+.3f} m/s  "
              f"|lat| {row['lateral_abs_mean']:.3f} m  "
              f"|yaw| {row['yaw_end_abs_mean_deg']:.1f}°  "
              f"straight {row['straightness_mean']:.3f}", flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
