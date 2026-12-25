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
from tars_sim import (CTRL_HZ, TarsEnv, full_realism_gaps,  # noqa: E402
                       has_surface_dr, policy_env_options)


def make_act_fn(data: dict, env: TarsEnv):
    """Same forward pass as run_policy(): linear / phase-binned / MLP.

    A policy may also carry a ``settle_rule`` (hybrid getup controller):
    whenever the observed IMU attitude is nearly upright, override the network
    with neutral actions for ``hold_steps`` ticks so splayed loaded legs pull
    the torso to standing. The counter resets with the episode (env.n_steps).
    """
    if data.get("kind") == "mlp":
        layers = [(np.array(layer["W"]), np.array(layer["b"]))
                  for layer in data["layers"]]

        obs_mean = np.array(data.get("obs_mean", 0.0))
        obs_std = np.array(data.get("obs_std", 1.0))

        def base_act(obs):
            x = obs.astype(np.float64)
            if "obs_mean" in data:   # VecNormalize statistics from PPO
                x = np.clip((x - obs_mean) / (obs_std + 1e-8), -10.0, 10.0)
            for i, (W, b) in enumerate(layers):
                x = W @ x + b
                if i < len(layers) - 1:
                    x = np.tanh(x)
            return np.clip(x, -1.0, 1.0)
    else:
        A = np.array(data["A"])
        mean = np.array(data["mean"])
        std = np.array(data["std"])
        bins = max(1, int(data.get("policy_bins", 1)))
        if A.shape[1] != env.obs_dim or A.shape[0] % env.act_dim != 0:
            raise SystemExit(f"policy {A.shape} does not match env "
                             f"{env.act_dim}x{env.obs_dim}")

        def base_act(obs):
            x = (obs - mean) / (std + 1e-8)
            if bins > 1:
                act_n = A.shape[0] // bins
                ang = (math.atan2(x[-2], x[-1]) + 2 * math.pi) % (2 * math.pi)
                b = min(bins - 1, int(ang / (2 * math.pi / bins)))
                return np.clip(A[b * act_n:(b + 1) * act_n] @ x, -1.0, 1.0)
            return np.clip(A @ x, -1.0, 1.0)

    rule = data.get("settle_rule") or {}
    if not rule:
        return base_act
    up_th = float(rule.get("up_threshold", 0.99))
    hold = max(1, int(rule.get("hold_steps", 50)))
    state = {"left": 0, "last": None}

    def act(obs):
        n = int(getattr(env, "n_steps", 0))
        if state["last"] is None or n < state["last"]:
            state["left"] = 0
        state["last"] = n
        if state["left"] > 0:
            state["left"] -= 1
            return np.zeros(env.act_dim)
        # Getup layouts keep pitch at [1] and roll at [3] (obs_features roll/full)
        up_est = math.cos(float(obs[1])) * math.cos(float(obs[3]))
        if up_est > up_th:
            state["left"] = hold - 1
            return np.zeros(env.act_dim)
        return base_act(obs)
    return act

def benchmark(path: Path, episodes: int, duration: float, seed0: int,
              mass_kg=None, torque_nm=None, roll_torque_nm=None,
              battery_kg=None, noise=None, speed_torque=None,
              deadband_deg=None, backlash_deg=None, armature=None,
              latency_range=None, friction_range=None, softness_range=None,
              hardware_obs=None, height_sensor=None, noise_scale=None,
              torque_range=None, jitter_scale=None) -> dict:
    """Benchmark one policy in its recorded environment (unless overridden).

    ``None`` means "use the policy JSON's env_options".  Nothing defaults to
    the easier ideal-servo/full-torque world just because a CLI flag was
    forgotten; the benchmark also reports any full-realism gap explicitly.
    Sensor noise is the one legacy fallback: old policies did not record it,
    and the standard benchmark has always been noisy.
    """
    data = json.loads(Path(path).read_text())
    task = data.get("task", "walk")
    opts = policy_env_options(data, {
        "mass_kg": mass_kg, "torque_nm": torque_nm,
        "roll_torque_nm": roll_torque_nm, "battery_kg": battery_kg,
        "speed_torque": speed_torque, "deadband_deg": deadband_deg,
        "backlash_deg": backlash_deg, "armature": armature,
        "latency_range": latency_range, "friction_range": friction_range,
        "softness_range": softness_range, "hardware_obs": hardware_obs,
        "height_sensor": height_sensor,
        "noise_scale": noise_scale, "torque_range": torque_range,
        "jitter_scale": jitter_scale,
    })
    if noise is not None:
        opts["sensor_noise"] = bool(noise)
    elif "sensor_noise" not in opts:
        opts["sensor_noise"] = True
    env = TarsEnv(max_steps=int(round(duration * CTRL_HZ)), task=task, **opts)
    act = make_act_fn(data, env)

    dists, speeds, survived, loads = [], [], [], []
    laterals, yaws, straights = [], [], []
    slips, pitch_abs, roll_abs, zerr, torque_sq = [], [], [], [], []
    fr_mean, fr_max, slip_over = [], [], []
    limits = np.maximum(np.abs(env.sim.model.actuator_forcerange[:, 0]), 1e-6)
    for ep in range(episodes):
        env.rng = np.random.default_rng(seed0 + ep)
        obs = env.reset(randomize=True)
        x0 = env.sim.pose()[0][0]
        y0 = env.sim.pose()[0][1]
        yaw0 = env.sim.yaw()
        prev_xy = np.array([x0, y0])
        path_len = 0.0
        over70 = 0.0
        ep_slips, ep_pitch, ep_roll, ep_zerr, ep_tsq = [], [], [], [], []
        ep_fr_mean, ep_fr_max = [], []
        steps = 0
        done = False
        while not done and steps < env.max_steps:
            obs, _, done, _ = env.step(act(obs))
            steps += 1
            pos_step, pitch_step = env.sim.pose()
            over70 += float(env.sim.servo_load() > 0.7)
            cur_xy = pos_step[:2]
            path_len += float(np.hypot(*(cur_xy - prev_xy)))
            prev_xy = cur_xy
            ep_slips.append(env.sim.foot_slip())
            ep_pitch.append(abs(pitch_step))
            ep_roll.append(abs(env.sim.roll()))
            ep_zerr.append(abs(pos_step[2] - env.sim.standing_z))
            fm, fx = env.sim.foot_friction_ratio()
            ep_fr_mean.append(fm)
            ep_fr_max.append(fx)
            tr = np.abs(env.sim.data.actuator_force) / limits
            ep_tsq.append(float(np.sum(np.minimum(tr, 1.0) ** 2)))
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
        slips.append(float(np.mean(ep_slips)) if ep_slips else 0.0)
        slip_over.append(float(np.mean(np.asarray(ep_slips) > 0.05))
                          if ep_slips else 0.0)
        pitch_abs.append(float(np.mean(ep_pitch)) if ep_pitch else 0.0)
        roll_abs.append(float(np.mean(ep_roll)) if ep_roll else 0.0)
        zerr.append(float(np.mean(ep_zerr)) if ep_zerr else 0.0)
        torque_sq.append(float(np.mean(ep_tsq)) if ep_tsq else 0.0)
        fr_mean.append(float(np.mean(ep_fr_mean)) if ep_fr_mean else 0.0)
        fr_max.append(float(np.max(ep_fr_max)) if ep_fr_max else 0.0)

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
            "straightness_mean": float(np.mean(straights)),
            "servo_over70_pct": 100.0 * float(np.mean(loads)),
            "slip_mean_m_s": float(np.mean(slips)),
            "slip_over_05_frac": float(np.mean(slip_over)),
            "friction_ratio_mean": float(np.mean(fr_mean)),
            "friction_ratio_max": float(np.max(fr_max)),
            "pitch_abs_mean_deg": float(np.degrees(np.mean(pitch_abs))),
            "roll_abs_mean_deg": float(np.degrees(np.mean(roll_abs))),
            "height_err_mean_mm": 1000.0 * float(np.mean(zerr)),
            "torque_sq_mean": float(np.mean(torque_sq)),
            "surface_dr": has_surface_dr(opts),
            "realism_gaps": full_realism_gaps(opts)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", type=Path)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--battery", type=float, default=None,
                    help="override only the battery pack mass in kg")
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--roll-torque", type=float, default=None)
    ap.add_argument("--noise", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored sensor noise (default: policy env_options)")
    ap.add_argument("--speed-torque", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored MG996R speed-torque envelope")
    ap.add_argument("--deadband", type=float, default=None, metavar="DEG",
                    help="override stored servo deadband in degrees")
    ap.add_argument("--backlash", type=float, default=None, metavar="DEG",
                    help="override stored gear backlash in degrees")
    ap.add_argument("--armature", type=float, default=None, metavar="KG_M2",
                    help="override stored joint armature (reflected inertia)")
    ap.add_argument("--latency-range", type=int, nargs=2, default=None,
                    metavar=("MIN", "MAX"),
                    help="override stored per-episode control latency steps")
    ap.add_argument("--friction-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"))
    ap.add_argument("--softness-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"))
    ap.add_argument("--hardware-obs", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored hardware observation masking; "
                         "--hardware-obs checks the sim-to-real zeroed-channel gap")
    ap.add_argument("--height-sensor", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored downward height sensor (needed by "
                         "getup policies); --no-height-sensor audits the gap")
    ap.add_argument("--noise-scale", type=float, default=None)
    ap.add_argument("--torque-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"))
    ap.add_argument("--jitter-scale", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = []
    if args.episodes < 100:
        print(f"WARNING: --episodes {args.episodes} < 100 is noisy; decisions "
              "require >=100 episodes", flush=True)
    for p in args.policies:
        row = benchmark(p, args.episodes, args.duration, args.seed,
                        mass_kg=args.mass, torque_nm=args.torque,
                        roll_torque_nm=args.roll_torque,
                        battery_kg=args.battery, noise=args.noise,
                        speed_torque=args.speed_torque,
                        deadband_deg=args.deadband,
                        backlash_deg=args.backlash, armature=args.armature,
                        latency_range=tuple(args.latency_range) if args.latency_range else None,
                        friction_range=tuple(args.friction_range) if args.friction_range else None,
                        softness_range=tuple(args.softness_range) if args.softness_range else None,
                        hardware_obs=args.hardware_obs,
                        height_sensor=args.height_sensor,
                        noise_scale=args.noise_scale,
                        torque_range=tuple(args.torque_range) if args.torque_range else None,
                        jitter_scale=args.jitter_scale)
        rows.append(row)
        if row["realism_gaps"]:
            print(f"WARNING {row['policy']}: full-realism gaps: "
                  + "; ".join(row["realism_gaps"]), flush=True)
        print(f"{row['policy']:34s} survive {row['survival_pct']:5.1f}%  "
              f"dist {row['dist_mean']:+.3f} ± {row['dist_std']:.3f} m  "
              f"[min {row['dist_min']:+.3f}, max {row['dist_max']:+.3f}]  "
              f"speed {row['speed_mean']:+.3f} m/s  "
              f"|lat| {row['lateral_abs_mean']:.3f} m  "
              f"|yaw| {row['yaw_end_abs_mean_deg']:.1f}°  "
              f"straight {row['straightness_mean']:.3f}  "
              f"over70 {row['servo_over70_pct']:.0f}%  "
              f"slip {row['slip_mean_m_s']:.3f} m/s "
              f"({100 * row['slip_over_05_frac']:.0f}% >5cm/s)  "
              f"fr {row['friction_ratio_mean']:.2f}/{row['friction_ratio_max']:.2f}  "
              f"|pitch| {row['pitch_abs_mean_deg']:.1f}°  "
              f"|roll| {row['roll_abs_mean_deg']:.1f}°  "
              f"torque2 {row['torque_sq_mean']:.2f}  "
              f"dr={'yes' if row['surface_dr'] else 'no'}  "
              f"realism={'full' if not row['realism_gaps'] else 'GAPS'}",
              flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
