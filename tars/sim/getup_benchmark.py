#!/usr/bin/env python3
"""Staged self-righting benchmark over randomized fallen poses.

Each episode starts from a freshly sampled fallen attitude (seeded, see
TarsEnv._reset_fallen): face up, face down, either side, or inverted. The
report is staged rather than one binary:

    0.5  reoriented  - lying stably on the belly/back or rolled onto the feet
    0.7  over_feet   - feet under the COM, a foot carries weight
    0.9  standing    - actually standing: torso near standing height
                       (within 3 cm), up > 0.95, both feet loaded, low root
                       speed, held for 0.5 s. (The old test was only up > 0.9
                       with a foot contact and accepted a robot propped on
                       its torso bottom at z ~0.10 m, half standing height.)

A stage counts only after the condition has held for the required number of
steps in a stable state (not a reset bounce). Episodes are stepped for the
full duration even after success so a policy that falls immediately after
standing is not reported as a success. For every stage the benchmark reports
the success rate and time to reach it, overall and per initial quadrant.

    nix develop .#sim
    python tars/sim/getup_benchmark.py tars/sim/policies/getup_ars.json --episodes 50
    python tars/sim/getup_benchmark.py tars/sim/policies/getup_ppo.mlp.json --torque 2.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_policy import make_act_fn  # noqa: E402
from tars_sim import (CTRL_HZ, GETUP_STAGES, TarsEnv,  # noqa: E402
                      full_realism_gaps, has_surface_dr, policy_env_options)


def _quadrant(roll: float, pitch: float) -> str:
    r = "R+" if roll >= 0 else "R-"
    p = "P+" if pitch >= 0 else "P-"
    return f"{p}{r}"


def _stage_stats(hits, times, episodes: int) -> list[dict]:
    """Per-stage success count/rate and time statistics."""
    out = []
    for (thr, name), hit, ts in zip(GETUP_STAGES, hits, times):
        arr = np.asarray(ts, dtype=float) if ts else np.zeros(0)
        out.append({
            "threshold": thr,
            "name": name,
            "success": int(hit),
            "episodes": episodes,
            "success_pct": 100.0 * hit / max(episodes, 1),
            "time_mean_s": float(arr.mean()) if arr.size else None,
            "time_median_s": float(np.median(arr)) if arr.size else None,
        })
    return out


def benchmark(path: Path, episodes: int, duration: float | None, seed0: int,
              mass_kg=None, torque_nm=None, roll_torque_nm=None,
              noise=None, speed_torque=None, deadband_deg=None,
              backlash_deg=None, armature=None, latency_range=None,
              friction_range=None, softness_range=None, hardware_obs=None,
              height_sensor=None, noise_scale=None, torque_range=None,
              jitter_scale=None) -> dict:
    data = json.loads(Path(path).read_text())
    if duration is None:
        duration = float(data.get("seconds", 8.0))
    opts = policy_env_options(data, {
        "mass_kg": mass_kg, "torque_nm": torque_nm,
        "roll_torque_nm": roll_torque_nm, "speed_torque": speed_torque,
        "deadband_deg": deadband_deg, "backlash_deg": backlash_deg,
        "armature": armature, "latency_range": latency_range,
        "friction_range": friction_range, "softness_range": softness_range,
        "hardware_obs": hardware_obs, "height_sensor": height_sensor,
        "noise_scale": noise_scale,
        "torque_range": torque_range, "jitter_scale": jitter_scale,
    })
    if noise is not None:
        opts["sensor_noise"] = bool(noise)
    elif "sensor_noise" not in opts:
        opts["sensor_noise"] = True
    env = TarsEnv(max_steps=int(round(duration * CTRL_HZ)), task="getup",
                  **opts)
    act = make_act_fn(data, env)

    n_stages = len(GETUP_STAGES)
    stage_hits = [0] * n_stages
    stage_times: list[list[float]] = [[] for _ in range(n_stages)]
    stage_dist = [0] * (n_stages + 1)
    final_up, max_up, init_ups = [], [], []
    final_z, max_z, final_standing, final_height_err = [], [], [], []
    by_quadrant: dict = {}
    for ep in range(episodes):
        env.rng = np.random.default_rng(seed0 + ep)
        obs = env.reset()
        init_ups.append(env.init_up)
        info: dict = {}
        steps = 0
        # Keep stepping for the full duration even after success: a policy
        # that stands for 0.5 s and immediately topples must not look good.
        while steps < env.max_steps:
            obs, _, _done, info = env.step(act(obs))
            steps += 1
        stages = list(info.get("stages", [False] * n_stages))
        times = list(info.get("stage_times", [None] * n_stages))
        stage = int(info.get("stage", 0))
        stage_dist[stage] += 1
        final_up.append(float(info.get("up", 0.0)))
        max_up.append(float(info.get("max_up", 0.0)))
        final_z.append(float(info.get("z", 0.0)))
        max_z.append(float(info.get("max_z", 0.0)))
        final_standing.append(bool(info.get("standing_ok", False)))
        final_height_err.append(abs(float(info.get("z", 0.0))
                                    - env.sim.standing_z))
        q = _quadrant(env.init_roll, env.init_pitch)
        qd = by_quadrant.setdefault(q, {
            "hits": [0] * n_stages, "times": [[] for _ in range(n_stages)],
            "episodes": 0, "max_up": []})
        qd["episodes"] += 1
        qd["max_up"].append(max_up[-1])
        for i, hit in enumerate(stages):
            stage_hits[i] += int(hit)
            if hit and times[i] is not None:
                stage_times[i].append(float(times[i]))
            qd["hits"][i] += int(hit)
            if hit and times[i] is not None:
                qd["times"][i].append(float(times[i]))

    upright_times = stage_times[-1]
    times_arr = np.asarray(upright_times) if upright_times else np.zeros(0)
    stage_rows = _stage_stats(stage_hits, stage_times, episodes)
    return {
        "policy": Path(path).name,
        "episodes": episodes,
        "duration_s": duration,
        # Headline: true standing (stage 3), held for the full 0.5 s.
        "success_pct": stage_rows[-1]["success_pct"],
        "time_to_upright_mean_s": float(times_arr.mean()) if times_arr.size else None,
        "time_to_upright_median_s": float(np.median(times_arr)) if times_arr.size else None,
        "final_up_mean": float(np.mean(final_up)),
        "max_up_mean": float(np.mean(max_up)),
        "final_z_mean": float(np.mean(final_z)),
        "max_z_mean": float(np.mean(max_z)),
        "standing_height_m": float(env.sim.standing_z),
        "final_standing_pct": 100.0 * float(np.mean(final_standing)),
        "final_height_err_mm_mean": 1000.0 * float(np.mean(final_height_err)),
        "init_up_mean": float(np.mean(init_ups)),
        "init_up_min": float(np.min(init_ups)),
        "surface_dr": has_surface_dr(opts),
        "realism_gaps": full_realism_gaps(opts),
        "stages": _stage_stats(stage_hits, stage_times, episodes),
        "stage_distribution": {str(i): stage_dist[i]
                               for i in range(n_stages + 1)},
        "by_quadrant": {
            q: {"episodes": v["episodes"],
                "success": v["hits"][-1],
                "max_up_mean": float(np.mean(v["max_up"])),
                "stages": _stage_stats(v["hits"], v["times"], v["episodes"])}
            for q, v in sorted(by_quadrant.items())},
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", type=Path)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--duration", type=float, default=None,
                    help="max seconds to self-right per episode (default: "
                         "policy's training seconds, else 8.0; do not use "
                         "the old 5 s default for 8 s-trained getup policies)")
    ap.add_argument("--seed", type=int, default=2000,
                    help="episode n uses seed + n, so runs are reproducible")
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--roll-torque", type=float, default=None)
    ap.add_argument("--noise", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored sensor noise (default: policy env_options)")
    ap.add_argument("--speed-torque", action=argparse.BooleanOptionalAction,
                    default=None)
    ap.add_argument("--deadband", type=float, default=None)
    ap.add_argument("--backlash", type=float, default=None)
    ap.add_argument("--armature", type=float, default=None)
    ap.add_argument("--latency-range", type=int, nargs=2, default=None)
    ap.add_argument("--friction-range", type=float, nargs=2, default=None)
    ap.add_argument("--softness-range", type=float, nargs=2, default=None)
    ap.add_argument("--hardware-obs", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored hardware observation masking")
    ap.add_argument("--height-sensor", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="override stored downward height sensor")
    ap.add_argument("--noise-scale", type=float, default=None)
    ap.add_argument("--torque-range", type=float, nargs=2, default=None)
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
                        roll_torque_nm=args.roll_torque, noise=args.noise,
                        speed_torque=args.speed_torque,
                        deadband_deg=args.deadband, backlash_deg=args.backlash,
                        armature=args.armature,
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
        t = row["time_to_upright_mean_s"]
        print(f"{row['policy']:34s} standing {row['success_pct']:5.1f}%  "
              f"time {('%.2f s' % t) if t is not None else '   -  '}  "
              f"final ok {row['final_standing_pct']:5.1f}%  "
              f"final z {row['final_z_mean']:.3f} m (stand "
              f"{row['standing_height_m']:.3f})  max z {row['max_z_mean']:.3f}  "
              f"max up {row['max_up_mean']:+.2f}  "
              f"(init up {row['init_up_mean']:+.2f} "
              f"[{row['init_up_min']:+.2f}, ...])  "
              f"dur {row['duration_s']:.1f}s  "
              f"dr={'yes' if row['surface_dr'] else 'no'}  "
              f"realism={'full' if not row['realism_gaps'] else 'GAPS'}",
              flush=True)
        for s in row["stages"]:
            tm = s["time_mean_s"]
            print(f"    up>={s['threshold']:.1f} {s['name']:10s} "
                  f"{s['success']:3d}/{s['episodes']:<3d} "
                  f"({s['success_pct']:5.1f}%)  "
                  f"time {('%.2f s' % tm) if tm is not None else '   -  '}",
                  flush=True)
        print(f"    final stage distribution "
              f"{row['stage_distribution']}", flush=True)
        for q, v in row["by_quadrant"].items():
            cells = "  ".join(
                f"{s['name']} {s['success']}/{s['episodes']}"
                + (f" @{s['time_mean_s']:.1f}s"
                   if s["time_mean_s"] is not None else "")
                for s in v["stages"])
            print(f"    {q}: {cells}  max up {v['max_up_mean']:+.2f}",
                  flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
