#!/usr/bin/env python3
"""Self-righting benchmark: success rate over randomized fallen poses.

Each episode starts from a freshly sampled fallen attitude (seeded, see
TarsEnv._reset_fallen): face up, face down, either side, or inverted. Reports
the success rate (up-axis > 0.9 for a few consecutive steps), the average
time-to-upright over successful episodes, and a breakdown by initial attitude
so a policy that only handles one quadrant is visible.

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
from tars_sim import CTRL_HZ, TarsEnv  # noqa: E402


def _quadrant(roll: float, pitch: float) -> str:
    r = "R+" if roll >= 0 else "R-"
    p = "P+" if pitch >= 0 else "P-"
    return f"{p}{r}"


def benchmark(path: Path, episodes: int, duration: float, seed0: int,
              mass_kg=None, torque_nm=None, roll_torque_nm=None,
              noise: bool = False) -> dict:
    data = json.loads(Path(path).read_text())
    env = TarsEnv(max_steps=int(duration * CTRL_HZ), task="getup",
                  sensor_noise=noise,
                  obs_features=data.get("obs_features", "roll"),
                  mass_kg=mass_kg, torque_nm=torque_nm,
                  roll_torque_nm=roll_torque_nm)
    act = make_act_fn(data, env)

    successes, times, final_up, init_ups = [], [], [], []
    by_quadrant: dict = {}
    for ep in range(episodes):
        env.rng = np.random.default_rng(seed0 + ep)
        obs = env.reset()
        init_ups.append(env.init_up)
        info: dict = {}
        steps = 0
        while steps < env.max_steps:
            obs, _, done, info = env.step(act(obs))
            steps += 1
            if done:
                break
        ok = bool(info.get("success"))
        successes.append(ok)
        final_up.append(float(info.get("up", 0.0)))
        if ok:
            times.append(steps / CTRL_HZ)
        q = _quadrant(env.init_roll, env.init_pitch)
        hit = by_quadrant.setdefault(q, [0, 0])
        hit[0] += int(ok)
        hit[1] += 1

    times_arr = np.asarray(times) if times else np.zeros(0)
    return {
        "policy": Path(path).name,
        "episodes": episodes,
        "success_pct": 100.0 * float(np.mean(successes)),
        "time_to_upright_mean_s": float(times_arr.mean()) if times else None,
        "time_to_upright_median_s": float(np.median(times_arr)) if times else None,
        "final_up_mean": float(np.mean(final_up)),
        "init_up_mean": float(np.mean(init_ups)),
        "init_up_min": float(np.min(init_ups)),
        "by_quadrant": {q: {"success": v[0], "episodes": v[1]}
                        for q, v in sorted(by_quadrant.items())},
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", type=Path)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--duration", type=float, default=5.0,
                    help="max seconds to self-right per episode")
    ap.add_argument("--seed", type=int, default=2000,
                    help="episode n uses seed + n, so runs are reproducible")
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--roll-torque", type=float, default=None)
    ap.add_argument("--noise", action="store_true", help="add sensor noise")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in args.policies:
        row = benchmark(p, args.episodes, args.duration, args.seed,
                        mass_kg=args.mass, torque_nm=args.torque,
                        roll_torque_nm=args.roll_torque, noise=args.noise)
        rows.append(row)
        t = row["time_to_upright_mean_s"]
        print(f"{row['policy']:34s} success {row['success_pct']:5.1f}%  "
              f"time {('%.2f s' % t) if t is not None else '   -  '}  "
              f"final up {row['final_up_mean']:+.2f}  "
              f"(init up {row['init_up_mean']:+.2f} "
              f"[{row['init_up_min']:+.2f}, ...])", flush=True)
        for q, v in row["by_quadrant"].items():
            print(f"    {q}: {v['success']}/{v['episodes']}", flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
