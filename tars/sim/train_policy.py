#!/usr/bin/env python3
"""Train a walking policy with Augmented Random Search (ARS).

ARS is a simple, strong RL algorithm for locomotion: a linear policy,
finite-difference gradient estimates, no framework needed.

    nix develop .#sim
    python tars/sim/train_policy.py --iterations 60
    python tars/sim/tars_sim.py --policy tars/sim/policies/forward_ars.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_sim import CTRL_HZ, TarsEnv  # noqa: E402

HERE = Path(__file__).resolve().parent


def policy_action(A, mean, std, obs, bins=1):
    """Linear action, or one linear map per gait-phase bin (a cheap CPG)."""
    x = (obs - mean) / (std + 1e-8)
    if bins > 1:
        act = A.shape[0] // bins
        ang = (math.atan2(x[-2], x[-1]) + 2 * math.pi) % (2 * math.pi)
        b = min(bins - 1, int(ang / (2 * math.pi / bins)))
        A = A[b * act:(b + 1) * act]
    return np.clip(A @ x, -1.0, 1.0)


# One env per worker process, built by the initializer (MuJoCo objects don't
# pickle). Rollouts are independent, so this scales nearly linearly.
_WORKER_ENV = None


def _init_worker(cfg):
    global _WORKER_ENV
    _WORKER_ENV = TarsEnv(max_steps=cfg["steps"], task=cfg["task"],
                         sensor_noise=cfg["sensor_noise"],
                         randomize=cfg["randomize"], mass_kg=cfg["mass"],
                         torque_nm=cfg["torque"], reward_preset=cfg["reward"],
                         obs_feedback=cfg["obs_feedback"],
                         obs_features=cfg["obs"],
                         roll_torque_nm=cfg["roll_torque"],
                         seed=os.getpid() % 100000)


def _worker_rollout(job):
    A, mean, std, seed, bins, fallen_max_up = job
    A, mean, std = (np.asarray(v) for v in (A, mean, std))
    if fallen_max_up is not None:
        _WORKER_ENV.set_fallen_max_up(fallen_max_up)
    _WORKER_ENV.rng = np.random.default_rng(seed)   # reproducible per job
    return rollout(_WORKER_ENV, A, mean, std, _WORKER_ENV.max_steps, bins)


def curriculum_max_up(spec, it: int, iterations: int) -> float | None:
    """fallen_max_up for iteration ``it``: START -> END over ANNEAL_FRAC.

    ``spec`` is (START, END, ANNEAL_FRAC) or None (no curriculum). START is a
    larger (easier) up-axis bound, END the full-difficulty bound.
    """
    if not spec:
        return None
    start, end, frac = spec
    span = max(1e-9, iterations * frac)
    t = min(1.0, max(0.0, it / span))
    return start + (end - start) * t


def rollout(env, A, mean, std, steps, bins=1):
    obs = env.reset(randomize=env.randomize)
    total = 0.0
    for _ in range(steps):
        obs, reward, done, _ = env.step(policy_action(A, mean, std, obs, bins))
        total += reward
        if done:
            break
    return total


def obs_stats(env, episodes, steps, rng):
    samples = []
    for _ in range(episodes):
        obs = env.reset()
        for _ in range(steps):
            obs, _, done, _ = env.step(rng.uniform(-1, 1, env.act_dim))
            samples.append(obs)
            if done:
                break
    data = np.array(samples)
    return data.mean(axis=0), data.std(axis=0) + 1e-8


def evaluate(env, A, mean, std, steps, episodes=3, bins=1):
    """Same perturbation sequence every call, so scores are comparable.

    Returns (metric, success/survival rate, speed or time-to-upright).
    For getup the metric is the final up-axis, the rate is the success rate
    and the third value is the mean time to upright over successful episodes.
    """
    rng = np.random.default_rng(1234)
    task = getattr(env, "task", "walk")
    turn = task == "turn"
    getup = task == "getup"
    metrics, survived, speeds, times = [], [], [], []
    for _ in range(episodes):
        obs = env.reset(randomize=env.randomize, rng=rng)
        x0 = env.sim.pose()[0][0]
        yaw0 = env.sim.yaw()
        elapsed = 0
        info: dict = {}
        for k in range(steps):
            obs, _, done, info = env.step(policy_action(A, mean, std, obs, bins))
            elapsed = k + 1
            if done:
                break
        if getup:
            metrics.append(float(info.get("up", 0.0)))
            survived.append(1.0 if info.get("success") else 0.0)
            if info.get("success"):
                times.append(elapsed / CTRL_HZ)
            continue
        if turn:
            m = math.degrees(math.atan2(math.sin(env.sim.yaw() - yaw0),
                                       math.cos(env.sim.yaw() - yaw0)))
        else:
            m = env.sim.pose()[0][0] - x0
        metrics.append(m)
        survived.append(not env.sim.fallen())
        speeds.append(m / (elapsed / CTRL_HZ))
    speed = float(np.mean(times)) if getup and times else (
        0.0 if getup else float(np.mean(speeds)))
    return float(np.mean(metrics)), float(np.mean(survived)), speed


def export_header(path, A, mean, std):
    rows = ",\n  ".join(
        "{" + ", ".join(f"{v:.6f}f" for v in row) + "}" for row in A)
    mean_s = ", ".join(f"{v:.6f}f" for v in mean)
    std_s = ", ".join(f"{v:.6f}f" for v in std)
    path.write_text(f"""// Auto-generated by tars/sim/train_policy.py - do not edit.
// Linear walking policy trained with ARS in MuJoCo.
// action = clip(A * (obs - mean) / std, -1, 1)
constexpr int POLICY_OBS = {A.shape[1]};
constexpr int POLICY_ACT = {A.shape[0]};
const float POLICY_A[POLICY_ACT][POLICY_OBS] = {{
  {rows}
}};
const float POLICY_MEAN[POLICY_OBS] = {{{mean_s}}};
const float POLICY_STD[POLICY_OBS] = {{{std_s}}};
""")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--directions", type=int, default=8, help="rollouts per direction")
    ap.add_argument("--top", type=int, default=4, help="directions used for the update")
    ap.add_argument("--step", type=float, default=0.02, help="learning rate")
    ap.add_argument("--noise", type=float, default=0.03, help="exploration noise")
    ap.add_argument("--seconds", type=float, default=6.0, help="episode length")
    ap.add_argument("--task", choices=["walk", "turn", "getup"], default="walk",
                    help="reward: forward distance, yaw change, or self-right "
                         "from a random fallen pose")
    ap.add_argument("--sensor-noise", action="store_true",
                    help="IMU bias drift + white noise on observations")
    ap.add_argument("--no-randomize", action="store_true",
                    help="no initial-state jitter (clean feasibility run)")
    ap.add_argument("--mass", type=float, default=None,
                    help="override total mass in kg (lighter build)")
    ap.add_argument("--torque", type=float, default=None,
                    help="override hip/leg servo torque in Nm (stronger servos)")
    ap.add_argument("--roll-torque", type=float, default=None,
                    help="override only the two hip-roll servos' torque in Nm")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel rollout processes (1 = sequential)")
    ap.add_argument("--policy-bins", type=int, default=1,
                    help="phase-indexed policy: one linear map per gait-phase bin")
    ap.add_argument("--reward", choices=["v1", "v2", "v4"], default="v1",
                    help="v2 = lower forward weight, bigger alive/fall terms, "
                         "smoothness penalty; v4 = turn only: bounded yaw-rate "
                         "tracking (0.8 rad/s) toward 90 deg with balance "
                         "pressure and a success stop")
    ap.add_argument("--no-feedback", action="store_true",
                    help="observations use commanded angles only (test encoder value)")
    ap.add_argument("--init", type=Path, default=None,
                    help="warm-start A from a previous policy JSON")
    ap.add_argument("--obs", choices=["basic", "roll", "full"], default="full",
                    help="observation set: basic=state only, roll adds it, full adds contacts")
    ap.add_argument("--getup-curriculum", type=float, nargs=3, default=None,
                    metavar=("START", "END", "ANNEAL_FRAC"),
                    help="getup only: anneal fallen_max_up from START (easy, "
                         "near-upright poses) to END over the first "
                         "ANNEAL_FRAC of iterations, e.g. 0.8 0.3 0.4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>.ckpt.json (policy, best policy, RNG state)")
    ap.add_argument("--ckpt-every", type=int, default=25,
                    help="save a checkpoint every N iterations")
    ap.add_argument("--out", type=Path, default=HERE / "policies" / "forward_ars.json")
    ap.add_argument("--header", type=Path, default=None,
                    help="also export a C header for the firmware")
    args = ap.parse_args()

    print("WARNING: train_policy.py (ARS) has no full-realism servo/DR/"
          "hardware-obs flags; its policies are ablations and will report "
          "realism gaps. Use ppo_train.py --hardware-obs ... for deployment "
          "policies.", flush=True)
    rng = np.random.default_rng(args.seed)
    steps = int(args.seconds * CTRL_HZ)
    env = TarsEnv(max_steps=steps, task=args.task,
                  sensor_noise=args.sensor_noise,
                  randomize=not args.no_randomize,
                  mass_kg=args.mass, torque_nm=args.torque,
                  reward_preset=args.reward,
                  obs_features=args.obs,
                  roll_torque_nm=args.roll_torque,
                  obs_feedback="commanded" if args.no_feedback else "measured")
    curriculum = args.getup_curriculum if args.task == "getup" else None
    if args.getup_curriculum and args.task != "getup":
        print("--getup-curriculum only applies to --task getup; ignored",
              flush=True)
    if curriculum:
        env.set_fallen_max_up(curriculum[0])
    unit = "deg" if args.task == "turn" else ("up" if args.task == "getup" else "m")

    bins = max(1, args.policy_bins)
    ckpt_path = args.out.with_suffix(".ckpt.json")
    start_it = 0
    if args.resume and ckpt_path.exists():
        ck = json.loads(ckpt_path.read_text())
        A = np.array(ck["A"])
        mean, std = np.array(ck["mean"]), np.array(ck["std"])
        best_A = np.array(ck["best_A"])
        best_key = tuple(ck["best_key"])
        start_it = int(ck["iteration"]) + 1
        if "rng_state" in ck:
            rng.bit_generator.state = ck["rng_state"]
        print(f"resumed {ckpt_path} at iteration {start_it}", flush=True)
    else:
        if args.resume:
            print(f"no checkpoint at {ckpt_path}; starting fresh", flush=True)
        mean, std = obs_stats(env, episodes=4, steps=steps, rng=rng)
        A = np.zeros((env.act_dim * bins, env.obs_dim))
        if args.init:
            prev = json.loads(Path(args.init).read_text())
            A_prev = np.array(prev["A"])
            rows = min(A.shape[0], A_prev.shape[0])
            cols = min(A.shape[1], A_prev.shape[1])
            A[:rows, :cols] = A_prev[:rows, :cols]
            print(f"warm start from {args.init} ({rows}x{cols})", flush=True)
        best_A, best_key = A.copy(), (-1.0, -1e9)   # (survival rate, distance)

    cfg = {"steps": steps, "task": args.task, "sensor_noise": args.sensor_noise,
           "randomize": not args.no_randomize, "mass": args.mass,
           "torque": args.torque, "reward": args.reward, "obs": args.obs,
           "roll_torque": args.roll_torque,
           "obs_feedback": "commanded" if args.no_feedback else "measured"}
    pool = (ProcessPoolExecutor(max_workers=args.workers,
                                initializer=_init_worker, initargs=(cfg,))
            if args.workers > 1 else None)

    for it in range(start_it, args.iterations):
        # Curriculum is applied per iteration: workers get it with each job,
        # the sequential env and the evaluator use it directly.
        max_up = curriculum_max_up(curriculum, it, args.iterations)
        if max_up is not None:
            env.set_fallen_max_up(max_up)
        deltas = [rng.standard_normal(A.shape) for _ in range(args.directions)]
        if pool:
            jobs = []
            for j, d in enumerate(deltas):
                seed = args.seed * 100000 + it * 1000 + j
                # common random numbers: both sides see the same perturbation
                jobs.append(((A + args.noise * d).tolist(), mean.tolist(),
                             std.tolist(), seed, bins, max_up))
                jobs.append(((A - args.noise * d).tolist(), mean.tolist(),
                             std.tolist(), seed, bins, max_up))
            results = list(pool.map(_worker_rollout, jobs))
            r_pos, r_neg = results[0::2], results[1::2]
        else:
            r_pos, r_neg = [], []
            for j, d in enumerate(deltas):
                seed = args.seed * 100000 + it * 1000 + j
                env.rng = np.random.default_rng(seed)
                r_pos.append(rollout(env, A + args.noise * d, mean, std, steps, bins))
                env.rng = np.random.default_rng(seed)
                r_neg.append(rollout(env, A - args.noise * d, mean, std, steps, bins))

        scores = np.maximum(r_pos, r_neg)
        order = np.argsort(scores)[-args.top:]
        top_rewards = scores[order]
        scale = top_rewards.std() or 1.0
        grad = sum((r_pos[i] - r_neg[i]) * deltas[i] for i in order)
        A += args.step * grad / (args.top * scale)

        mean_score = float(scores[order].mean())
        if it % 5 == 0 or it == args.iterations - 1:
            dist, surv, speed = evaluate(env, A, mean, std, steps, bins=bins)
            key = (surv, dist)
            if key > best_key:
                best_key, best_A = key, A.copy()
            if args.task == "getup":
                print(f"iter {it:3d}  train {mean_score:8.2f}  "
                      f"eval up {dist:5.2f}  success {surv:.0%}  "
                      f"time {speed:5.2f} s", flush=True)
            else:
                print(f"iter {it:3d}  train {mean_score:8.2f}  "
                      f"eval {dist:7.2f} {unit}  {speed:6.2f} {unit}/s  survived {surv:.0%}",
                      flush=True)

        if (it + 1) % args.ckpt_every == 0 or it == args.iterations - 1:
            ckpt_path.write_text(json.dumps({
                "iteration": it, "A": A.tolist(), "mean": mean.tolist(),
                "std": std.tolist(), "best_A": best_A.tolist(),
                "best_key": list(best_key), "rng_state": rng.bit_generator.state,
            }, indent=2))
            print(f"checkpoint {ckpt_path}", flush=True)

    if curriculum:
        env.set_fallen_max_up(curriculum[1])   # final eval at full difficulty
    dist, surv, speed = evaluate(env, best_A, mean, std, steps, episodes=5, bins=bins)
    if args.task == "getup":
        print(f"\nbest policy: up {dist:.2f}, success {surv:.0%}, "
              f"time to upright {speed:.2f} s")
    else:
        print(f"\nbest policy: {dist:.2f} {unit} at {speed:.2f} {unit}/s, survived {surv:.0%}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "task": args.task,
        "sensor_noise": args.sensor_noise,
        # Record the model the eval numbers belong to: replaying without
        # these flags measures a different robot.
        "mass_kg": args.mass, "torque_nm": args.torque,
        "roll_torque_nm": args.roll_torque,
        "reward": args.reward, "randomize": not args.no_randomize,
        "obs_feedback": "commanded" if args.no_feedback else "measured",
        "policy_bins": bins,
        "obs_features": args.obs,
        "getup_curriculum": curriculum,
        "A": best_A.tolist(), "mean": mean.tolist(), "std": std.tolist(),
        "eval_distance_m": dist, "eval_speed_m_s": speed, "eval_survived": surv,
        **({"eval_success": surv, "upright_steps": env.upright_steps}
           if args.task == "getup" else {}),
    }, indent=2))
    print(f"saved {args.out}")

    if args.header:
        export_header(args.header, best_A, mean, std)
        print(f"saved {args.header}")

    if pool:
        pool.shutdown()


if __name__ == "__main__":
    main()
