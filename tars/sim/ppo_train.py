#!/usr/bin/env python3
"""PPO training for TARS-mini (stable-baselines3 + Gymnasium).

    nix develop .#sim
    python tars/sim/ppo_train.py --torque 1.08 --timesteps 200000 \\
        --out tars/sim/policies/ppo_t108
    python tars/sim/ppo_train.py --torque 2.0 --timesteps 200000 \\
        --out tars/sim/policies/ppo_t20

Exports the trained MLP to JSON as well, so `tars_sim.py --policy` can replay
it (and the firmware could eventually run it).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_sim import CTRL_HZ, TarsEnv  # noqa: E402


def make_gym(torque_nm=None, task="walk", sensor_noise=False, seconds=8.0):
    import gymnasium as gym
    from gymnasium import spaces

    class TarsGym(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            self.env = TarsEnv(max_steps=int(seconds * CTRL_HZ), task=task,
                               sensor_noise=sensor_noise, torque_nm=torque_nm)
            self.observation_space = spaces.Box(
                -np.inf, np.inf, (self.env.obs_dim,), np.float32)
            self.action_space = spaces.Box(
                -1.0, 1.0, (self.env.act_dim,), np.float32)

        def reset(self, seed=None, options=None):
            if seed is not None:
                self.env.rng = np.random.default_rng(seed)
            return self.env.reset(randomize=self.env.randomize), {}

        def step(self, action):
            obs, reward, done, info = self.env.step(action)
            return obs, reward, done, False, info

    return TarsGym()


def evaluate(model, vec_norm=None, torque_nm=None, seconds=8.0,
             task="walk") -> dict:
    """Deterministic run: distance, survival, torque margin and jank.

    For task="getup" the reset samples a fallen pose, so this reports the
    up-axis progress and whether the policy reached upright in time.
    """
    env = TarsEnv(max_steps=int(seconds * CTRL_HZ), task=task,
                  torque_nm=torque_nm)
    obs_rms = vec_norm.obs_rms if vec_norm is not None else None
    obs = env.reset()
    x0 = env.sim.pose()[0][0]
    loads, pitches, jerks = [], [], []
    info: dict = {}
    prev = np.zeros(env.act_dim)
    for _ in range(int(seconds * CTRL_HZ)):
        if obs_rms is not None:
            x = np.clip((obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8),
                        -10, 10).astype(np.float32)
        else:
            x = obs
        action, _ = model.predict(x, deterministic=True)
        action = np.asarray(action)
        jerks.append(float(np.abs(action - prev).sum()))
        prev = action
        obs, _, done, info = env.step(action)
        loads.append(env.sim.servo_load())
        pitches.append(env.sim.pose()[1])
        if done:
            break
    pos, _ = env.sim.pose()
    loads, pitches = np.asarray(loads), np.asarray(pitches)
    out = {
        "distance_m": round(float(pos[0] - x0), 3),
        "survived": bool(not env.sim.fallen()),
        "max_servo_load": round(float(loads.max()), 2),
        "pct_over_70_load": round(float((loads > 0.7).mean() * 100), 1),
        "action_jerk": round(float(np.mean(jerks)), 3),
        "pitch_std_deg": round(float(np.degrees(pitches.std())), 1),
    }
    if task == "getup":
        out["success"] = bool(info.get("success"))
        out["final_up"] = round(float(info.get("up", 0.0)), 3)
        out["time_to_upright_s"] = info.get("time_to_upright")
    return out


def export_mlp(model, path: Path, meta: dict | None = None,
               obs_mean=None, obs_std=None):
    """SB3 MLP policy -> JSON with tanh activations, for tars_sim playback.

    obs_mean/obs_std are the VecNormalize statistics - without them the
    exported policy sees raw observations and behaves nothing like training.
    """
    import torch

    layers = []
    for module in model.policy.mlp_extractor.policy_net:
        if isinstance(module, torch.nn.Linear):
            layers.append({
                "W": module.weight.detach().cpu().numpy().tolist(),
                "b": module.bias.detach().cpu().numpy().tolist(),
            })
    out = model.policy.action_net
    layers.append({
        "W": out.weight.detach().cpu().numpy().tolist(),
        "b": out.bias.detach().cpu().numpy().tolist(),
    })
    norm = {}
    if obs_mean is not None and obs_std is not None:
        norm = {"obs_mean": list(map(float, obs_mean)),
                "obs_std": list(map(float, obs_std))}
    path.write_text(json.dumps({
        "kind": "mlp", "activation": "tanh", "layers": layers,
        **norm, **(meta or {}),
    }, indent=2))


def latest_checkpoint(save_dir: Path) -> Path | None:
    """Newest complete checkpoint (model + vecnorm) in save_dir."""
    ckpts = [p for p in save_dir.glob("ckpt_*.zip")
             if p.with_suffix(".vecnorm.pkl").exists()]
    if not ckpts:
        return None
    return max(ckpts, key=lambda p: int(p.stem.split("_")[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torque", type=float, default=None,
                    help="servo torque in Nm (default: the model's 1.08)")
    ap.add_argument("--timesteps", type=int, default=1_000_000,
                    help="total steps to train for (with --resume: the target "
                         "total, counting steps already in the checkpoint)")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--task", choices=["walk", "turn", "getup"], default="walk",
                    help="getup trains self-righting from random fallen poses")
    ap.add_argument("--sensor-noise", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the latest checkpoint under "
                         "policies/checkpoints/<out-name>/ (model + vecnorm)")
    ap.add_argument("--checkpoint-every", type=int, default=50_000,
                    help="save a checkpoint every N environment steps")
    ap.add_argument("--out", type=Path,
                    default=Path("tars/sim/policies/ppo_model"))
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv,
                                                 VecNormalize)

    class CheckpointCallback(BaseCallback):
        """Save the model and its VecNormalize stats together, periodically.

        Both halves go to ``save_dir`` as ``ckpt_<steps>.zip`` +
        ``ckpt_<steps>.vecnorm.pkl``: the normalisation statistics are
        essential for a resumed policy to behave like the original one.
        """

        def __init__(self, save_dir: Path, vec_norm, every: int = 50_000):
            super().__init__()
            self.save_dir = save_dir
            self.vec_norm = vec_norm
            self.every = every
            self.next_save = 0

        def _on_training_start(self) -> None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            # First boundary after the current step count (resume-aware).
            self.next_save = (self.num_timesteps // self.every + 1) * self.every

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_save:
                path = self.save_dir / f"ckpt_{self.num_timesteps:08d}"
                self.model.save(str(path))
                self.vec_norm.save(str(path) + ".vecnorm.pkl")
                print(f"checkpoint {path}.zip", flush=True)
                self.next_save += self.every
            return True

    def make():
        return make_gym(torque_nm=args.torque,
                        task=args.task,
                        sensor_noise=args.sensor_noise,
                        seconds=args.seconds)

    raw_vec = (SubprocVecEnv([make] * args.n_envs) if args.n_envs > 1
               else DummyVecEnv([make]))

    ckpt_dir = args.out.parent / "checkpoints" / args.out.name
    model, vec = None, None
    if args.resume:
        latest = latest_checkpoint(ckpt_dir)
        if latest is not None:
            # VecNormalize.load swaps the saved statistics onto the fresh env.
            vec = VecNormalize.load(str(latest.with_suffix(".vecnorm.pkl")),
                                    raw_vec)
            model = PPO.load(str(latest), env=vec)
            print(f"resumed {latest} at {model.num_timesteps} steps", flush=True)
        else:
            print(f"no checkpoint in {ckpt_dir}; starting fresh", flush=True)

    if model is None:
        vec = VecNormalize(raw_vec, norm_obs=True, norm_reward=True,
                           clip_obs=10.0)
        model = PPO("MlpPolicy", vec, verbose=1, seed=args.seed,
                    n_steps=1024, batch_size=256, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, ent_coef=0.005)

    if model.num_timesteps < args.timesteps:
        # With reset_num_timesteps=False SB3 adds num_timesteps back onto the
        # budget, so pass the remainder to stop at --timesteps in total.
        model.learn(total_timesteps=args.timesteps - model.num_timesteps,
                    reset_num_timesteps=model.num_timesteps == 0,
                    callback=CheckpointCallback(ckpt_dir, vec,
                                                every=args.checkpoint_every))
    else:
        print(f"checkpoint already at {model.num_timesteps} >= "
              f"{args.timesteps} steps; nothing to train", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    vec.save(str(args.out) + ".vecnorm.pkl")

    metrics = evaluate(model, vec, torque_nm=args.torque, seconds=args.seconds,
                       task=args.task)
    print(json.dumps(metrics, indent=2))
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))

    export_mlp(model, args.out.with_suffix(".mlp.json"),
               meta={"torque_nm": args.torque, "task": args.task,
                     "metrics": metrics},
               obs_mean=vec.obs_rms.mean,
               obs_std=np.sqrt(vec.obs_rms.var + 1e-8))
    print(f"saved {args.out}.zip and {args.out.with_suffix('.mlp.json')}")


if __name__ == "__main__":
    main()
