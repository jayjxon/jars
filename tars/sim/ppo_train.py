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
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_sim import CTRL_HZ, TarsEnv, full_realism_gaps  # noqa: E402


def make_gym(torque_nm=None, task="walk", sensor_noise=False, seconds=8.0,
             latency_range=None, noise_scale=1.0, torque_range=None,
             friction_range=None, softness_range=None,
             jitter_scale=1.0, speed_torque=False, deadband_deg=0.0,
             backlash_deg=0.0, armature=None, roll_torque_nm=None,
             mass_kg=None, battery_kg=None, fallen_max_up=0.3,
             reward_preset="v1", straight_weight=0.0,
             obs_features="full", obs_feedback="measured",
             hardware_obs=False, height_sensor=False, heading_obs=False):
    import gymnasium as gym
    from gymnasium import spaces

    class TarsGym(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            self.env = TarsEnv(max_steps=int(seconds * CTRL_HZ), task=task,
                               sensor_noise=sensor_noise, torque_nm=torque_nm,
                               latency_range=latency_range,
                               noise_scale=noise_scale,
                               torque_range=torque_range,
                               friction_range=friction_range,
                               softness_range=softness_range,
                               jitter_scale=jitter_scale,
                               speed_torque=speed_torque,
                               deadband_deg=deadband_deg,
                               backlash_deg=backlash_deg, armature=armature,
                               roll_torque_nm=roll_torque_nm,
                               mass_kg=mass_kg, battery_kg=battery_kg,
                               fallen_max_up=fallen_max_up,
                               reward_preset=reward_preset,
                               straight_weight=straight_weight,
                               obs_features=obs_features,
                               obs_feedback=obs_feedback,
                               hardware_obs=hardware_obs,
                               height_sensor=height_sensor,
                               heading_obs=heading_obs)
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

        def set_fallen_max_up(self, value):
            """Curriculum hook, reachable from the vec env via env_method."""
            self.env.set_fallen_max_up(value)

    return TarsGym()


def policy_kwargs(g_sde: bool, net_arch: tuple[int, int]) -> dict:
    """SB3 policy_kwargs for the requested policy architecture.

    ``--net-arch WIDTH DEPTH`` becomes ``[WIDTH] * DEPTH`` (SB3's default is
    ``[64, 64]``). ``--gSDE`` adds ``log_std_init=-2``: state-dependent
    exploration with a small initial noise keeps the knife-edge biped from
    being kicked over before it learns to balance.
    """
    # A small initial exploration std keeps the knife-edge biped from being
    # kicked over before it learns; this also applies to plain diagonal-
    # Gaussian PPO (no gSDE), whose default log_std_init is 0 (std=1).
    return {"net_arch": [net_arch[0]] * net_arch[1], "log_std_init": -2}


def evaluate(model, vec_norm=None, torque_nm=None, seconds=8.0,
             task="walk", randomize=False, seed=None, episodes=1,
             **env_kwargs) -> dict:
    """Deterministic replay of a policy over one or more episodes.

    Every TarsEnv option (sensor_noise, latency_range, noise_scale,
    torque_range, jitter_scale, speed_torque, deadband_deg, backlash_deg,
    armature, roll_torque_nm, mass_kg, battery_kg, friction_range,
    softness_range, obs_features, obs_feedback, hardware_obs, heading_obs,
    ...) is passed
    through, so post-training eval uses the exact training environment.
    The summary reports means over ``episodes`` and survival/success as %.
    """
    env = TarsEnv(max_steps=int(seconds * CTRL_HZ), task=task,
                  torque_nm=torque_nm, **env_kwargs)
    limits = np.maximum(np.abs(env.sim.model.actuator_forcerange[:, 0]), 1e-6)
    raw = []
    for ep in range(max(1, int(episodes))):
        if seed is not None:
            env.rng = np.random.default_rng(seed + ep)
        obs = env.reset(randomize=randomize)
        x0 = env.sim.pose()[0][0]
        y0 = env.sim.pose()[0][1]
        yaw0 = env.sim.yaw()
        loads, pitches, jerks = [], [], []
        slips, rolls, zerrs, torque_sq = [], [], [], []
        fr_mean, fr_max = [], []
        info: dict = {}
        prev = np.zeros(env.act_dim)
        for _ in range(int(seconds * CTRL_HZ)):
            if vec_norm is not None:
                # Use the loaded statistics (mean/var, epsilon and clip_obs)
                # rather than re-deriving them with hardcoded constants.
                x = vec_norm.normalize_obs(obs)
            else:
                x = obs
            action, _ = model.predict(x, deterministic=True)
            action = np.asarray(action)
            jerks.append(float(np.abs(action - prev).sum()))
            prev = action
            obs, _, done, info = env.step(action)
            pos_step, pitch_step = env.sim.pose()
            loads.append(env.sim.servo_load())
            pitches.append(pitch_step)
            slips.append(env.sim.foot_slip())
            rolls.append(env.sim.roll())
            zerrs.append(pos_step[2] - env.sim.standing_z)
            fm, fx = env.sim.foot_friction_ratio()
            fr_mean.append(fm)
            fr_max.append(fx)
            tr = np.abs(env.sim.data.actuator_force) / limits
            torque_sq.append(float(np.sum(np.minimum(tr, 1.0) ** 2)))
            if done:
                break
        pos, _ = env.sim.pose()
        loads = np.asarray(loads)
        pitches = np.asarray(pitches)
        slips = np.asarray(slips)
        rolls = np.asarray(rolls)
        zerrs = np.asarray(zerrs)
        torque_sq = np.asarray(torque_sq)
        ep_out = {
            "distance_m": float(pos[0] - x0),
            "survived": bool(not env.sim.fallen()),
            "max_servo_load": float(loads.max()) if loads.size else 0.0,
            "pct_over_70_load": float((loads > 0.7).mean() * 100) if loads.size else 0.0,
            "action_jerk": float(np.mean(jerks)) if jerks else 0.0,
            "pitch_std_deg": float(np.degrees(pitches.std())) if pitches.size else 0.0,
            "pitch_abs_mean_deg": float(np.degrees(np.abs(pitches).mean())) if pitches.size else 0.0,
            "roll_abs_mean_deg": float(np.degrees(np.abs(rolls).mean())) if rolls.size else 0.0,
            "height_err_mean_mm": float(1000 * np.abs(zerrs).mean()) if zerrs.size else 0.0,
            "slip_mean_m_s": float(slips.mean()) if slips.size else 0.0,
            "slip_over_05_frac": float((slips > 0.05).mean()) if slips.size else 0.0,
            "friction_ratio_mean": float(np.mean(fr_mean)) if fr_mean else 0.0,
            "friction_ratio_max": float(np.max(fr_max)) if fr_max else 0.0,
            "torque_sq_mean": float(torque_sq.mean()) if torque_sq.size else 0.0,
            "end_up": float(env.sim.up()),
            "end_z_err_mm": float(1000 * abs(pos[2] - env.sim.standing_z)),
        }
        if task == "getup":
            ep_out.update({
                "success": bool(info.get("success")),
                "final_up": float(info.get("up", 0.0)),
                "final_z_m": float(pos[2]),
                "final_standing_ok": bool(info.get("standing_ok", False)),
                "max_z_m": float(info.get("max_z", pos[2])),
                "time_to_upright_s": info.get("time_to_upright"),
            })
        if task == "turn":
            dyaw = math.atan2(math.sin(env.sim.yaw() - yaw0),
                              math.cos(env.sim.yaw() - yaw0))
            ep_out["yaw_deg"] = float(math.degrees(dyaw))
            ep_out["success"] = bool(info.get("success"))
        if task == "walk":
            dyaw = math.atan2(math.sin(env.sim.yaw() - yaw0),
                              math.cos(env.sim.yaw() - yaw0))
            ep_out["lateral_m"] = float(pos[1] - y0)
            ep_out["yaw_end_deg"] = float(math.degrees(dyaw))
        raw.append(ep_out)

    out: dict = {"episodes": len(raw), "task": task}
    keys = [k for k in raw[0] if k not in ("time_to_upright_s",)]
    for k in keys:
        vals = [r[k] for r in raw]
        if isinstance(vals[0], bool):
            pct = 100.0 * float(np.mean([float(v) for v in vals]))
            name = {"survived": "survival_pct",
                    "success": "success_pct",
                    "final_standing_ok": "final_standing_pct"}.get(k, k + "_pct")
            out[name] = round(pct, 1)
        elif k in ("time_to_upright_s",):
            continue
        else:
            arr = np.asarray(vals, dtype=float)
            out[k] = round(float(arr.mean()), 3)
            if k in ("distance_m",):
                out["distance_std"] = round(float(arr.std()), 3)
                out["distance_min"] = round(float(arr.min()), 3)
                out["distance_max"] = round(float(arr.max()), 3)
    if "time_to_upright_s" in raw[0]:
        ts = [r["time_to_upright_s"] for r in raw
              if r.get("time_to_upright_s") is not None]
        out["time_to_upright_s"] = (round(float(np.mean(ts)), 2)
                                    if ts else None)
    return out


def export_mlp(model, path: Path, meta: dict | None = None,
               obs_mean=None, obs_std=None):
    """SB3 MLP policy -> JSON with tanh activations, for tars_sim playback.

    Walks ``mlp_extractor.policy_net``, so any ``--net-arch`` width/depth
    exports. With ``--gSDE`` only the policy mean is exported: the
    state-dependent noise is exploration, not part of the mean action.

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


def checkpoint_config_path(ckpt: Path) -> Path:
    return ckpt.with_suffix(".config.json")


def _jsonable_opts(opts: dict) -> dict:
    """Stable checkpoint representation of env options (drop None, tuples)."""
    out = {}
    for k in sorted(opts):
        v = opts[k]
        if v is None:
            continue
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


def config_diff(saved: dict, current: dict) -> list[str]:
    """Human-readable differences between saved and requested run config."""
    diffs = []
    if saved.get("task") != current.get("task"):
        diffs.append(f"task: {saved.get('task')!r} -> {current.get('task')!r}")
    if saved.get("seconds") != current.get("seconds"):
        diffs.append(f"seconds: {saved.get('seconds')!r} -> {current.get('seconds')!r}")
    se = saved.get("env_options") or {}
    ce = current.get("env_options") or {}
    for k in sorted(set(se) | set(ce)):
        if se.get(k) != ce.get(k):
            diffs.append(f"{k}: {se.get(k)!r} -> {ce.get(k)!r}")
    return diffs


def warm_start_from_checkpoint(model, vec, prefix: Path,
                               new_obs_dim: int) -> dict:
    """Load matching policy weights/VecNormalize stats into a fresh model.

    Supports copying the same observation layout or adding the two heading
    channels immediately before the clock (old dim -> new dim = old + 2).
    NaN-free zero/neutral stats are used for new heading inputs, and the clock
    columns from the old policy are shifted to the new end.
    """
    import pickle
    import torch
    from stable_baselines3 import PPO

    stem = Path(str(prefix))
    if stem.suffix == ".zip":
        stem = stem.with_suffix("")
    old_zip = Path(str(stem) + ".zip")
    old_vec_path = Path(str(stem) + ".vecnorm.pkl")
    if not old_zip.exists() or not old_vec_path.exists():
        raise SystemExit(f"--init-from needs {old_zip} and {old_vec_path}")
    old_model = PPO.load(str(old_zip), device="cpu")
    old_obs_dim = int(old_model.observation_space.shape[0])
    delta = new_obs_dim - old_obs_dim
    if delta not in (0, 2):
        raise SystemExit(
            f"--init-from obs dim {old_obs_dim} -> {new_obs_dim} is not "
            "supported (only identical dimensions or +2 heading channels)")
    old_sd = old_model.policy.state_dict()
    new_sd = model.policy.state_dict()
    loaded = expanded = 0
    for key, nv in new_sd.items():
        ov = old_sd.get(key)
        if ov is None:
            continue
        if tuple(ov.shape) == tuple(nv.shape):
            new_sd[key] = ov.clone()
            loaded += 1
        elif (ov.ndim == 2 and nv.ndim == 2
              and ov.shape[0] == nv.shape[0]
              and ov.shape[1] == old_obs_dim
              and nv.shape[1] == new_obs_dim):
            w = torch.zeros_like(nv)
            if delta == 0:
                w[:] = ov
            else:
                # Heading pair is inserted just before the final 2 clock cols.
                k_old = old_obs_dim - 2
                w[:, :k_old] = ov[:, :k_old]
                w[:, new_obs_dim - 2:] = ov[:, k_old:]
            new_sd[key] = w
            expanded += 1
            loaded += 1
        elif "log_std" in key:
            # gSDE stores a feature-dependent log_std matrix; plain diagonal
            # Gaussian stores a vector. Keep the fresh distribution's init.
            continue
        else:
            raise SystemExit(
                f"--init-from shape mismatch for {key}: "
                f"{tuple(ov.shape)} vs {tuple(nv.shape)}")
    model.policy.load_state_dict(new_sd)

    with open(old_vec_path, "rb") as fh:
        old_vec = pickle.load(fh)
    om = np.asarray(old_vec.obs_rms.mean)
    ov = np.asarray(old_vec.obs_rms.var)
    if delta == 0:
        nm, nv = om.copy(), ov.copy()
    else:
        k_old = old_obs_dim - 2
        nm = np.zeros(new_obs_dim)
        nv = np.ones(new_obs_dim)
        nm[:k_old], nv[:k_old] = om[:k_old], ov[:k_old]
        nm[new_obs_dim - 2:], nv[new_obs_dim - 2:] = om[k_old:], ov[k_old:]
    vec.obs_rms.mean = nm
    vec.obs_rms.var = nv
    vec.obs_rms.count = old_vec.obs_rms.count
    return {"old_obs_dim": old_obs_dim, "new_obs_dim": new_obs_dim,
            "loaded_keys": loaded, "expanded_layers": expanded,
            "added_channels": delta}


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
    ap.add_argument("--reward", choices=["v1", "v2", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12"],
                    default="v1",
                    help="reward preset; v4 is turn's bounded yaw-rate "
                         "tracking; v5-v12 are physical-realism walk rewards; "
                         "v10-v12 gate a positive clean-gait bonus by forward "
                         "progress (v12 strengthens slip/torque costs)")
    ap.add_argument("--straight-weight", type=float, default=0.0,
                    help="walk only: weight of the quadratic straight-line "
                         "penalty on lateral offset and heading error "
                         "(0 = off; 1 = 20 cm or 20 deg costs 1/step)")
    ap.add_argument("--getup-curriculum", type=float, nargs=3, default=None,
                    metavar=("START", "END", "ANNEAL_FRAC"),
                    help="getup only: anneal fallen_max_up from START (easy, "
                         "near-upright poses) to END over the first "
                         "ANNEAL_FRAC of --timesteps, e.g. 0.8 0.3 0.4")
    ap.add_argument("--sensor-noise", action="store_true")
    ap.add_argument("--obs-features", choices=["basic", "roll", "full"],
                    default="full",
                    help="observation set (full adds foot contacts; use "
                         "--hardware-obs to zero channels the robot lacks)")
    ap.add_argument("--obs-feedback", choices=["measured", "commanded"],
                    default="measured",
                    help="measured = joint positions from encoders; "
                         "commanded = policy only sees what it asked for")
    ap.add_argument("--hardware-obs", action="store_true",
                    help="zero channels absent on the real robot exactly as "
                         "firmware does (height error, joint/root velocities, "
                         "foot contacts); train/eval with this for deployment")
    ap.add_argument("--height-sensor", action="store_true",
                    help="with --hardware-obs keep the torso height-error "
                         "channel from a fitted downward height sensor (needed "
                         "for the getup policy); sim adds 2 mm sensor noise")
    ap.add_argument("--heading-obs", action="store_true",
                    help="append (yaw error since reset, yaw rate) channels; "
                         "measurable on hardware via IMU yaw gyro integration "
                         "and required for closed-loop straight-line control")
    ap.add_argument("--eval-episodes", type=int, default=20,
                    help="post-training eval episodes (not the benchmark; "
                         "use >=100 episode benchmarks for decisions)")
    ap.add_argument("--latency-range", type=int, nargs=2, default=None,
                    metavar=("MIN", "MAX"),
                    help="per-episode control latency range in control steps "
                         "(1 step = 20 ms), e.g. 1 3 for 20-60 ms")
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="multiply every sensor-noise sigma (with --sensor-noise)")
    ap.add_argument("--torque-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"),
                    help="per-episode servo torque range in Nm, applied as a "
                         "multiplier to the swing+roll forcerange, e.g. 1.5 2.0")
    ap.add_argument("--friction-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"),
                    help="per-episode sliding friction range for the floor and "
                         "feet (MuJoCo uses the pair's element-wise max), e.g. "
                         "0.4 1.0")
    ap.add_argument("--softness-range", type=float, nargs=2, default=None,
                    metavar=("MIN", "MAX"),
                    help="per-episode contact solref time constant range in "
                         "seconds (compliance proxy for carpet etc.), e.g. "
                         "0.02 0.05")
    ap.add_argument("--jitter-scale", type=float, default=1.0,
                    help="multiply the reset initial-state randomization ranges")
    ap.add_argument("--speed-torque", action="store_true",
                    help="MG996R speed-torque envelope (no full torque at speed)")
    ap.add_argument("--deadband", type=float, default=0.0,
                    help="servo deadband in degrees")
    ap.add_argument("--backlash", type=float, default=0.0,
                    help="servo gear backlash in degrees")
    ap.add_argument("--armature", type=float, default=None,
                    help="reflected rotor inertia per joint in kg m^2")
    ap.add_argument("--roll-torque", type=float, default=None,
                    help="override only the two hip-roll servos' torque in Nm")
    ap.add_argument("--mass", type=float, default=None,
                    help="override total mass in kg (lighter build)")
    ap.add_argument("--battery", type=float, default=None,
                    help="override only the battery pack mass in kg")
    ap.add_argument("--gSDE", action="store_true",
                    help="generalized state-dependent exploration "
                         "(use_sde=True, sde_sample_freq=4, log_std_init=-2)")
    ap.add_argument("--net-arch", type=int, nargs=2, default=(64, 2),
                    metavar=("WIDTH", "DEPTH"),
                    help="policy MLP as WIDTH neurons x DEPTH layers, e.g. "
                         "128 2 for 128x128 (default: 64 2 = 64x64, SB3's "
                         "default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the latest checkpoint under "
                         "policies/checkpoints/<out-name>/ (model + vecnorm)")
    ap.add_argument("--allow-unrealistic", action="store_true",
                    help="permit training outside the full-realism envelope "
                         "(ablation only; the default refuses so ideal-servo/"
                         "no-latency artifacts cannot be trained by accident)")
    ap.add_argument("--allow-config-change", action="store_true",
                    help="permit --resume with different env options than "
                         "the checkpoint's recorded config (dangerous)")
    ap.add_argument("--checkpoint-every", type=int, default=50_000,
                    help="save a checkpoint every N environment steps")
    ap.add_argument("--target-kl", type=float, default=None,
                    help="PPO early-stopping KL threshold (default: off)")
    ap.add_argument("--n-epochs", type=int, default=10,
                    help="PPO epochs per rollout")
    ap.add_argument("--norm-reward", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="VecNormalize reward normalization (default: on)")
    ap.add_argument("--gamma", type=float, default=0.99,
                    help="discount factor")
    ap.add_argument("--lr-schedule", action="store_true",
                    help="linear learning rate 3e-4 -> 1e-5 instead of constant")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="warm-start fresh training from another checkpoint "
                         "prefix (.zip + .vecnorm.pkl); existing matching "
                         "weights are copied and the first layer is expanded "
                         "for appended heading channels (use when adding "
                         "--heading-obs to an existing policy)")
    ap.add_argument("--out", type=Path,
                    default=Path("tars/sim/policies/ppo_model"))
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv,
                                                 VecNormalize)

    class CheckpointCallback(BaseCallback):
        """Save the model and its VecNormalize stats together, periodically.

        Both halves go to ``save_dir`` as ``ckpt_<steps>.zip`` +
        ``ckpt_<steps>.vecnorm.pkl``: the normalisation statistics are
        essential for a resumed policy to behave like the original one.
        """

        def __init__(self, save_dir: Path, vec_norm, every: int = 50_000,
                     config: dict | None = None):
            super().__init__()
            self.save_dir = save_dir
            self.vec_norm = vec_norm
            self.every = every
            self.config = config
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
                if self.config is not None:
                    checkpoint_config_path(path).write_text(
                        json.dumps(self.config, indent=2))
                print(f"checkpoint {path}.zip", flush=True)
                self.next_save += self.every
            return True

    class GetupCurriculumCallback(BaseCallback):
        """Anneal the initial fallen-pose difficulty over training.

        Pushes ``fallen_max_up`` to every worker through ``env_method`` (works
        for both DummyVecEnv and SubprocVecEnv): START (easy, near-upright)
        linearly to END (full range) over the first ``anneal_frac`` of the
        step budget. Values are only pushed when they change.
        """

        def __init__(self, start: float, end: float, anneal_frac: float,
                     total_timesteps: int):
            super().__init__()
            self.start, self.end = start, end
            self.span = max(1, int(total_timesteps * anneal_frac))
            self.last = None

        def _on_step(self) -> bool:
            t = min(1.0, self.num_timesteps / self.span)
            value = self.start + (self.end - self.start) * t
            if self.last is None or abs(value - self.last) > 1e-4:
                self.training_env.env_method("set_fallen_max_up", float(value))
                self.last = value
            return True

    # One source of truth for the model/domain options: training and the
    # post-training eval must see exactly the same env.
    env_opts = dict(torque_nm=args.torque,
                    sensor_noise=args.sensor_noise,
                    reward_preset=args.reward,
                    straight_weight=args.straight_weight,
                    obs_features=args.obs_features,
                    obs_feedback=args.obs_feedback,
                    hardware_obs=args.hardware_obs,
                    height_sensor=args.height_sensor,
                    heading_obs=args.heading_obs,
                    latency_range=args.latency_range,
                    noise_scale=args.noise_scale,
                    torque_range=args.torque_range,
                    friction_range=args.friction_range,
                    softness_range=args.softness_range,
                    jitter_scale=args.jitter_scale,
                    speed_torque=args.speed_torque,
                    deadband_deg=args.deadband,
                    backlash_deg=args.backlash,
                    armature=args.armature,
                    roll_torque_nm=args.roll_torque,
                    mass_kg=args.mass,
                    battery_kg=args.battery)

    curriculum = args.getup_curriculum if args.task == "getup" else None
    if args.getup_curriculum and args.task != "getup":
        print("--getup-curriculum only applies to --task getup; ignored",
              flush=True)
    gaps = full_realism_gaps(env_opts)
    if gaps and not args.allow_unrealistic:
        print("REFUSING to train outside full realism; missing/inadequate: "
              + "; ".join(gaps) + "\nThese are the standard flags: --torque "
              "2.0 --speed-torque --deadband 1.5 --backlash 1.5 --armature "
              "0.02 --latency-range 1 3 --sensor-noise --hardware-obs\n"
              "(Pass --allow-unrealistic only for an intentional ablation.)",
              file=sys.stderr, flush=True)
        sys.exit(2)
    if gaps:
        print("WARNING: --allow-unrealistic training with gaps: "
              + "; ".join(gaps), flush=True)
    if not args.hardware_obs:
        print("WARNING: privileged observations enabled (height, root "
              "linear velocity, foot contacts). The real robot zeroes these "
              "(joint velocities are measured from encoders); use "
              "--hardware-obs for deployment training.", flush=True)
    start_up = curriculum[0] if curriculum else 0.3
    run_config = {
        "task": args.task,
        "seconds": args.seconds,
        "env_options": _jsonable_opts(env_opts),
    }

    def make():
        return make_gym(task=args.task, seconds=args.seconds,
                        fallen_max_up=start_up, **env_opts)

    raw_vec = (SubprocVecEnv([make] * args.n_envs) if args.n_envs > 1
               else DummyVecEnv([make]))

    ckpt_dir = args.out.parent / "checkpoints" / args.out.name
    model, vec = None, None
    if args.init_from and args.resume:
        print("--init-from is for a fresh run; do not combine with --resume",
              file=sys.stderr, flush=True)
        sys.exit(2)
    if args.resume:
        latest = latest_checkpoint(ckpt_dir)
        if latest is not None:
            cfg_path = checkpoint_config_path(latest)
            if cfg_path.exists():
                saved = json.loads(cfg_path.read_text())
                diffs = config_diff(saved, run_config)
                if diffs and not args.allow_config_change:
                    print("REFUSING resume: checkpoint was trained with a "
                          "different config:\n  " + "\n  ".join(diffs)
                          + "\nPass --allow-config-change only if intentional.",
                          file=sys.stderr, flush=True)
                    sys.exit(2)
                if diffs:
                    print("WARNING: resuming with changed config: "
                          + "; ".join(diffs), flush=True)
            else:
                print(f"WARNING: legacy checkpoint {latest.name} has no "
                      "recorded config; environment match cannot be verified.",
                      flush=True)
            # VecNormalize.load swaps the saved statistics onto the fresh env.
            vec = VecNormalize.load(str(latest.with_suffix(".vecnorm.pkl")),
                                    raw_vec)
            model = PPO.load(str(latest), env=vec)
            print(f"resumed {latest} at {model.num_timesteps} steps", flush=True)
        else:
            print(f"no checkpoint in {ckpt_dir}; starting fresh", flush=True)

    if model is None:
        vec = VecNormalize(raw_vec, norm_obs=True,
                           norm_reward=args.norm_reward,
                           clip_obs=10.0)
        lr = 3e-4
        if args.lr_schedule:
            # linear_schedule decays to 0; add a 1e-5 floor for late training.
            from stable_baselines3.common.utils import linear_schedule
            decay = linear_schedule(3e-4 - 1e-5)
            lr = lambda progress: 1e-5 + decay(progress)  # noqa: E731
        model = PPO("MlpPolicy", vec, verbose=1, seed=args.seed,
                    n_steps=1024, batch_size=256, learning_rate=lr,
                    n_epochs=args.n_epochs, target_kl=args.target_kl,
                    gamma=args.gamma, gae_lambda=0.95, ent_coef=0.005,
                    use_sde=args.gSDE,
                    sde_sample_freq=4 if args.gSDE else -1,
                    policy_kwargs=policy_kwargs(args.gSDE, args.net_arch))
        if args.init_from:
            info = warm_start_from_checkpoint(
                model, vec, args.init_from,
                int(model.observation_space.shape[0]))
            print(f"warm-started from {args.init_from}: {info}", flush=True)

    if model.num_timesteps < args.timesteps:
        # With reset_num_timesteps=False SB3 adds num_timesteps back onto the
        # budget, so pass the remainder to stop at --timesteps in total.
        callbacks = [CheckpointCallback(ckpt_dir, vec,
                                        every=args.checkpoint_every,
                                        config=run_config)]
        if curriculum:
            callbacks.append(GetupCurriculumCallback(
                curriculum[0], curriculum[1], curriculum[2], args.timesteps))
        model.learn(total_timesteps=args.timesteps - model.num_timesteps,
                    reset_num_timesteps=model.num_timesteps == 0,
                    callback=CallbackList(callbacks))
    else:
        print(f"checkpoint already at {model.num_timesteps} >= "
              f"{args.timesteps} steps; nothing to train", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    vec.save(str(args.out) + ".vecnorm.pkl")

    # Eval mirrors training: same env options, randomized starts, same seed.
    metrics = evaluate(model, vec, seconds=args.seconds, task=args.task,
                       randomize=True, seed=args.seed,
                       episodes=args.eval_episodes, **env_opts)
    print(json.dumps(metrics, indent=2))
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))

    export_mlp(model, args.out.with_suffix(".mlp.json"),
               meta={"torque_nm": args.torque, "task": args.task,
                     "seconds": args.seconds,
                     "reward_preset": args.reward,
                     "obs_features": args.obs_features,
                     "obs_feedback": args.obs_feedback,
                     "hardware_obs": args.hardware_obs,
                     "height_sensor": args.height_sensor,
                     "heading_obs": args.heading_obs,
                     "getup_curriculum": curriculum,
                     # Record the full env so a later replay/benchmark can
                     # reproduce the model this policy was trained on.
                     "env_options": env_opts,
                     "metrics": metrics},
               obs_mean=vec.obs_rms.mean,
               obs_std=np.sqrt(vec.obs_rms.var + 1e-8))
    print(f"saved {args.out}.zip and {args.out.with_suffix('.mlp.json')}")


if __name__ == "__main__":
    main()
