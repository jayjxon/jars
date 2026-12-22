#!/usr/bin/env python3
"""TARS-mini MuJoCo simulator.

Two ways to use it:

    # scripted gait, print metrics, save a plot
    python tars/sim/tars_sim.py --duration 8 --plot /tmp/gait.png

    # sanity-check the RL environment with random actions
    python tars/sim/tars_sim.py --rl-check

The scripted controller is intentionally simple: it is the baseline the RL
policy is meant to beat. Expect it to walk for a few steps and then fall.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
XML = HERE / "tars.xml"

CTRL_HZ = 200          # control rate
JOINT_NAMES = ("lift_l", "lift_r", "swing_l", "swing_r")


class TarsSim:
    """Thin wrapper around a MuJoCo model of mini TARS."""

    def __init__(self, xml: Path = XML):
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.torso_id = self.model.body("torso").id
        self.n_sub = max(1, round((1.0 / CTRL_HZ) / self.model.opt.timestep))
        self.dt_ctrl = self.n_sub * self.model.opt.timestep

        # map actuators to their joint dof (for an energy proxy)
        self.act_dof = []
        for i in range(self.model.nu):
            jid = self.model.actuator_trnid[i, 0]
            self.act_dof.append(self.model.jnt_dofadr[jid])

    # ---------------------------------------------------------------- basics
    def reset(self, settle: int = 300) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.set_ctrl(0.0, 0.0, 0.0, 0.0)
        for _ in range(settle):
            mujoco.mj_step(self.model, self.data)
        return self.obs()

    def set_ctrl(self, lift_l: float, lift_r: float, swing_l: float, swing_r: float):
        self.data.ctrl[:] = [lift_l, lift_r, swing_l, swing_r]

    def step(self, ctrl=None):
        if ctrl is not None:
            self.set_ctrl(*ctrl)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, self.data)

    # ---------------------------------------------------------------- state
    def pose(self):
        d = self.data
        pos = d.xpos[self.torso_id].copy()
        R = d.xmat[self.torso_id].reshape(3, 3)
        pitch = math.atan2(R[0, 2], R[2, 2])   # rotation about the y axis
        return pos, pitch

    def joint(self, name: str) -> float:
        jid = self.model.joint(name).id
        return float(self.data.qpos[self.model.jnt_qposadr[jid]])

    def joint_vel(self, name: str) -> float:
        jid = self.model.joint(name).id
        return float(self.data.qvel[self.model.jnt_dofadr[jid]])

    def obs(self) -> np.ndarray:
        pos, pitch = self.pose()
        joints = [self.joint(n) for n in JOINT_NAMES]
        vels = [self.joint_vel(n) for n in JOINT_NAMES]
        vel = self.data.qvel[:3].copy()          # root linear velocity
        pitch_rate = float(self.data.qvel[4])     # root angular velocity about y
        return np.array(
            [pos[2] - 0.228, pitch, pitch_rate, *joints, *vels, *vel],
            dtype=np.float64,
        )

    def fallen(self) -> bool:
        pos, pitch = self.pose()
        return pos[2] < 0.13 or abs(pitch) > 1.2

    def power(self) -> float:
        """Instantaneous mechanical actuator power (W) - an energy proxy."""
        p = 0.0
        for i, dof in enumerate(self.act_dof):
            p += abs(self.data.actuator_force[i] * self.data.qvel[dof])
        return p


# ------------------------------------------------------------------ control
def scripted_gait(sim: TarsSim, t: float, freq: float, amp: float,
                  lift: float, balance: float) -> tuple:
    """Alternating-step gait with a simple pitch feedback term."""
    phase = 2.0 * math.pi * freq * t
    _, pitch = sim.pose()
    pitch_rate = float(sim.data.qvel[4])
    correction = balance * (pitch + 0.25 * pitch_rate)

    swing_l = -amp * math.sin(phase) + correction
    swing_r = -amp * math.sin(phase + math.pi) + correction
    lift_l = lift * max(0.0, math.cos(phase))
    lift_r = lift * max(0.0, -math.cos(phase))
    return lift_l, lift_r, swing_l, swing_r


def run_scripted(duration: float, freq: float, amp: float, lift: float,
                 balance: float, seed: int) -> dict:
    sim = TarsSim()
    sim.reset()
    np.random.seed(seed)

    x0 = sim.pose()[0][0]
    n = int(duration * CTRL_HZ)
    energy = 0.0
    fell_at = None
    xs, zs, ps = [], [], []

    for k in range(n):
        t = k / CTRL_HZ
        ctrl = scripted_gait(sim, t, freq, amp, lift, balance)
        sim.step(ctrl)
        energy += sim.power() * sim.dt_ctrl
        pos, pitch = sim.pose()
        xs.append(pos[0] - x0)
        zs.append(pos[2])
        ps.append(pitch)
        if fell_at is None and sim.fallen():
            fell_at = t
            break

    result = {
        "duration_s": round(n / CTRL_HZ, 2),
        "distance_m": round(xs[-1] if xs else 0.0, 3),
        "avg_speed_m_s": round((xs[-1] / max(1e-6, len(xs) / CTRL_HZ)) if xs else 0.0, 3),
        "fell_at_s": None if fell_at is None else round(fell_at, 2),
        "survived": fell_at is None,
        "energy_j": round(energy, 2),
        "trace": {"x": xs, "z": zs, "pitch": ps},
    }
    return result


# ---------------------------------------------------------------- RL env
class TarsEnv:
    """Minimal Gym-style env (no gym dependency) for training a walking policy.

    obs:  [torso_dz, pitch, pitch_rate, 4 joint pos, 4 joint vel, 3 root vel]
    act:  4 continuous values in [-1, 1] -> lift/swing targets
    """

    def __init__(self, max_steps: int = 2000):
        self.sim = TarsSim()
        self.max_steps = max_steps
        self.n_steps = 0
        self.obs_dim = 14
        self.act_dim = 4

    def reset(self):
        self.n_steps = 0
        return self.sim.reset()

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        ctrl = (a[0] * 0.02, a[1] * 0.02, a[2] * 0.6, a[3] * 0.6)

        x0 = self.sim.pose()[0][0]
        self.sim.step(ctrl)
        self.n_steps += 1

        pos, pitch = self.sim.pose()
        dx = pos[0] - x0
        reward = (
            300.0 * dx
            - 1.0 * abs(pitch)
            - 2.0 * abs(pos[2] - 0.228)
            - 0.001 * self.sim.power()
            + 0.5
        )
        done = self.sim.fallen() or self.n_steps >= self.max_steps
        info = {"x": float(pos[0]), "z": float(pos[2]), "pitch": float(pitch)}
        return self.sim.obs(), float(reward), done, info


def run_rl_check(steps: int = 500, seed: int = 0) -> dict:
    env = TarsEnv()
    obs = env.reset()
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(steps):
        obs, r, done, info = env.step(rng.uniform(-1, 1, env.act_dim))
        total += r
        if done:
            obs = env.reset()
    return {"steps": steps, "return": round(total, 2), "obs_dim": env.obs_dim,
            "act_dim": env.act_dim, "last_info": info}


# ---------------------------------------------------------------- plotting
def plot_trace(trace: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(trace["x"])) / CTRL_HZ
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(t, trace["x"]); ax[0].set_ylabel("forward x (m)")
    ax[1].plot(t, trace["z"]); ax[1].axhline(0.228, ls="--", c="gray")
    ax[1].set_ylabel("torso z (m)")
    ax[2].plot(t, trace["pitch"]); ax[2].set_ylabel("pitch (rad)")
    ax[2].set_xlabel("time (s)")
    fig.suptitle("TARS-mini scripted gait")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved plot -> {path}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--freq", type=float, default=1.2, help="gait frequency (Hz)")
    ap.add_argument("--amp", type=float, default=0.40, help="leg swing amplitude (rad)")
    ap.add_argument("--lift", type=float, default=0.01, help="swing leg lift (m)")
    ap.add_argument("--balance", type=float, default=0.3, help="pitch feedback gain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="machine-readable metrics")
    ap.add_argument("--plot", type=Path, help="save x/z/pitch plot to this file")
    ap.add_argument("--rl-check", action="store_true", help="run the RL env with random actions")
    args = ap.parse_args()

    if args.rl_check:
        out = run_rl_check(seed=args.seed)
    else:
        out = run_scripted(args.duration, args.freq, args.amp, args.lift,
                           args.balance, args.seed)
        if args.plot:
            plot_trace(out.pop("trace"), args.plot)
        elif args.json:
            out.pop("trace")
        else:
            out.pop("trace")

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for k, v in out.items():
            print(f"{k:>16}: {v}")


if __name__ == "__main__":
    main()
