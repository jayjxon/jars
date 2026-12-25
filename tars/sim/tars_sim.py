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
import copy
import json
import math
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
XML = HERE / "tars.xml"

CTRL_HZ = 50           # matches the ESP32 firmware loop
NOMINAL_Z = 0.212      # fallback standing torso height, metres
JOINT_NAMES = ("lift_l", "lift_r", "swing_l", "swing_r", "roll_l", "roll_r")


_MODEL_CACHE: dict = {}

# Every simulator/domain option that affects a policy's behaviour.  Exported
# policies store these under "env_options" so benchmarks/replays can reproduce
# the exact training conditions instead of silently evaluating in an easier
# world (full torque, no DR, no latency, ...).
ENV_OPTION_KEYS = (
    "mass_kg", "torque_nm", "roll_torque_nm", "battery_kg",
    "speed_torque", "deadband_deg", "backlash_deg", "armature",
    "latency_range", "noise_scale", "torque_range", "friction_range",
    "softness_range", "jitter_scale", "reward_preset", "straight_weight",
    "obs_features", "obs_feedback", "hardware_obs", "height_sensor",
    "heading_obs", "sensor_noise",
)
_TUPLE_OPTIONS = ("latency_range", "torque_range", "friction_range",
                  "softness_range")


def policy_env_options(data: dict, overrides: dict | None = None) -> dict:
    """Env kwargs recorded in a policy JSON, plus optional explicit overrides.

    Old ARS/PPO JSONs have some fields at top level; PPO exports also store
    the complete dict in ``env_options``.  Only options that were actually
    recorded are returned (with explicit overrides applied), so an old policy
    keeps the old env defaults while a new policy reproduces its training
    domain instead of silently being benchmarked in an easier world.

    Legacy observation fallback: getup policies predate the obs_features
    field and trained on the roll-only 19-channel layout; walk/turn policies
    defaulted to full (24 channels).  Keep that historical distinction.
    """
    # Legacy exports kept some or all options at top level (old ARS/PPO
    # JSONs, e.g. torque_nm=1.08).  Treat those as fallback metadata, then
    # overlay env_options so the complete stored dict stays authoritative
    # (including an explicit null, which must not be resurrected from top
    # level).  Finally apply non-None explicit CLI overrides.
    opts = {k: data[k] for k in ENV_OPTION_KEYS
            if k in data and data[k] is not None}
    if "reward_preset" not in opts and "reward" in data:
        opts["reward_preset"] = data["reward"]
    opts.update(data.get("env_options") or {})
    for k in ("obs_features", "obs_feedback", "hardware_obs", "sensor_noise",
              "reward_preset", "straight_weight"):
        if k not in opts and k in data:
            opts[k] = data[k]
    if "obs_features" not in opts or opts["obs_features"] is None:
        opts["obs_features"] = ("roll" if data.get("task") == "getup"
                                else "full")
    for k, v in (overrides or {}).items():
        if v is not None and k in ENV_OPTION_KEYS:
            opts[k] = v
    for k in _TUPLE_OPTIONS:
        if opts.get(k) is not None:
            opts[k] = tuple(opts[k])
    return {k: v for k, v in opts.items()
            if k in ENV_OPTION_KEYS and v is not None}


def full_realism_gaps(opts: dict) -> list[str]:
    """Missing/inadequate settings relative to the project's full realism.

    The standard eval/delivery configuration is 2 Nm servo torque with the
    MG996R speed-torque envelope, 1.5 deg deadband, 1.5 deg backlash, 0.02
    kg m^2 armature, 1-3 control-step latency and sensor noise.  Surface DR
    is checked separately because a policy trained without it has no honest
    DR range to evaluate (see ``has_surface_dr``).
    """
    gaps = []
    tau = opts.get("torque_nm")
    if tau is None or abs(float(tau) - 2.0) > 1e-6:
        gaps.append(f"torque_nm={tau!r} (need 2.0)")
    if not bool(opts.get("speed_torque", False)):
        gaps.append("speed_torque=False")
    for key, want in (("deadband_deg", 1.5), ("backlash_deg", 1.5),
                      ("armature", 0.02)):
        val = opts.get(key)
        if val is None or float(val) + 1e-9 < want:
            gaps.append(f"{key}={val!r} (need >= {want})")
    lat = opts.get("latency_range")
    if (lat is None or len(lat) != 2
            or float(lat[0]) > 1.0 or float(lat[1]) < 3.0):
        gaps.append(f"latency_range={lat!r} (need to cover 1..3)")
    if not bool(opts.get("sensor_noise", False)):
        gaps.append("sensor_noise=False")
    # The robot has no height/velocity/foot-switch sensors: firmware zeros
    # these observation slots.  Training/evaluating with them masked is a
    # separate full-realism requirement from the servo/contact envelope.
    if not bool(opts.get("hardware_obs", False)):
        gaps.append("hardware_obs=False (privileged height/root-velocity/"
                    "contact observations; firmware zeros them)")
    return gaps


def has_surface_dr(opts: dict) -> bool:
    return (opts.get("friction_range") is not None
            and opts.get("softness_range") is not None)


# ------------------------------------------------------------- attitude math
def _rot_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """World-from-body rotation R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> MuJoCo quaternion (w, x, y, z)."""
    t = float(np.trace(R))
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s,
             (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = ((R[2, 1] - R[1, 2]) / s, 0.25 * s,
             (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
             0.25 * s, (R[1, 2] + R[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
             (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    return np.array(q, dtype=np.float64)


def _battery_xml(xml: Path, battery_kg: float) -> str:
    """Model XML with only the element named 'battery' re-massed.

    tars.xml mounts the pack as a geom inside the torso, so editing body_mass
    after compilation would leave its inertia and centre of mass stale.
    Recompiling patched XML lets MuJoCo recompute both exactly.
    """
    import xml.etree.ElementTree as ET
    root = ET.parse(xml).getroot()
    target = next((e for e in root.iter() if e.get("name") == "battery"), None)
    if target is None:
        raise ValueError(f"no element named 'battery' in {xml}")
    if target.get("mass") is not None:
        target.set("mass", repr(float(battery_kg)))
    else:  # a battery body: split the mass across its geoms by current share
        geoms = list(target.iter("geom"))
        cur = sum(float(g.get("mass", 0.0)) for g in geoms)
        if not geoms or cur <= 0:
            raise ValueError("battery body has no massed geoms to rescale")
        for g in geoms:
            g.set("mass",
                  repr(float(battery_kg) * float(g.get("mass", 0.0)) / cur))
    return ET.tostring(root, encoding="unicode")


def _load_model(xml: Path, wide: bool, mass_kg: float | None = None,
                torque_nm: float | None = None,
                timestep: float | None = None,
                roll_torque_nm: float | None = None,
                battery_kg: float | None = None,
                armature: float | None = None) -> mujoco.MjModel:
    """Compile each (xml, wide, mass, torque, timestep) combination once."""
    if mass_kg is not None and battery_kg is not None:
        raise ValueError("mass_kg scales every body; use battery_kg alone to "
                         "change just the pack")
    key = (str(xml), wide, mass_kg, torque_nm, timestep, roll_torque_nm,
           battery_kg, armature)
    if key not in _MODEL_CACHE:
        if battery_kg is not None:
            model = mujoco.MjModel.from_xml_string(
                _battery_xml(xml, battery_kg))
        else:
            model = mujoco.MjModel.from_xml_path(str(xml))
        if timestep:
            model.opt.timestep = timestep
        if wide:  # v2 joint: let the legs rotate like the movie segments
            for n in ("swing_l", "swing_r"):
                model.jnt_range[model.joint(n).id] = [-2.9, 2.9]
            for i in (2, 3):   # swing only; hip roll keeps its torso-limited range
                model.actuator_ctrlrange[i] = [-2.9, 2.9]
        if mass_kg:  # lighter build: scale mass and inertia together
            scale = mass_kg / model.body_mass[1:].sum()
            model.body_mass[1:] *= scale
            model.body_inertia[1:] *= scale
        if torque_nm:  # stronger servos: swing + hip roll torque limit
            model.actuator_forcerange[2:, :] = [-torque_nm, torque_nm]
        if roll_torque_nm:  # upgrade only the two hip-roll servos
            for n in ("roll_l", "roll_r"):
                model.actuator_forcerange[model.actuator(n).id] = \
                    [-roll_torque_nm, roll_torque_nm]
        if armature is not None:  # reflected rotor inertia of the servo + gears
            for j in range(model.njnt):
                if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                    model.dof_armature[model.jnt_dofadr[j]] = armature
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


class TarsSim:
    """Thin wrapper around a MuJoCo model of mini TARS.

    Servo realism is opt-in so the plain model stays bit-identical to the one
    the shipped policies were trained on:

    speed_torque:  clamp each MG996R's drive force to a linear speed-torque
                   envelope (stall at zero speed, zero force at no-load speed).
    deadband_deg:  ignore target changes smaller than this (deg).
    backlash_deg:  gear hysteresis on the joint target (deg of lost motion
                   on every reversal).
    armature:      joint armature (kg m^2) - the reflected rotor inertia.
    """

    def __init__(self, xml: Path = XML, wide: bool = False,
                 mass_kg: float | None = None, torque_nm: float | None = None,
                 timestep: float | None = None,
                 roll_torque_nm: float | None = None,
                 battery_kg: float | None = None,
                 speed_torque: bool = False,
                 deadband_deg: float = 0.0,
                 backlash_deg: float = 0.0,
                 armature: float | None = None):
        self.model = _load_model(xml, wide, mass_kg, torque_nm, timestep,
                                 roll_torque_nm, battery_kg, armature)
        self.data = mujoco.MjData(self.model)
        self.wide = wide
        self.torso_id = self.model.body("torso").id
        self.n_sub = max(1, int(round((1.0 / CTRL_HZ) / self.model.opt.timestep)))
        self.dt_ctrl = self.n_sub * self.model.opt.timestep
        if abs(self.dt_ctrl - 1.0 / CTRL_HZ) > 1e-9:
            raise ValueError(
                f"timestep {self.model.opt.timestep} does not divide the "
                f"{CTRL_HZ} Hz control period evenly")

        # joint addresses, resolved once
        self._qpos = {n: self.model.jnt_qposadr[self.model.joint(n).id]
                      for n in JOINT_NAMES}
        self._dof = {n: self.model.jnt_dofadr[self.model.joint(n).id]
                     for n in JOINT_NAMES}
        self.foot_geoms = (self.model.geom("foot_l").id,
                           self.model.geom("foot_r").id)

        # map actuators to their joint dof (for an energy proxy)
        self.act_dof = []
        for i in range(self.model.nu):
            jid = self.model.actuator_trnid[i, 0]
            self.act_dof.append(self.model.jnt_dofadr[jid])

        # servo realism: slew limits (match the firmware ramps) + latency
        self.slew = np.array([0.04, 0.04, 4.19, 4.19, 4.19, 4.19])  # m/s, rad/s
        self.delay_steps = 1          # 20 ms at 50 Hz
        self._ctrl_prev = np.zeros(self.model.nu)
        self._delay: deque = deque()

        # optional servo non-idealities (all off by default)
        self.speed_torque = speed_torque
        self.act_jnt = np.array([self.model.actuator_trnid[i, 0]
                                for i in range(self.model.nu)])
        self.act_qadr = self.model.jnt_qposadr[self.act_jnt]
        self.act_kp = self.model.actuator_gainprm[:, 0].copy()
        # position actuators are kp*ctrl - kp*q - kv*qvel, i.e. biasprm[2] = -kv
        self.act_kv = -self.model.actuator_biasprm[:, 2].copy()
        # stall force is the actuator's own limit; the MG996R spends it
        # linearly down to ~5.9 rad/s no-load. Only the rotary servos get the
        # envelope: the lift is a rack with its own force limit, not a servo.
        self.stall_force = np.abs(self.model.actuator_forcerange).max(axis=1)
        hinge = self.model.jnt_type[self.act_jnt] == mujoco.mjtJoint.mjJNT_HINGE
        self.no_load_speed = np.where(hinge, 5.9, np.inf)
        self.deadband = math.radians(deadband_deg)
        self.backlash = math.radians(backlash_deg)
        self._target = np.zeros(self.model.nu)
        self._backlash_eff = np.zeros(self.model.nu)
        self.standing_z = NOMINAL_Z

    # ---------------------------------------------------------------- basics
    def reset(self, settle: int = 300) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.set_ctrl(0.0, 0.0, 0.0, 0.0)
        for _ in range(settle):
            mujoco.mj_step(self.model, self.data)
        pos, _ = self.pose()
        self.standing_z = float(pos[2])   # what the legs actually hold it at
        self._ctrl_prev = np.zeros(self.model.nu)
        self._delay.clear()
        self._target = np.zeros(self.model.nu)
        self._backlash_eff = np.zeros(self.model.nu)
        return self.obs()

    def set_ctrl(self, lift_l: float, lift_r: float, swing_l: float, swing_r: float,
                 roll_l: float = 0.0, roll_r: float = 0.0):
        self.data.ctrl[:] = [lift_l, lift_r, swing_l, swing_r, roll_l, roll_r]

    def step(self, ctrl=None):
        if ctrl is not None:
            self.set_ctrl(*ctrl)
        # hobby servos cannot jump: slew-limit the commanded target
        lim = self.slew * self.dt_ctrl
        self._ctrl_prev = np.clip(self.data.ctrl, self._ctrl_prev - lim,
                                 self._ctrl_prev + lim)
        # and they respond with a short latency
        self._delay.append(self._ctrl_prev.copy())
        while len(self._delay) > self.delay_steps + 1:
            self._delay.popleft()
        target = self._servo_target(self._delay[0])
        self.data.ctrl[:] = target
        if not self.speed_torque:
            mujoco.mj_step(self.model, self.data, nstep=self.n_sub)
            return
        for _ in range(self.n_sub):
            self.data.ctrl[:] = self._torque_speed_target(target)
            mujoco.mj_step(self.model, self.data)
        self.data.ctrl[:] = target

    def _servo_target(self, target: np.ndarray) -> np.ndarray:
        """Apply gear backlash (hysteresis) then the servo deadband.

        Backlash: the output only follows once the input leaves a band of
        width ``backlash`` around the last output, so each reversal loses that
        much motion. Deadband: a target move smaller than ``deadband`` is not
        resolved and the previous target is held.
        """
        if self.backlash > 0:
            half = 0.5 * self.backlash
            hi = self._backlash_eff + half
            lo = self._backlash_eff - half
            self._backlash_eff = np.where(target > hi, target - half,
                                          np.where(target < lo, target + half,
                                                   self._backlash_eff))
        else:
            self._backlash_eff = target
        if self.deadband > 0:
            moved = np.abs(self._target - self._backlash_eff) >= self.deadband
            self._target = np.where(moved, self._backlash_eff, self._target)
        else:
            self._target = self._backlash_eff
        return self._target.copy()

    def _torque_speed_target(self, target: np.ndarray) -> np.ndarray:
        """Position targets that respect the speed-torque curve.

        A MuJoCo position actuator delivers ``kp*err - kv*v``. Capping only
        the P term leaves ``kv`` as an extra brake, which yields an effective
        no-load speed of ~0.5 rad/s instead of ~5.9 and a full-torque brake at
        speed. Instead the NET force is clamped to what the motor can make at
        the current speed, ``tau(v) = tau_stall * max(0, 1 - |v|/v_noload)``,
        and the target is solved back from that force:
        ``kp*err = F_clamped + kv*v``.
        """
        q = self.data.qpos[self.act_qadr]
        v = self.data.qvel[self.act_dof]
        speed = np.abs(v)
        frac = np.clip(1.0 - speed / self.no_load_speed, 0.0, 1.0)
        tau = self.stall_force * frac
        force = self.act_kp * (target - q) - self.act_kv * v
        force = np.clip(force, -tau, tau)
        return q + (force + self.act_kv * v) / np.maximum(self.act_kp, 1e-9)

    # ---------------------------------------------------------------- state
    def pose(self):
        d = self.data
        pos = d.xpos[self.torso_id].copy()
        R = d.xmat[self.torso_id].reshape(3, 3)
        pitch = math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))  # yaw-invariant
        return pos, pitch

    def yaw(self) -> float:
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def roll(self) -> float:
        """Yaw-invariant torso roll (rad)."""
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        return math.atan2(R[2, 1], R[2, 2])

    def joint(self, name: str) -> float:
        return float(self.data.qpos[self._qpos[name]])

    def joint_vel(self, name: str) -> float:
        return float(self.data.qvel[self._dof[name]])

    def obs(self, pose=None) -> np.ndarray:
        pos, pitch = pose or self.pose()
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        roll = math.atan2(R[2, 1], R[2, 2])      # yaw-invariant roll
        # (same as self.roll())
        joints = [self.joint(n) for n in JOINT_NAMES]
        vels = [self.joint_vel(n) for n in JOINT_NAMES]
        vel = self.data.qvel[:3]                 # root linear velocity
        pitch_rate = float(self.data.qvel[4])    # root angular velocity about y
        roll_rate = float(self.data.qvel[3])     # root angular velocity about x
        return np.array(
            [pos[2] - self.standing_z, pitch, pitch_rate, roll, roll_rate,
             *joints, *vels, *vel],
            dtype=np.float32,
        )

    def up(self) -> float:
        """World z component of the torso's body z axis (1 upright, 0 on its
        side, -1 fully inverted) - the attitude the IMU actually reports."""
        return float(self.data.xmat[self.torso_id].reshape(3, 3)[2, 2])

    def fallen(self, pose=None) -> bool:
        """Upright test on the torso's world up-axis - catches roll-over too."""
        pos, pitch = pose or self.pose()
        return pos[2] < 0.13 or self.up() < 0.5

    def power(self) -> float:
        """Instantaneous mechanical actuator power (W) - an energy proxy."""
        p = 0.0
        for i, dof in enumerate(self.act_dof):
            p += abs(self.data.actuator_force[i] * self.data.qvel[dof])
        return p

    def contacts(self) -> tuple[bool, bool]:
        """(left foot on ground, right foot on ground)."""
        hit = [False, False]
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for j, gid in enumerate(self.foot_geoms):
                if c.geom1 == gid or c.geom2 == gid:
                    hit[j] = True
        return hit[0], hit[1]

    def foot_load(self) -> float:
        """Vertical contact force carried by the feet (N), a weight proxy.

        Sums the normal component of every foot contact, projected on world z.
        Standing on both feet gives ~the robot's weight; a foot merely
        brushing the floor gives a few N, so callers can normalise by weight.
        """
        left, right = self.foot_loads()
        return left + right

    def foot_loads(self) -> tuple[float, float]:
        """Vertical contact force on (left, right) foot in newtons."""
        loads = [0.0, 0.0]
        res = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for j, gid in enumerate(self.foot_geoms):
                if c.geom1 == gid or c.geom2 == gid:
                    mujoco.mj_contactForce(self.model, self.data, i, res)
                    # contact frame: first axis is the normal (column 0)
                    frame = np.asarray(c.frame).reshape(3, 3)
                    loads[j] += abs(res[0] * frame[2, 0])
        return loads[0], loads[1]

    def _foot_contact_metrics(self) -> list[tuple[float, float, float]]:
        """Per-foot-contact (normal N, horizontal slip m/s, friction ratio)."""
        out = []
        res = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            gid = None
            for g in self.foot_geoms:
                if c.geom1 == g or c.geom2 == g:
                    gid = g
                    break
            if gid is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, res)
            normal = abs(float(res[0]))
            tang = math.hypot(float(res[1]), float(res[2]))
            mujoco.mj_objectVelocity(self.model, self.data,
                                     mujoco.mjtObj.mjOBJ_GEOM, gid, res, 0)
            rpos = c.pos - self.data.geom_xpos[gid]
            vlin = res[3:6] + np.cross(res[0:3], rpos)
            slip = math.hypot(float(vlin[0]), float(vlin[1]))
            ratio = tang / max(normal, 1e-6)
            out.append((normal, slip, ratio))
        return out

    def foot_slip(self) -> float:
        """Load-weighted mean horizontal speed (m/s) of foot contacts.

        Zero for a planted or purely rolling contact, positive when the sole
        is skating along the ground. Contact rows with ~zero normal force
        (a grazing swing foot) carry no weight, so they cannot dilute the
        slip of the loaded foot. Used by the walk reward/diagnostics to
        reject sliding gaits rather than rewarding forward drift at any cost.
        """
        metrics = self._foot_contact_metrics()
        total_load = sum(m[0] for m in metrics)
        if total_load <= 1e-9:
            return 0.0
        return float(sum(m[0] * m[1] for m in metrics) / total_load)

    def foot_friction_ratio(self) -> tuple[float, float]:
        """(load-weighted mean, max) tangential/normal force ratio on feet.

        Near 1.0 means the foot is on the friction cone, about to slide.
        """
        metrics = self._foot_contact_metrics()
        total_load = sum(m[0] for m in metrics)
        if total_load <= 1e-9:
            return 0.0, 0.0
        mean = sum(m[0] * m[2] for m in metrics) / total_load
        peak = max(m[2] for m in metrics)
        return float(mean), float(peak)

    def servo_load(self) -> float:
        """Peak actuator force as a fraction of its limit (1.0 = saturated)."""
        force = np.abs(self.data.actuator_force)
        limit = np.maximum(np.abs(self.model.actuator_forcerange[:, 0]), 1e-6)
        return float(np.max(force / limit))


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
                 balance: float, seed: int, wide: bool = False,
                 target: float | None = None) -> dict:
    sim = TarsSim(wide=wide)
    sim.reset()

    x0 = sim.pose()[0][0]
    n = int(duration * CTRL_HZ)
    energy = 0.0
    fell_at = None
    xs, zs, ps = [], [], []
    sl, sr, ll, lr = [], [], [], []
    rl, rr = [], []
    cl_, cr_, loads = [], [], []

    for k in range(n):
        t = k * sim.dt_ctrl
        ctrl = scripted_gait(sim, t, freq, amp, lift, balance)
        sim.step(ctrl)
        energy += sim.power() * sim.dt_ctrl
        pos, pitch = sim.pose()
        xs.append(pos[0] - x0)
        zs.append(pos[2])
        ps.append(pitch)
        sl.append(sim.joint("swing_l"))
        sr.append(sim.joint("swing_r"))
        ll.append(sim.joint("lift_l"))
        lr.append(sim.joint("lift_r"))
        rl.append(sim.joint("roll_l"))
        rr.append(sim.joint("roll_r"))
        cl, cr = sim.contacts()
        cl_.append(cl)
        cr_.append(cr)
        loads.append(sim.servo_load())
        if fell_at is None and sim.fallen():
            fell_at = t
            break
        if target is not None and xs[-1] >= target:
            break

    elapsed = len(xs) * sim.dt_ctrl
    reached = target is not None and bool(xs) and xs[-1] >= target
    load_arr = np.asarray(loads) if loads else np.zeros(1)
    result = {
        "duration_s": round(elapsed, 2),
        "distance_m": round(xs[-1] if xs else 0.0, 3),
        "avg_speed_m_s": round((xs[-1] / elapsed) if xs and elapsed else 0.0, 3),
        "target_m": target,
        "reached": reached,
        "fell_at_s": None if fell_at is None else round(fell_at, 2),
        "survived": fell_at is None,
        "energy_j": round(energy, 2),
        "max_servo_load": round(float(load_arr.max()), 2),
        "pct_over_70_load": round(float((load_arr > 0.7).mean() * 100), 1),
        "double_support_pct": round(
            float((np.asarray(cl_) & np.asarray(cr_)).mean() * 100)
            if cl_ else 0.0, 1),
        "trace": {"x": xs, "z": zs, "pitch": ps,
                  "sl": sl, "sr": sr, "ll": ll, "lr": lr,
                  "rl": rl, "rr": rr, "cl": cl_, "cr": cr_,
                  "load": [round(v, 3) for v in loads]},
    }
    return result


# ---------------------------------------------------------------- RL env
# Turn reward v4 coefficients. Rationale, measured in this sim (50 Hz,
# max_steps=400 = 8 s, standing_z ~= 0.212 m):
#   * A random-action episode turns at |yaw rate| ~0.8-0.9 rad/s on average
#     (peak 5-8 rad/s), and the old turn PPO policies hit ~1.7 rad/s before
#     falling in 40-60 steps. 0.8 rad/s is therefore a reachable, not a
#     trivial, target rate; +-0.5 rad/s sigma accepts 0.3-1.3 rad/s.
#   * rate_w=3.0/step is the main dense signal (max 1200 per 400 steps).
#   * progress_w=8.0/rad telescopes to 12.6 for the full 90 deg, so a policy
#     that actually reaches the goal gains more than it loses to the small
#     balance penalties (typically ~0.2/step), without an unbounded dyaw.
#   * up_w=2.0: 0.08/step at up=0.99, 0.5 at up=0.70, 0.9 at the 0.5 fall
#     threshold - pressure grows sharply exactly where balance is lost.
#   * height_w=2.0 * |z-standing_z|: normal wobble is 3-10 mm (0.01-0.02),
#     a 5 cm squat costs 0.1/step.
#   * pitch_w=1.0 * |pitch|: 0.09/step at the random-policy mean, 0.5 at 30 deg.
#   * drift_w=3.0 beyond drift_allow=0.10 m: walking 2 m away costs 5.7/step,
#     more than the maximum rate reward, so turning in place always wins.
#   * smooth_w=0.05 * sum|da|: max 0.6/step (all six actions flip 2), a typical
#     policy ~0.05-0.1; an energy tie-breaker, not a shaper.
#   * power_w=0.002 * W: mean measured power 2.4 W, peak 7 W -> 0.005-0.014.
#   * alive=0.5/step (200 over an episode) keeps standing valuable; a fall
#     costs 100 once, about twice the success bonus, and forfeits the rest.
TURN_V4 = {
    "rate_w": 3.0, "rate_sigma": 0.5, "progress_w": 8.0,
    "up_w": 2.0, "up_ref": 0.95, "height_w": 2.0, "pitch_w": 1.0,
    "drift_w": 3.0, "drift_allow": 0.10, "smooth_w": 0.05,
    "power_w": 0.002, "alive": 0.5, "success_bonus": 50.0, "fall_pen": 100.0,
}

# Staged self-righting: (up-axis threshold, name). The torso up-axis is 1 when
# standing, 0 lying on its side/back, -1 inverted. A fallen start is drawn
# with |up| <= fallen_max_up (0.3), so:
#   0.5 - reoriented: lying stably on the belly/back or rolled onto the feet;
#   0.7 - over feet: the feet are under the COM, the robot can push;
#   0.9 - standing: what the old single success test measured.
# Success at a stage means holding the threshold for upright_steps in a row.
GETUP_STAGES = ((0.5, "reoriented"), (0.7, "over_feet"), (0.95, "standing"))

# Get-up reward. Measured in this sim (50 Hz, 400 steps = 8 s):
#   * A fallen start has |up| <= 0.3 and torso z 0.08-0.12 m; standing is
#     up = 1 and z ~ 0.212 m. The up potential spans -0.3 -> 0.9 = 1.2 units,
#     the height potential ~0.11 m.
#   * Weight is 16.1 N. One leg makes at most 10.5 N at the stock 1.08 Nm
#     (cannot carry the robot) and 19.4 N at 2 Nm (1.2x weight), so the
#     weight-bearing term is normalised by weight and only pays with the
#     stronger servo.
#   * The old reward paid 0.1 alive/step (40/episode) plus 0.02 per action
#     unit (20-30/episode) against a reachable up potential of ~2.5, so lying
#     still won. Here alive + action penalties total < 1.5 per episode.
GETUP = {
    "up_w": 2.0,          # 1.2 up span -> 2.4, the dominant potential
    "height_w": 12.0,     # 0.11 m -> 1.3, about one stage
    "support_w": 0.5,     # potential for putting a foot on the ground
    "bearing_w": 0.01,    # per step, <= 4 over 400 steps at full weight
    "stand_w": 0.25,      # dense bonus near true standing height/attitude
    "stand_height_scale": 0.15,  # gradient spans the full 10 cm lift range
    "both_w": 0.03,       # per step both feet in contact (breaks one-foot prop)
    "neutral_w": 0.15,    # upright+planted legs brought under the torso:
                          # zero/neutral targets lift the torso to standing
    "settle_action_w": 0.20,  # per sum|a| when upright (contact or airborne):
                              # settle to neutral targets so the torso rises
    "power_w": 1e-4,      # ~3 W mean -> 0.12 over an episode
    "action_w": 2e-4,     # random policy ~7 units/step -> <= 0.6
    "alive": 1e-3,        # 0.4/episode, a sixth of the up potential
    "stage_bonus": (0.5, 1.0, 20.0),  # 21.5 for the full stand
    # True standing test. The old success test was only "up > 0.9 with one
    # foot touching", which latched a robot propped upright on its torso
    # bottom at z~0.10 m (half standing height). These thresholds require the
    # torso at standing height, nearly vertical, both feet loaded, and low
    # root speed, held for standing_steps.
    "stand_up": 0.95,
    "stand_height_tol": 0.03,
    "stand_load_frac": 0.8,
    "stand_min_foot_load_frac": 0.1,
    "stand_ang_speed": 1.0,
    "stand_vert_speed": 0.15,
}

# Walk reward v5: physical-realism retrain after the v1 policy turned out to
# lean ~15 deg and saturate 2 Nm swing/roll torque for >60% of contacts while
# skating at 0.17 m/s contact slip. v1 paid ~10/step for forward progress
# against ~0.3/step posture/torque shaping, so it bought speed with servo
# destruction. v5 keeps the forward term but adds direct costs for torque
# demand, foot slip, posture tilt, crouching and action chatter; the servos
# are expected to be rated around 2 Nm (DS3218 class) and stay well below it.
WALK_V5 = {
    "fwd_w": 2000.0,
    "pitch_w": 3.0,        # per rad torso pitch
    "roll_w": 1.5,         # per rad torso roll
    "height_w": 8.0,       # per metre |z - standing_z|
    "torque_w": 2.0,       # per sum((|tau|/limit)^2) over all 6 actuators
    "slip_w": 4.0,         # per m/s mean foot-contact slip speed
    "action_w": 0.02,      # per sum(a^2)
    "smooth_w": 0.02,      # per sum|a - a_prev|
    "support_w": 0.25,     # both feet in contact
    "power_w": 0.01,       # per W actuator power
    "alive": 0.5,
    "fall_pen": 100.0,
}

# Walk reward v6: bounded-progress, clean-gait reward for hardware-realistic
# observation training.  v5 still bought skating because forward progress was
# unbounded (~10/step) against a few units of shaping, and it had no heading
# observation for straight-line control.  v6 caps progress at a realistic
# target speed, charges actuator overload/friction-cone saturation directly,
# and includes a default straight-line cost when the heading observation is
# on.  The policy must earn its forward reward with low tilt, low slip, no
# saturated servos and a stable heading.
WALK_V6 = {
    "speed_w": 2500.0,     # per metre of progress, capped per step
    "target_speed": 0.18,  # m/s; extra speed earns no forward reward
    "pitch_w": 8.0,        # per rad torso pitch
    "roll_w": 3.0,         # per rad torso roll
    "height_w": 8.0,       # per metre |z - standing_z|
    "torque_w": 2.0,       # per sum((|tau|/limit)^2)
    "overload_ratio": 0.65,
    "overload_w": 8.0,     # per sum(max(|tau|/limit - ratio, 0)^2)
    "slip_w": 12.0,        # per m/s mean foot-contact slip speed
    "friction_allow": 0.70,
    "friction_w": 10.0,    # per max(peak ratio - allow, 0)^2
    "action_w": 0.02,      # per sum(a^2)
    "smooth_w": 0.02,      # per sum|a - a_prev|
    "support_w": 0.03,     # both feet in contact (tiny: don't pay standing)
    "power_w": 0.005,      # per W actuator power
    "straight_w": 0.5,     # default straight-line cost (plus --straight-weight)
    "yaw_rate_w": 0.05,    # per (rad/s)^2 root yaw rate
    "alive": 0.05,         # low: standing still must not out-earn walking
    "fall_pen": 150.0,     # meaningful but not enough to freeze at standstill
}

# Walk reward v7: multiplicative physical-quality shaping on top of a capped
# forward reward.  In v6, penalties were added directly; a tilted/slipping gait
# could have negative reward per step, which made an early fall *better* than
# staying upright and caused PPO to oscillate between standing still and a 1 s
# lunge.  Here every upright step starts from a small positive alive reward,
# forward reward is divided by (1 + physical cost), and only an actual fall
# subtracts a large terminal penalty.  Bad gaits still earn less than clean
# gaits and standing earns least of the forward modes, but falling can never
# be used to escape negative costs.
WALK_V7 = {
    "speed_w": 2500.0,     # per metre of capped progress, before quality
    "target_speed": 0.18,  # m/s
    "pitch_w": 6.0,        # per rad torso pitch
    "roll_w": 3.0,         # per rad torso roll
    "height_w": 8.0,       # per metre |z - standing_z|
    "torque_w": 2.0,       # per sum((|tau|/limit)^2)
    "overload_ratio": 0.65,
    "overload_w": 8.0,     # per sum(max(|tau|/limit - ratio, 0)^2)
    "slip_w": 10.0,        # per m/s mean foot-contact slip speed
    "friction_allow": 0.70,
    "friction_w": 5.0,     # per max(peak friction ratio - allow, 0)^2
    "action_w": 0.02,      # per sum(a^2)
    "smooth_w": 0.02,      # per sum|a - a_prev|
    "power_w": 0.01,       # per W actuator power
    "straight_w": 0.5,     # default straight-line cost (plus --straight-weight)
    "yaw_rate_w": 0.05,    # per (rad/s)^2 root yaw rate
    "alive": 0.20,         # positive every upright step
    "fall_pen": 150.0,     # terminal penalty on falling
}

# Walk reward v8: additive clean-gait objective with a positive reward floor.
# Life reward for walking slowly enough to be clean is large, each physical
# imperfection subtracts a linear cost, and the result is clamped just above
# zero while upright.  Unlike v6, a bad gait cannot make the per-step reward
# negative (so falling is never a way to escape cost); unlike v7's
# multiplicative quality, cost gradients stay linear even for rough gaits.
WALK_V8 = {
    "speed_w": 3000.0,     # per metre of capped progress
    "target_speed": 0.12,  # m/s realistic target; extra speed earns nothing
    "pitch_w": 3.0,        # per rad torso pitch
    "roll_w": 1.5,         # per rad torso roll
    "height_w": 4.0,       # per metre |z - standing_z|
    "torque_w": 1.0,       # per sum((|tau|/limit)^2)
    "overload_ratio": 0.65,
    "overload_w": 4.0,     # per sum(max(|tau|/limit - ratio, 0)^2)
    "slip_w": 5.0,         # per m/s mean foot-contact slip speed
    "friction_allow": 0.65,
    "friction_w": 4.0,     # per max(peak friction ratio - allow, 0)^2
    "action_w": 0.01,      # per sum(a^2)
    "smooth_w": 0.01,      # per sum|a - a_prev|
    "support_w": 0.0,      # no standing bonus (prevents freezing)
    "power_w": 0.005,      # per W actuator power
    "straight_w": 0.3,     # default straight-line cost (plus --straight-weight)
    "yaw_rate_w": 0.03,    # per (rad/s)^2 root yaw rate
    "alive": 0.20,
    "reward_floor": 0.02,  # keep every upright step positive
    "fall_pen": 150.0,
}

# Walk reward v9: strong physical costs with a dominant terminal fall penalty.
# v8's linear costs were still small relative to forward reward, so the learned
# gait stayed at ~20 deg pitch / 60% servo saturation. v9 doubles the physical
# weights and makes falling overwhelmingly unattractive (fall_pen 5000) so
# PPO cannot escape negative per-step cost by falling. Standing still earns
# only the tiny alive term, while a clean 0.10 m/s gait earns positive net
# reward.
WALK_V9 = {
    "speed_w": 3000.0,     # per metre of capped progress
    "target_speed": 0.10,  # m/s realistic clean target
    "pitch_w": 6.0,        # per rad torso pitch
    "roll_w": 3.0,         # per rad torso roll
    "height_w": 8.0,       # per metre |z - standing_z|
    "torque_w": 2.0,       # per sum((|tau|/limit)^2)
    "overload_ratio": 0.65,
    "overload_w": 8.0,     # per sum(max(|tau|/limit - ratio, 0)^2)
    "slip_w": 10.0,        # per m/s mean foot-contact slip speed
    "friction_allow": 0.65,
    "friction_w": 8.0,     # per max(peak friction ratio - allow, 0)^2
    "action_w": 0.02,      # per sum(a^2)
    "smooth_w": 0.02,      # per sum|a - a_prev|
    "support_w": 0.0,
    "power_w": 0.01,       # per W actuator power
    "straight_w": 0.5,     # default straight-line cost (plus --straight-weight)
    "yaw_rate_w": 0.05,    # per (rad/s)^2 root yaw rate
    "alive": 0.02,
    "fall_pen": 5000.0,    # survival dominates any transient cost saving
}

# Walk reward v10: forward-speed gate plus a large positive clean-gait bonus.
# Rewards stay non-negative while upright (standing still = 0; falling = large
# terminal penalty), so PPO cannot trade survival for negative-cost escape.
# Once the robot reaches the modest target speed, all remaining gradient goes
# into the physical-cost denominator that scales the clean-gait bonus.
WALK_V10 = {
    "speed_w": 3.0,        # reward/step at capped target speed
    "target_speed": 0.10,  # m/s realistic clean target
    "clean_w": 60.0,       # per-step bonus at zero physical cost
    "pitch_w": 10.0,       # per rad torso pitch
    "roll_w": 5.0,         # per rad torso roll
    "height_w": 8.0,       # per metre |z - standing_z|
    "torque_w": 4.0,       # per sum((|tau|/limit)^2)
    "overload_ratio": 0.65,
    "overload_w": 12.0,    # per sum(max(|tau|/limit - ratio, 0)^2)
    "slip_w": 20.0,        # per m/s mean foot-contact slip speed
    "friction_allow": 0.65,
    "friction_w": 12.0,    # per max(peak friction ratio - allow, 0)^2
    "action_w": 0.05,      # per sum(a^2)
    "smooth_w": 0.05,      # per sum|a - a_prev|
    "support_w": 0.0,
    "power_w": 0.02,       # per W actuator power
    "straight_w": 1.0,     # default straight-line cost (plus --straight-weight)
    "yaw_rate_w": 0.10,    # per (rad/s)^2 root yaw rate
    "alive": 0.0,
    "fall_pen": 2000.0,
}

# Walk reward v11: rescaled v10. The v10 reward had a large dynamic range
# (clean bonus 60, fall penalty 2000), so VecNormalize reward statistics were
# dominated by rare falls and step-size gradients were tiny. Keeping the same
# physical cost terms ~5x smaller makes the clean bonus ~O(1-6) per step and
# the fall penalty 300; the forward speed gate (0.10 m/s) still pays 3/step.
WALK_V11 = {
    "speed_w": 3.0,        # reward/step at capped target speed
    "target_speed": 0.10,  # m/s realistic clean target
    "clean_w": 6.0,        # per-step bonus at zero physical cost
    "pitch_w": 2.0,        # per rad torso pitch
    "roll_w": 1.0,         # per rad torso roll
    "height_w": 1.5,       # per metre |z - standing_z|
    "torque_w": 0.7,       # per sum((|tau|/limit)^2)
    "overload_ratio": 0.65,
    "overload_w": 2.0,     # per sum(max(|tau|/limit - ratio, 0)^2)
    "slip_w": 3.5,         # per m/s mean foot-contact slip speed
    "friction_allow": 0.65,
    "friction_w": 2.0,     # per max(peak friction ratio - allow, 0)^2
    "action_w": 0.01,      # per sum(a^2)
    "smooth_w": 0.01,      # per sum|a - a_prev|
    "support_w": 0.0,
    "power_w": 0.005,      # per W actuator power
    "straight_w": 0.2,     # default straight-line cost (plus --straight-weight)
    "yaw_rate_w": 0.02,    # per (rad/s)^2 root yaw rate
    "alive": 0.0,
    "fall_pen": 300.0,
}

# Walk reward v12: v11 clean-gait shaping with stronger slip/torque/overload
# weights, for fine-tuning an already upright hardware-obs policy.  The
# clean-gait bonus is still gated by forward speed and rewards stay
# non-negative while upright.
WALK_V12 = {
    "speed_w": 3.0,        # reward/step at capped target speed
    "target_speed": 0.10,  # m/s realistic clean target
    "clean_w": 6.0,        # per-step bonus at zero physical cost
    "pitch_w": 3.0,        # per rad torso pitch
    "roll_w": 1.5,         # per rad torso roll
    "height_w": 1.5,       # per metre |z - standing_z|
    "torque_w": 2.0,       # per sum((|tau|/limit)^2)
    "overload_ratio": 0.65,
    "overload_w": 6.0,     # per sum(max(|tau|/limit - ratio, 0)^2)
    "slip_w": 15.0,        # per m/s mean foot-contact slip speed
    "friction_allow": 0.65,
    "friction_w": 6.0,     # per max(peak friction ratio - allow, 0)^2
    "action_w": 0.02,      # per sum(a^2)
    "smooth_w": 0.02,      # per sum|a - a_prev|
    "support_w": 0.0,
    "power_w": 0.01,       # per W actuator power
    "straight_w": 0.3,     # default straight-line cost (plus --straight-weight)
    "yaw_rate_w": 0.03,    # per (rad/s)^2 root yaw rate
    "alive": 0.0,
    "fall_pen": 300.0,
}


class TarsEnv:
    """Minimal Gym-style env (no gym dependency) for training a walking policy.

    obs:  [torso_dz, pitch, pitch_rate, roll, roll_rate, 6 joint pos,
           6 joint vel, 3 root vel, contacts?, (yaw_err, yaw_rate)?,
           sin/cos clock]
    act:  6 continuous values in [-1, 1] -> lift/swing/roll targets

    task="getup" starts from a random fallen attitude and rewards a staged
    up-axis/COM-height/foot-load potential (see GETUP and GETUP_STAGES). It
    uses the wide +/-166 deg leg joint by default (``wide=None`` -> wide only
    for getup), and its observation drops contacts and root linear velocity
    (the real robot has neither sensor), so it is what the IMU, encoders and
    commanded joints can actually measure.
    """

    def __init__(self, max_steps: int = 2000, seed: int = 0, task: str = "walk",
                 sensor_noise: bool = False, randomize: bool = True,
                 mass_kg: float | None = None, torque_nm: float | None = None,
                 reward_preset: str = "v1", obs_feedback: str = "measured",
                 obs_features: str = "full",
                 roll_torque_nm: float | None = None,
                 battery_kg: float | None = None,
                 speed_torque: bool = False, deadband_deg: float = 0.0,
                 backlash_deg: float = 0.0, armature: float | None = None,
                 upright_steps: int = 5, standing_steps: int = 25,
                 fallen_max_up: float = 0.3,
                 latency_range: tuple[int, int] | None = None,
                 noise_scale: float = 1.0,
                 torque_range: tuple[float, float] | None = None,
                 friction_range: tuple[float, float] | None = None,
                 softness_range: tuple[float, float] | None = None,
                 jitter_scale: float = 1.0,
                 turn_target_deg: float = 90.0, turn_rate: float = 0.8,
                 turn_tol_deg: float = 15.0, wide: bool | None = None,
                 straight_weight: float = 0.0,
                 hardware_obs: bool = False,
                 height_sensor: bool = False,
                 heading_obs: bool = False):
        # wide=None keeps every existing task on the stock joint; getup opts
        # into the +/-166 deg v2 joint so a foot can reach the floor from an
        # inverted pose (the joint range is a limit, not the action scale).
        self.wide = (task == "getup") if wide is None else bool(wide)
        self.sim = TarsSim(mass_kg=mass_kg, torque_nm=torque_nm,
                           roll_torque_nm=roll_torque_nm,
                           battery_kg=battery_kg, speed_torque=speed_torque,
                           deadband_deg=deadband_deg,
                           backlash_deg=backlash_deg, armature=armature,
                           wide=self.wide)
        # Domain randomization, all off by default (backward compatible).
        # A torque range rewrites the actuator force limits and a surface
        # range rewrites geom friction/solref every episode, so this env gets
        # its own model instead of the shared cache entry.
        if (torque_range is not None or friction_range is not None
                or softness_range is not None):
            self.sim.model = copy.deepcopy(self.sim.model)
            self.sim.data = mujoco.MjData(self.sim.model)
        self.latency_range = latency_range
        self.noise_scale = float(noise_scale)
        self.torque_range = torque_range
        # Contact-surface randomization edits the model's geom fields, so keep
        # the authored values to rescale from at the start of every episode.
        self.friction_range = friction_range
        self.softness_range = softness_range
        self.floor_geom = self.sim.model.geom("floor").id
        self._base_geom_friction = self.sim.model.geom_friction.copy()
        self._base_geom_solref = self.sim.model.geom_solref.copy()
        self.friction_mu = None
        self.softness_tau = None
        self.jitter_scale = float(jitter_scale)
        self._base_delay = self.sim.delay_steps
        self._base_forcerange = self.sim.model.actuator_forcerange.copy()
        # nominal swing torque, used as the reference for the sampled range
        self._base_torque_nm = float(np.abs(self._base_forcerange[2:]).max())
        self.delay_steps = self._base_delay
        self.torque_mult = 1.0
        self.torque_nm = self._base_torque_nm
        self.max_steps = max_steps
        self.n_steps = 0
        self.task = task
        self.sensor_noise = sensor_noise
        self.randomize = randomize
        self.reward_preset = reward_preset
        # Walk only: weight of the straight-line penalty on lateral offset and
        # heading error (0 = pure forward-distance reward, the original task).
        self.straight_weight = float(straight_weight)
        self._walk_y0 = 0.0
        self._walk_yaw0 = 0.0
        self.turn_target_deg = float(turn_target_deg)
        self.turn_rate = float(turn_rate)      # target |yaw rate|, rad/s
        self.turn_tol_deg = float(turn_tol_deg)
        # turn v4 state, initialised by reset()
        self._turn_yaw0 = 0.0
        self._turn_target = 0.0
        self._turn_prev_err = 0.0
        self._turn_xy0 = np.zeros(2)
        self.obs_feedback = obs_feedback
        self.obs_features = obs_features
        # Match tars/firmware/tars_gait/policy_runtime.h layout_observation():
        # no torso height sensor, no joint-velocity sensor, no root linear
        # velocity, no foot switches. Training/eval with hardware_obs=True
        # removes the privileged-state gap instead of discovering it on the
        # real robot.
        self.hardware_obs = bool(hardware_obs)
        # With a downward height sensor fitted, the height-error channel stays
        # real under hardware_obs (e.g. getup policy); without it firmware
        # zeros that channel.
        self.height_sensor = bool(height_sensor)
        # Optional heading channels (relative yaw since reset + yaw rate) for
        # straight-line walking.  These are measurable on hardware by
        # integrating the IMU yaw gyro, so hardware_obs does NOT zero them.
        self.heading_obs = bool(heading_obs)
        self._heading_yaw0 = 0.0
        self._last_action = np.zeros(6)
        self._last_ctrl = np.zeros(6)
        # getup: upright counts as up-axis > 0.9 for this many steps in a row
        self.upright_steps = upright_steps
        self.standing_steps = standing_steps
        self.upright_up = GETUP_STAGES[-1][0]
        self.fallen_max_up = fallen_max_up
        self._last_up = 0.0
        self._last_z = 0.0
        self._upright_count = 0
        self.init_up = 0.0
        self.init_roll = 0.0
        self.init_pitch = 0.0
        # getup staged success state (thresholds from GETUP_STAGES)
        self.stage_thresholds = tuple(t for t, _ in GETUP_STAGES)
        self._stage_counts = [0] * len(GETUP_STAGES)
        self._stage_reached = [False] * len(GETUP_STAGES)
        self._stage_times: list = [None] * len(GETUP_STAGES)
        self._last_support = 0.0
        self._max_up = 0.0
        self._max_z = 0.0
        self._min_stand_height_err = 0.0
        # the wide joint's full travel is usable; the stock joint stays at the
        # original +-0.6 rad action scale
        self.swing_scale = 0.6
        if self.wide:
            self.swing_scale = float(np.abs(
                self.sim.model.actuator_ctrlrange[2:4]).max())
        self.weight_n = float(-self.sim.model.opt.gravity[2]
                              * self.sim.model.body_mass.sum())
        roll = 2 if obs_features in ("roll", "full") else 0
        contact = 2 if (obs_features == "full" and task != "getup") else 0
        root_vel = 0 if task == "getup" else 3
        heading = 2 if self.heading_obs else 0
        self.obs_dim = (17 + root_vel + roll + contact + heading)
        self.act_dim = 6
        self.rng = np.random.default_rng(seed)
        self.noise_rng = np.random.default_rng(0)
        self.gyro_bias = 0.0

    def _randomize_surface(self, r):
        """Resample contact friction and/or compliance for this episode.

        MuJoCo combines the two geoms' contact parameters, so the floor alone
        does not set the contact: friction is the element-wise maximum of the
        pair and the solref time constants are averaged (equal solmix). Both
        the floor and the foot geoms are therefore written, making the sampled
        value the effective contact value. No-op (and no rng draw) when both
        ranges are None.
        """
        model = self.sim.model
        if self.friction_range is not None:
            lo, hi = self.friction_range
            self.friction_mu = float(r.uniform(lo, hi))
            for gid in (self.floor_geom, *self.sim.foot_geoms):
                base = self._base_geom_friction[gid]
                # Scale the whole vector so sliding becomes mu while the
                # authored torsional/rolling ratios are preserved.
                scale = self.friction_mu / base[0] if base[0] > 0 else 1.0
                model.geom_friction[gid] = base * scale
        if self.softness_range is not None:
            lo, hi = self.softness_range
            self.softness_tau = float(r.uniform(lo, hi))
            for gid in (self.floor_geom, *self.sim.foot_geoms):
                solref = self._base_geom_solref[gid].copy()
                solref[0] = self.softness_tau   # cheap compliance proxy
                model.geom_solref[gid] = solref

    def reset(self, randomize: bool = False, rng=None):
        """Reset; with randomize, add manufacturing-tolerance noise so the
        policy can't overfit to one exact initial state. task="getup" always
        starts from a random fallen attitude, drawn deterministically from
        the seeded rng."""
        self.n_steps = 0
        r = rng or self.rng
        # Surface parameters are model state that the settle inside
        # sim.reset() already feels, so resample them first.
        self._randomize_surface(r)
        self.sim.reset()
        # Resample domain randomization once per episode from the seeded rng,
        # so a run stays reproducible per seed.
        self.delay_steps = self._base_delay
        if self.latency_range is not None:
            lo, hi = self.latency_range
            self.delay_steps = int(r.integers(lo, hi + 1))
        self.sim.delay_steps = self.delay_steps
        if self.torque_range is not None:
            lo, hi = self.torque_range
            self.torque_nm = float(r.uniform(lo, hi))
            self.torque_mult = (self.torque_nm / self._base_torque_nm
                                if self._base_torque_nm > 0 else 1.0)
            fr = self._base_forcerange.copy()
            fr[2:, :] *= self.torque_mult     # swing + hip roll servos
            self.sim.model.actuator_forcerange[:] = fr
        else:
            self.torque_nm = self._base_torque_nm
            self.torque_mult = 1.0
        if self.task == "getup":
            self._reset_fallen(r)
        elif randomize:
            d = self.sim.data
            j = self.jitter_scale
            for name in ("swing_l", "swing_r"):
                d.qpos[self.sim._qpos[name]] += r.uniform(-0.03 * j, 0.03 * j)
            for name in ("lift_l", "lift_r"):
                d.qpos[self.sim._qpos[name]] += r.uniform(-0.002 * j, 0.002 * j)
            d.qpos[0] += r.uniform(-0.002 * j, 0.002 * j)
            d.qpos[2] += r.uniform(-0.003 * j, 0.003 * j)
            d.qvel[:] += r.uniform(-0.01 * j, 0.01 * j, size=d.qvel.shape)
            mujoco.mj_forward(self.sim.model, d)
        # Fresh noise sequence per episode: IMU bias starts somewhere
        # non-zero and drifts, plus white noise on every channel.
        self.noise_rng = np.random.default_rng(int(r.integers(0, 2**31)))
        self.gyro_bias = self.noise_rng.normal(0, 0.005)
        p = self.sim.pose()[0]
        self._heading_yaw0 = self.sim.yaw()
        if self.task == "turn":
            self._turn_yaw0 = self.sim.yaw()
            self._turn_target = _norm(
                self._turn_yaw0 + math.radians(self.turn_target_deg))
            self._turn_prev_err = _norm(self._turn_target - self._turn_yaw0)
            self._turn_xy0 = np.array([p[0], p[1]])
        elif self.task == "walk":
            self._walk_y0 = float(p[1])
            self._walk_yaw0 = self.sim.yaw()
        return self.obs()

    def set_fallen_max_up(self, value: float) -> None:
        """Curriculum hook: set how upright the initial fallen poses may be.

        Only used by task="getup" resets. 0.3 is the full range (>= ~72 deg
        from vertical); larger values keep the sampled attitude closer to
        upright, which makes self-righting easier early in training.
        """
        self.fallen_max_up = float(min(max(value, 1e-3), 1.0))

    def _reset_fallen(self, rng):
        """Put the robot in a random fallen attitude and let it settle.

        Attitude: roll/pitch/yaw uniform, keeping only poses whose torso
        up-axis dot world-z stays within +-fallen_max_up (>= ~72 deg from
        vertical) - face up, face down and both sides, in all four roll/pitch
        quadrants, without balancing on its head. Torso height is low, every
        joint is uniform within its range, all velocities are zero. The pose
        is then settled for 0.1 s of physics with zero control: dropping it
        from 8-12 cm leaves a large contact impulse, and one step was enough
        to fling a do-nothing robot through the staged success thresholds.
        """
        model, d = self.sim.model, self.sim.data
        for _ in range(1000):
            roll = rng.uniform(-math.pi, math.pi)
            pitch = rng.uniform(-math.pi, math.pi)
            yaw = rng.uniform(-math.pi, math.pi)
            R = _rot_xyz(roll, pitch, yaw)
            if abs(R[2, 2]) > self.fallen_max_up:
                continue
            d.qpos[:3] = [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05),
                          rng.uniform(0.08, 0.12)]
            d.qpos[3:7] = _mat_to_quat(R)
            for n in JOINT_NAMES:
                lo, hi = model.jnt_range[model.joint(n).id]
                d.qpos[self.sim._qpos[n]] = rng.uniform(lo, hi)
            d.qvel[:] = 0.0
            d.ctrl[:] = 0.0
            mujoco.mj_forward(model, d)
            for _step in range(100):   # 0.1 s at the 1 ms physics step
                mujoco.mj_step(model, d)
            mujoco.mj_forward(model, d)
            if abs(self.sim.up()) <= self.fallen_max_up:
                break
        self._last_up = self.sim.up()
        self._last_z = float(d.xpos[self.sim.torso_id][2])
        self._upright_count = 0
        self._stage_counts = [0] * len(GETUP_STAGES)
        self._stage_reached = [False] * len(GETUP_STAGES)
        self._stage_times = [None] * len(GETUP_STAGES)
        self._last_support = 0.0
        self._max_up = self._last_up
        self._max_z = self._last_z
        self._min_stand_height_err = abs(self._last_z - self.sim.standing_z)
        self._last_action = np.zeros(6)
        self._last_ctrl = np.zeros(6)
        self.init_up = self._last_up
        self.init_roll = roll
        self.init_pitch = pitch

    def obs(self, pose=None) -> np.ndarray:
        base = self.sim.obs(pose).astype(np.float64)
        if self.sensor_noise:
            r = self.noise_rng
            s = self.noise_scale
            self.gyro_bias += r.normal(0, 2e-5 * s)        # bias random walk
            base[1] += self.gyro_bias + r.normal(0, 0.01 * s)  # pitch
            base[2] += r.normal(0, 0.05 * s)                   # pitch rate
            base[3] += r.normal(0, 0.01 * s)                   # roll
            base[4] += r.normal(0, 0.05 * s)                   # roll rate
            if self.height_sensor:
                base[0] += r.normal(0, 0.002 * s)               # ToF height noise
            base[5:11] += r.normal(0, 0.005 * s, 6)            # joint positions
            base[11:17] += r.normal(0, 0.02 * s, 6)            # joint velocities
            base[17:20] += r.normal(0, 0.02 * s, 3)            # root velocity
        if self.obs_feedback == "commanded":
            # no encoders: the policy only knows what it asked for
            base[5:11] = self._last_ctrl
            base[11:20] = 0.0
        if self.hardware_obs:
            # Channels the current robot cannot measure (firmware zeros these
            # exact slots): torso height error unless a height sensor is
            # fitted, root linear velocity and foot switches below. Joint
            # velocities stay real: the AS5600 encoders measure joint angles at
            # 50 Hz and firmware differentiates them.
            if not self.height_sensor:
                base[0] = 0.0
            base[17:20] = 0.0
        if self.task == "getup":
            # no root linear-velocity sensor on the real robot
            base = np.delete(base, [17, 18, 19])
        if self.obs_features not in ("roll", "full"):
            base = np.delete(base, [3, 4])   # drop roll, roll rate
        phase = 2.0 * np.pi * 1.0 * self.n_steps / CTRL_HZ   # 1 Hz clock
        clock = np.array([np.sin(phase), np.cos(phase)])
        parts = [base]
        if self.obs_features == "full" and self.task != "getup":
            if self.hardware_obs:
                parts.append(np.array([0.0, 0.0]))
            else:
                cl, cr = self.sim.contacts()
                parts.append(np.array([float(cl), float(cr)]))
        if self.heading_obs:
            yaw_err = _norm(self.sim.yaw() - self._heading_yaw0)
            yaw_rate = float(self.sim.data.qvel[5])
            if self.sensor_noise:
                r = self.noise_rng
                s = self.noise_scale
                yaw_err += r.normal(0, 0.01 * s)
                yaw_rate += r.normal(0, 0.05 * s)
            parts.append(np.array([yaw_err, yaw_rate]))
        parts.append(clock)
        return np.concatenate(parts).astype(np.float32)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        # asymmetric hip-roll range: rolling inward is torso-limited
        roll_l = a[4] * (0.14 if a[4] < 0 else 0.5)
        roll_r = a[5] * (0.14 if a[5] > 0 else 0.5)
        ctrl = (a[0] * 0.02, a[1] * 0.02, a[2] * self.swing_scale,
                a[3] * self.swing_scale, roll_l, roll_r)

        x0 = self.sim.pose()[0][0]
        yaw0 = self.sim.yaw()
        self.sim.step(ctrl)
        self.n_steps += 1
        self._last_ctrl = np.asarray(ctrl, dtype=float)

        pose = self.sim.pose()
        pos, pitch = pose
        cl, cr = self.sim.contacts()
        support = 0.25 if (cl and cr) else 0.0   # reward double support
        if self.reward_preset == "v2":
            fwd_w, alive, fall_pen, smooth_w = 1000.0, 0.5, 150.0, 0.02
        else:
            fwd_w, alive, fall_pen, smooth_w = 2000.0, 0.1, 50.0, 0.0
        jerk = float(np.abs(a - self._last_action).sum()) if smooth_w else 0.0
        action_delta = float(np.abs(a - self._last_action).sum())
        self._last_action = a.copy()
        if self.task == "getup":
            return self._getup_step(a, pose, action_delta)
        if self.task == "turn":
            if self.reward_preset == "v4":
                return self._turn_v4_step(a, pose, action_delta, yaw0)
            dyaw = math.atan2(math.sin(self.sim.yaw() - yaw0),
                              math.cos(self.sim.yaw() - yaw0))
            reward = (
                200.0 * dyaw
                - 1.0 * abs(pitch)
                - 2.0 * abs(pos[2] - self.sim.standing_z)
                - 0.001 * self.sim.power()
                + alive + support - smooth_w * jerk
            )
        elif self.reward_preset == "v5":
            # Physical-realism walk reward. Forward progress stays the main
            # term, but posture, height, actuator torque demand, contact slip
            # and chatter are charged every step. The old v1 reward bought
            # speed with a 15 deg permanent lean and >60% torque saturation
            # while the planted feet skated at ~0.17 m/s.
            c = WALK_V5
            dx = pos[0] - x0
            roll = self.sim.roll()
            limits = np.maximum(
                np.abs(self.sim.model.actuator_forcerange[:, 0]), 1e-6)
            tau_ratio = np.abs(self.sim.data.actuator_force) / limits
            torque_sq = float(np.sum(np.minimum(tau_ratio, 1.0) ** 2))
            slip = self.sim.foot_slip()
            reward = (
                c["fwd_w"] * dx
                - c["pitch_w"] * abs(pitch)
                - c["roll_w"] * abs(roll)
                - c["height_w"] * abs(pos[2] - self.sim.standing_z)
                - c["torque_w"] * torque_sq
                - c["slip_w"] * slip
                - c["action_w"] * float(np.sum(a * a))
                - c["smooth_w"] * action_delta
                - c["power_w"] * self.sim.power()
                + c["support_w"] * (1.0 if (cl and cr) else 0.0)
                + c["alive"]
            )
            if self.straight_weight:
                dy = pos[1] - self._walk_y0
                yaw_err = _norm(self.sim.yaw() - self._walk_yaw0)
                reward -= self.straight_weight * (
                    (dy / 0.20) ** 2 + (yaw_err / 0.35) ** 2)
            fall_pen = c["fall_pen"]
        elif self.reward_preset == "v6":
            c = WALK_V6
            dx = pos[0] - x0
            dt = 1.0 / CTRL_HZ
            progress = min(dx, c["target_speed"] * dt)
            roll = self.sim.roll()
            limits = np.maximum(
                np.abs(self.sim.model.actuator_forcerange[:, 0]), 1e-6)
            tau_ratio = np.clip(
                np.abs(self.sim.data.actuator_force) / limits, 0.0, 1.0)
            torque_sq = float(np.sum(tau_ratio ** 2))
            overload = float(np.sum(
                np.maximum(tau_ratio - c["overload_ratio"], 0.0) ** 2))
            slip = self.sim.foot_slip()
            _, fr_max = self.sim.foot_friction_ratio()
            fr_over = max(0.0, float(fr_max) - c["friction_allow"]) ** 2
            yaw_err = _norm(self.sim.yaw() - self._walk_yaw0)
            yaw_rate = float(self.sim.data.qvel[5])
            dy = pos[1] - self._walk_y0
            reward = (
                c["speed_w"] * progress
                - c["pitch_w"] * abs(pitch)
                - c["roll_w"] * abs(roll)
                - c["height_w"] * abs(pos[2] - self.sim.standing_z)
                - c["torque_w"] * torque_sq
                - c["overload_w"] * overload
                - c["slip_w"] * slip
                - c["friction_w"] * fr_over
                - c["action_w"] * float(np.sum(a * a))
                - c["smooth_w"] * action_delta
                - c["power_w"] * self.sim.power()
                - c["yaw_rate_w"] * yaw_rate ** 2
                + c["support_w"] * (1.0 if (cl and cr) else 0.0)
                + c["alive"]
            )
            straight = c["straight_w"] + self.straight_weight
            reward -= straight * (
                (dy / 0.20) ** 2 + (yaw_err / 0.35) ** 2)
            fall_pen = c["fall_pen"]
        elif self.reward_preset == "v7":
            c = WALK_V7
            dx = pos[0] - x0
            dt = 1.0 / CTRL_HZ
            progress = min(dx, c["target_speed"] * dt)
            roll = self.sim.roll()
            limits = np.maximum(
                np.abs(self.sim.model.actuator_forcerange[:, 0]), 1e-6)
            tau_ratio = np.clip(
                np.abs(self.sim.data.actuator_force) / limits, 0.0, 1.0)
            torque_sq = float(np.sum(tau_ratio ** 2))
            overload = float(np.sum(
                np.maximum(tau_ratio - c["overload_ratio"], 0.0) ** 2))
            slip = self.sim.foot_slip()
            _, fr_max = self.sim.foot_friction_ratio()
            fr_over = max(0.0, float(fr_max) - c["friction_allow"]) ** 2
            yaw_err = _norm(self.sim.yaw() - self._walk_yaw0)
            yaw_rate = float(self.sim.data.qvel[5])
            dy = pos[1] - self._walk_y0
            straight = c["straight_w"] + self.straight_weight
            cost = (
                c["pitch_w"] * abs(pitch)
                + c["roll_w"] * abs(roll)
                + c["height_w"] * abs(pos[2] - self.sim.standing_z)
                + c["torque_w"] * torque_sq
                + c["overload_w"] * overload
                + c["slip_w"] * slip
                + c["friction_w"] * fr_over
                + c["action_w"] * float(np.sum(a * a))
                + c["smooth_w"] * action_delta
                + c["power_w"] * self.sim.power()
                + c["yaw_rate_w"] * yaw_rate ** 2
                + straight * ((dy / 0.20) ** 2 + (yaw_err / 0.35) ** 2)
            )
            reward = (
                c["alive"]
                + c["speed_w"] * progress / (1.0 + cost)
            )
            fall_pen = c["fall_pen"]
        elif self.reward_preset == "v8":
            c = WALK_V8
            dx = pos[0] - x0
            dt = 1.0 / CTRL_HZ
            progress = min(dx, c["target_speed"] * dt)
            roll = self.sim.roll()
            limits = np.maximum(
                np.abs(self.sim.model.actuator_forcerange[:, 0]), 1e-6)
            tau_ratio = np.clip(
                np.abs(self.sim.data.actuator_force) / limits, 0.0, 1.0)
            torque_sq = float(np.sum(tau_ratio ** 2))
            overload = float(np.sum(
                np.maximum(tau_ratio - c["overload_ratio"], 0.0) ** 2))
            slip = self.sim.foot_slip()
            _, fr_max = self.sim.foot_friction_ratio()
            fr_over = max(0.0, float(fr_max) - c["friction_allow"]) ** 2
            yaw_err = _norm(self.sim.yaw() - self._walk_yaw0)
            yaw_rate = float(self.sim.data.qvel[5])
            dy = pos[1] - self._walk_y0
            straight = c["straight_w"] + self.straight_weight
            cost = (
                c["pitch_w"] * abs(pitch)
                + c["roll_w"] * abs(roll)
                + c["height_w"] * abs(pos[2] - self.sim.standing_z)
                + c["torque_w"] * torque_sq
                + c["overload_w"] * overload
                + c["slip_w"] * slip
                + c["friction_w"] * fr_over
                + c["action_w"] * float(np.sum(a * a))
                + c["smooth_w"] * action_delta
                + c["power_w"] * self.sim.power()
                + c["yaw_rate_w"] * yaw_rate ** 2
                + straight * ((dy / 0.20) ** 2 + (yaw_err / 0.35) ** 2)
            )
            gross = (
                c["alive"]
                + c["speed_w"] * progress
                + c["support_w"] * (1.0 if (cl and cr) else 0.0)
            )
            reward = max(c["reward_floor"], gross - cost)
            fall_pen = c["fall_pen"]
        elif self.reward_preset == "v9":
            c = WALK_V9
            dx = pos[0] - x0
            dt = 1.0 / CTRL_HZ
            progress = min(dx, c["target_speed"] * dt)
            roll = self.sim.roll()
            limits = np.maximum(
                np.abs(self.sim.model.actuator_forcerange[:, 0]), 1e-6)
            tau_ratio = np.clip(
                np.abs(self.sim.data.actuator_force) / limits, 0.0, 1.0)
            torque_sq = float(np.sum(tau_ratio ** 2))
            overload = float(np.sum(
                np.maximum(tau_ratio - c["overload_ratio"], 0.0) ** 2))
            slip = self.sim.foot_slip()
            _, fr_max = self.sim.foot_friction_ratio()
            fr_over = max(0.0, float(fr_max) - c["friction_allow"]) ** 2
            yaw_err = _norm(self.sim.yaw() - self._walk_yaw0)
            yaw_rate = float(self.sim.data.qvel[5])
            dy = pos[1] - self._walk_y0
            straight = c["straight_w"] + self.straight_weight
            cost = (
                c["pitch_w"] * abs(pitch)
                + c["roll_w"] * abs(roll)
                + c["height_w"] * abs(pos[2] - self.sim.standing_z)
                + c["torque_w"] * torque_sq
                + c["overload_w"] * overload
                + c["slip_w"] * slip
                + c["friction_w"] * fr_over
                + c["action_w"] * float(np.sum(a * a))
                + c["smooth_w"] * action_delta
                + c["power_w"] * self.sim.power()
                + c["yaw_rate_w"] * yaw_rate ** 2
                + straight * ((dy / 0.20) ** 2 + (yaw_err / 0.35) ** 2)
            )
            reward = (
                c["alive"]
                + c["speed_w"] * progress
                - cost
            )
            fall_pen = c["fall_pen"]
        elif self.reward_preset in ("v10", "v11", "v12"):
            c = {"v10": WALK_V10, "v11": WALK_V11,
                 "v12": WALK_V12}[self.reward_preset]
            dx = pos[0] - x0
            dt = 1.0 / CTRL_HZ
            speed_frac = max(0.0, min(
                1.0, dx / max(c["target_speed"] * dt, 1e-9)))
            roll = self.sim.roll()
            limits = np.maximum(
                np.abs(self.sim.model.actuator_forcerange[:, 0]), 1e-6)
            tau_ratio = np.clip(
                np.abs(self.sim.data.actuator_force) / limits, 0.0, 1.0)
            torque_sq = float(np.sum(tau_ratio ** 2))
            overload = float(np.sum(
                np.maximum(tau_ratio - c["overload_ratio"], 0.0) ** 2))
            slip = self.sim.foot_slip()
            _, fr_max = self.sim.foot_friction_ratio()
            fr_over = max(0.0, float(fr_max) - c["friction_allow"]) ** 2
            yaw_err = _norm(self.sim.yaw() - self._walk_yaw0)
            yaw_rate = float(self.sim.data.qvel[5])
            dy = pos[1] - self._walk_y0
            straight = c["straight_w"] + self.straight_weight
            cost = (
                c["pitch_w"] * abs(pitch)
                + c["roll_w"] * abs(roll)
                + c["height_w"] * abs(pos[2] - self.sim.standing_z)
                + c["torque_w"] * torque_sq
                + c["overload_w"] * overload
                + c["slip_w"] * slip
                + c["friction_w"] * fr_over
                + c["action_w"] * float(np.sum(a * a))
                + c["smooth_w"] * action_delta
                + c["power_w"] * self.sim.power()
                + c["yaw_rate_w"] * yaw_rate ** 2
                + straight * ((dy / 0.20) ** 2 + (yaw_err / 0.35) ** 2)
            )
            reward = (
                c["alive"]
                + c["speed_w"] * speed_frac
                + c["clean_w"] * speed_frac / (1.0 + cost)
            )
            fall_pen = c["fall_pen"]
        else:
            dx = pos[0] - x0
            reward = (
                fwd_w * dx
                - 1.0 * abs(pitch)
                - 2.0 * abs(pos[2] - self.sim.standing_z)
                - 0.001 * self.sim.power()
                + alive + support - smooth_w * jerk
            )
            if self.straight_weight:
                # Keep the shuffle's natural side-to-side sway (quadratic is
                # flat near zero) but charge for net lateral drift and heading
                # error: 20 cm off the line or 20 deg of yaw costs 1/step at
                # straight_weight=1, comparable to the forward-progress gain.
                dy = pos[1] - self._walk_y0
                yaw_err = _norm(self.sim.yaw() - self._walk_yaw0)
                reward -= self.straight_weight * (
                    (dy / 0.20) ** 2 + (yaw_err / 0.35) ** 2)
        fell = self.sim.fallen(pose)
        if fell:
            reward -= fall_pen     # falling is not a locomotion strategy
        done = fell or self.n_steps >= self.max_steps
        fr_mean, fr_max = self.sim.foot_friction_ratio()
        info = {"x": float(pos[0]), "z": float(pos[2]), "pitch": float(pitch),
                "roll": float(self.sim.roll()), "up": float(self.sim.up()),
                "slip": float(self.sim.foot_slip()),
                "friction_ratio": float(fr_mean),
                "friction_ratio_max": float(fr_max),
                "servo_load": self.sim.servo_load(),
                "support": bool(cl and cr)}
        return self.obs(pose), float(reward), done, info

    def _getup_step(self, a: np.ndarray, pose, action_delta: float):
        """Self-righting reward: staged up potential + COM height + feet.

        Every shaping term is a potential difference, so the reward telescopes
        and holding still earns nothing. The up term is the main signal, but
        it has no first-order gradient when the swing axis is vertical (lying
        on a side), so torso height and foot load break that symmetry: raising
        the COM or loading a foot pays even before the attitude changes.
        Success is latched per stage (GETUP_STAGES) after the hold time; the
        final stage requires true standing at standing height with both feet
        loaded, not just up > 0.9 with a grazing foot.
        """
        c = GETUP
        pos, pitch = pose
        up = self.sim.up()
        z = float(pos[2])
        cl, cr = self.sim.contacts()
        fl, fr = self.sim.foot_loads()
        support = 1.0 if (cl or cr) else 0.0
        bearing = min(1.0, (fl + fr) / max(self.weight_n, 1e-6))
        # Dense attractor toward the actual standing pose: torso at standing
        # height (not propped on its bottom), near vertical, weight on feet.
        # This gives gradient all the way up from the old z~0.10 local optimum.
        z_err = z - self.sim.standing_z
        height_score = max(
            0.0, 1.0 - abs(z_err) / c["stand_height_scale"])
        attitude_score = max(0.0, up) ** 2
        load_score = min(1.0, (fl + fr) / max(self.weight_n, 1e-6))
        stand_score = height_score * attitude_score * load_score
        both = 1.0 if (cl and cr) else 0.0
        # From an upright, both-feet-planted crouch with legs splayed, simply
        # moving the joints toward neutral targets raises the torso to
        # standing.  Reward that under-body leg posture explicitly; it is 0
        # while lying/fallen and scales with upright attitude + double support.
        leg_out = (
            abs(self.sim.joint("swing_l")) + abs(self.sim.joint("swing_r"))
            + abs(self.sim.joint("roll_l")) + abs(self.sim.joint("roll_r"))
            + 10.0 * (abs(self.sim.joint("lift_l"))
                      + abs(self.sim.joint("lift_r")))
        )
        upright = max(0.0, up) ** 2
        neutral_score = max(0.0, 1.0 - leg_out / 2.5) * upright
        settle_action = c["settle_action_w"] * upright * float(
            np.abs(a).sum())
        reward = (
            c["up_w"] * (up - self._last_up)
            + c["height_w"] * (z - self._last_z)
            + c["support_w"] * (support - self._last_support)
            + c["bearing_w"] * bearing
            + c["both_w"] * both
            + c["stand_w"] * stand_score
            + c["neutral_w"] * neutral_score
            - settle_action
            - c["power_w"] * self.sim.power()
            - c["action_w"] * action_delta
            - c["action_w"] * float(np.abs(a).sum())
            + c["alive"]
        )
        self._last_up = up
        self._last_z = z
        self._last_support = support
        self._max_up = max(self._max_up, up)
        self._max_z = max(self._max_z, z)
        self._min_stand_height_err = min(
            self._min_stand_height_err, abs(z_err))
        # A stage counts only when it is a stable state, not a bounce.
        ang_speed = float(np.linalg.norm(self.sim.data.qvel[3:6]))
        vert_speed = abs(float(self.sim.data.qvel[2]))
        stable = (ang_speed < 3.0
                  and z <= self.sim.standing_z + 0.03)
        standing_ok = (
            up > c["stand_up"]
            and abs(z_err) <= c["stand_height_tol"]
            and cl and cr
            and fl >= c["stand_min_foot_load_frac"] * self.weight_n
            and fr >= c["stand_min_foot_load_frac"] * self.weight_n
            and (fl + fr) >= c["stand_load_frac"] * self.weight_n
            and ang_speed < c["stand_ang_speed"]
            and vert_speed < c["stand_vert_speed"]
        )
        for i, thr in enumerate(self.stage_thresholds):
            last = i == len(self.stage_thresholds) - 1
            if last:
                # True standing, not just upright with a foot grazing: at
                # standing height, both feet loaded, quiet, held for
                # standing_steps (0.5 s).
                ok = standing_ok
                need = self.standing_steps
            else:
                ok = up > thr and stable and (i == 0 or support > 0)
                need = self.upright_steps
            self._stage_counts[i] = self._stage_counts[i] + 1 if ok else 0
            if (not self._stage_reached[i]
                    and self._stage_counts[i] >= need):
                self._stage_reached[i] = True
                self._stage_times[i] = self.n_steps / CTRL_HZ
                reward += c["stage_bonus"][i]
        self._upright_count = self._stage_counts[-1]
        stage = max((i + 1 for i, hit in enumerate(self._stage_reached)
                     if hit), default=0)
        success = self._stage_reached[-1]
        done = success or self.n_steps >= self.max_steps
        info = {"x": float(pos[0]), "z": z, "pitch": float(pitch),
                "up": up, "max_up": self._max_up,
                "max_z": self._max_z,
                "min_height_err": self._min_stand_height_err,
                "standing_ok": bool(standing_ok),
                "stand_score": float(stand_score),
                "success": success,
                "stage": stage, "stages": list(self._stage_reached),
                "stage_times": list(self._stage_times),
                "support": support, "bearing": bearing,
                "foot_loads": (float(fl), float(fr)),
                "time_to_upright": (self._stage_times[-1] if success else None),
                "servo_load": self.sim.servo_load(),
                "slip": self.sim.foot_slip()}
        return self.obs(pose), float(reward), done, info

    def _turn_v4_step(self, a: np.ndarray, pose, action_delta: float,
                      yaw0: float):
        """Turn reward v4: bounded yaw-rate tracking toward a target heading.

        Unlike v1's unbounded ``200 * dyaw``, this rewards the *rate* matching
        ``turn_rate`` through a Gaussian kernel, so spinning faster than the
        target earns no more, and it pays for progress toward
        ``turn_target_deg`` (a telescoping potential). Balance is a real term
        (up-axis, height, pitch), leaving the start area is penalised, and a
        fall ends the episode with a large penalty. Success (within
        ``turn_tol_deg`` while upright) also terminates, and is reported in
        ``info["success"]`` separately from the return.
        """
        c = TURN_V4
        pos, pitch = pose
        yaw = self.sim.yaw()
        rate = _norm(yaw - yaw0) * CTRL_HZ          # rad/s this step
        err = _norm(self._turn_target - yaw)        # remaining, signed
        target_rate = math.copysign(self.turn_rate, self._turn_target)
        track = math.exp(-((rate - target_rate) / c["rate_sigma"]) ** 2)
        progress = abs(self._turn_prev_err) - abs(err)
        self._turn_prev_err = err
        up = self.sim.up()
        drift = float(np.hypot(*(pos[:2] - self._turn_xy0)))
        reward = (
            c["rate_w"] * track
            + c["progress_w"] * progress
            - c["up_w"] * max(0.0, c["up_ref"] - up)
            - c["height_w"] * abs(pos[2] - self.sim.standing_z)
            - c["pitch_w"] * abs(pitch)
            - c["drift_w"] * max(0.0, drift - c["drift_allow"])
            - c["smooth_w"] * action_delta
            - c["power_w"] * self.sim.power()
            + c["alive"]
        )
        fell = self.sim.fallen(pose)
        success = (not fell and up > 0.9
                   and abs(err) <= math.radians(self.turn_tol_deg))
        if success:
            reward += c["success_bonus"]
        if fell:
            reward -= c["fall_pen"]
        done = fell or success or self.n_steps >= self.max_steps
        info = {"x": float(pos[0]), "z": float(pos[2]),
                "pitch": float(pitch),
                "yaw_deg": float(math.degrees(_norm(yaw - self._turn_yaw0))),
                "yaw_rate": float(rate), "up": float(up),
                "drift_m": drift, "success": bool(success)}
        return self.obs(pose), float(reward), done, info


def run_rl_check(steps: int = 500, seed: int = 0) -> dict:
    env = TarsEnv()
    obs = env.reset()
    rng = np.random.default_rng(seed)
    total = 0.0
    info = {}
    for _ in range(steps):
        obs, r, done, info = env.step(rng.uniform(-1, 1, env.act_dim))
        total += r
        if done:
            obs = env.reset()
    return {"steps": steps, "return": round(total, 2), "obs_dim": env.obs_dim,
            "act_dim": env.act_dim, "last_info": info}


# ------------------------------------------------------------------ catch FSM
class CatchController:
    """Contact-triggered alternating gait: shift, lift, swing, catch, settle.

    Unlike the sinusoid, every transition is triggered by what the feet feel,
    which is how the replicas that actually walk sequence their steps.
    """

    def __init__(self, roll: float = 0.35, lift: float = 0.02,
                 swing: float = 0.25, settle_s: float = 0.2,
                 lift_s: float = 0.3, swing_s: float = 0.5,
                 lower_s: float = 0.3, pitch_gain: float = 0.6):
        self.roll, self.lift, self.swing = roll, lift, swing
        self.settle_s = settle_s
        self.lift_s, self.swing_s, self.lower_s = lift_s, swing_s, lower_s
        self.pitch_gain = pitch_gain
        self.state = "shift"
        self.t = 0.0
        self.stance = "L"
        self.steps = 0
        self.tgt = {"lift_l": 0.0, "lift_r": 0.0, "swing_l": 0.0,
                    "swing_r": 0.0, "roll_l": 0.0, "roll_r": 0.0}

    def _go(self, state: str):
        self.state, self.t = state, 0.0

    def __call__(self, sim, dt: float) -> tuple:
        self.t += dt
        cl, cr = sim.contacts()
        stance_down = cr if self.stance == "R" else cl
        swing_down = cl if self.stance == "R" else cr
        sgn = 1.0 if self.stance == "L" else -1.0

        if self.state == "shift":
            # move the torso over the stance foot
            self.tgt["roll_l"] = -sgn * self.roll
            self.tgt["roll_r"] = -sgn * self.roll
            if not swing_down or self.t > 1.5:
                self._go("lift")
        elif self.state == "lift":
            self.tgt["lift_l" if self.stance == "R" else "lift_r"] = self.lift
            if self.t > self.lift_s:
                self._go("swing")
        elif self.state == "swing":
            # swing leg forward; add a catch term when the torso pitches
            _, pitch = sim.pose()
            catch = self.pitch_gain * pitch
            if self.stance == "L":
                self.tgt["swing_r"] = self.swing + catch
                self.tgt["swing_l"] = -self.swing + catch
            else:
                self.tgt["swing_l"] = self.swing + catch
                self.tgt["swing_r"] = -self.swing + catch
            if self.t > self.swing_s:
                self._go("lower")
        elif self.state == "lower":
            self.tgt["lift_l" if self.stance == "R" else "lift_r"] = 0.0
            if self.t > self.lower_s:
                self._go("settle")
        elif self.state == "settle":
            if self.t > self.settle_s:
                self.stance = "R" if self.stance == "L" else "L"
                self.steps += 1
                self._go("shift")

        return (self.tgt["lift_l"], self.tgt["lift_r"],
                self.tgt["swing_l"], self.tgt["swing_r"],
                self.tgt["roll_l"], self.tgt["roll_r"])


def run_catch(duration: float = 12.0) -> dict:
    sim = TarsSim()
    sim.reset()
    ctl = CatchController()
    x0 = sim.pose()[0][0]
    cl_, cr_, loads = [], [], []
    for_plot = {"x": [], "z": [], "pitch": [], "sl": [], "sr": [],
                "ll": [], "lr": [], "rl": [], "rr": []}
    n = int(duration * CTRL_HZ)
    fell_at = None
    for k in range(n):
        sim.step(ctl(sim, sim.dt_ctrl))
        pos, pitch = sim.pose()
        for_plot["x"].append(pos[0] - x0)
        for_plot["z"].append(pos[2])
        for_plot["pitch"].append(pitch)
        for_plot["sl"].append(sim.joint("swing_l"))
        for_plot["sr"].append(sim.joint("swing_r"))
        for_plot["ll"].append(sim.joint("lift_l"))
        for_plot["lr"].append(sim.joint("lift_r"))
        for_plot["rl"].append(sim.joint("roll_l"))
        for_plot["rr"].append(sim.joint("roll_r"))
        cl, cr = sim.contacts()
        cl_.append(cl)
        cr_.append(cr)
        loads.append(sim.servo_load())
        if sim.fallen():
            fell_at = k * sim.dt_ctrl
            break
    load_arr = np.asarray(loads) if loads else np.zeros(1)
    return {
        "duration_s": round(len(loads) * sim.dt_ctrl, 2),
        "distance_m": round(for_plot["x"][-1] if for_plot["x"] else 0.0, 3),
        "steps_completed": ctl.steps,
        "fell_at_s": None if fell_at is None else round(fell_at, 2),
        "survived": fell_at is None,
        "max_servo_load": round(float(load_arr.max()), 2),
        "double_support_pct": round(float((np.asarray(cl_) & np.asarray(cr_)).mean() * 100)
                                    if cl_ else 0.0, 1),
        "trace": for_plot,
    }


# ---------------------------------------------------------------- policy
def run_policy(policy_path: Path, duration: float = 10.0,
               mass_kg: float | None = None,
               torque_nm: float | None = None,
               battery_kg: float | None = None) -> dict:
    """Replay a policy trained by train_policy.py or ppo_train.py.

    mass_kg / torque_nm must match the values the policy was trained with
    (e.g. a policy trained on a 2 Nm model fails on the stock 1.08 Nm one).
    """
    data = json.loads(Path(policy_path).read_text())
    task = data.get("task", "walk")

    env_opts = policy_env_options(data)
    if mass_kg is not None:
        env_opts["mass_kg"] = mass_kg
    if torque_nm is not None:
        env_opts["torque_nm"] = torque_nm
    if battery_kg is not None:
        env_opts["battery_kg"] = battery_kg
    if "obs_features" not in env_opts:
        env_opts["obs_features"] = "roll" if task == "getup" else "full"
    # Match the standard benchmark: unrecorded legacy policies are replayed
    # with sensor noise on rather than silently in a cleaner world.
    if "sensor_noise" not in env_opts:
        env_opts["sensor_noise"] = True
    env = TarsEnv(max_steps=int(duration * CTRL_HZ), task=task, **env_opts)

    mlp = None
    if data.get("kind") == "mlp":
        mlp = [(np.array(layer["W"]), np.array(layer["b"]))
               for layer in data["layers"]]
    else:
        A = np.array(data["A"])
        mean = np.array(data["mean"])
        std = np.array(data["std"])
        bins = max(1, int(data.get("policy_bins", 1)))
        if A.shape[1] != env.obs_dim or A.shape[0] % env.act_dim != 0:
            raise SystemExit(
                f"policy is {A.shape[0]}x{A.shape[1]} but the env expects "
                f"{env.act_dim}x{env.obs_dim} (x bins); retrain with train_policy.py")

    obs = env.reset()
    x0 = env.sim.pose()[0][0]
    yaw0 = env.sim.yaw()
    xs, zs, ps = [], [], []
    sl, sr, ll, lr = [], [], [], []
    rl, rr = [], []
    cl_, cr_, loads = [], [], []
    info: dict = {}
    for _ in range(int(duration * CTRL_HZ)):
        if mlp is not None:
            x = obs.astype(np.float64)
            if "obs_mean" in data:   # VecNormalize statistics from PPO
                x = np.clip((x - np.array(data["obs_mean"])) /
                            (np.array(data["obs_std"]) + 1e-8), -10.0, 10.0)
            for i, (W, b) in enumerate(mlp):
                x = W @ x + b
                if i < len(mlp) - 1:
                    x = np.tanh(x)
            action = np.clip(x, -1.0, 1.0)
        else:
            x = (obs - mean) / (std + 1e-8)
            if bins > 1:
                act = A.shape[0] // bins
                ang = (math.atan2(x[-2], x[-1]) + 2 * math.pi) % (2 * math.pi)
                b = min(bins - 1, int(ang / (2 * math.pi / bins)))
                action = np.clip(A[b * act:(b + 1) * act] @ x, -1.0, 1.0)
            else:
                action = np.clip(A @ x, -1.0, 1.0)
        obs, _, done, info = env.step(action)
        pos, pitch = env.sim.pose()
        xs.append(pos[0] - x0)
        zs.append(pos[2])
        ps.append(pitch)
        sl.append(env.sim.joint("swing_l"))
        sr.append(env.sim.joint("swing_r"))
        ll.append(env.sim.joint("lift_l"))
        lr.append(env.sim.joint("lift_r"))
        rl.append(env.sim.joint("roll_l"))
        rr.append(env.sim.joint("roll_r"))
        cl, cr = env.sim.contacts()
        cl_.append(cl)
        cr_.append(cr)
        loads.append(env.sim.servo_load())
        if done:
            break

    elapsed = len(xs) / CTRL_HZ
    load_arr = np.asarray(loads) if loads else np.zeros(1)
    out = {
        "duration_s": round(elapsed, 2),
        "distance_m": round(xs[-1], 3) if xs else 0.0,
        "avg_speed_m_s": round(xs[-1] / elapsed, 3) if xs and elapsed else 0.0,
        "survived": not env.sim.fallen(),
        "max_servo_load": round(float(load_arr.max()), 2),
        "pct_over_70_load": round(float((load_arr > 0.7).mean() * 100), 1),
        "double_support_pct": round(
            float((np.asarray(cl_) & np.asarray(cr_)).mean() * 100)
            if cl_ else 0.0, 1),
        "trace": {"x": xs, "z": zs, "pitch": ps,
                  "sl": sl, "sr": sr, "ll": ll, "lr": lr,
                  "rl": rl, "rr": rr, "cl": cl_, "cr": cr_,
                  "load": [round(v, 3) for v in loads]},
    }
    if task == "getup":
        out["success"] = bool(info.get("success"))
        out["final_up"] = round(float(info.get("up", 0.0)), 3)
        out["time_to_upright_s"] = info.get("time_to_upright")
    out["surface_dr"] = has_surface_dr(env_opts)
    out["realism_gaps"] = full_realism_gaps(env_opts)
    return out


# ---------------------------------------------------------------- capabilities
def _norm(p: float) -> float:
    return math.atan2(math.sin(p), math.cos(p))


def _knock_over(sim: TarsSim):
    sim.reset()
    a = math.radians(90) / 2
    sim.data.qpos[:3] = [0, 0, 0.09]
    sim.data.qpos[3:7] = [math.cos(a), 0, math.sin(a), 0]  # lying on its back
    sim.data.qvel[:] = 0
    mujoco.mj_forward(sim.model, sim.data)


def run_capabilities(wide: bool = True) -> dict:
    """What the mechanism can actually do - with or without the wide joint."""
    out: dict = {"wide": wide}
    lim = 2.7 if wide else 0.8

    # 1. how far can a leg reach?
    sim = TarsSim(wide=wide)
    sim.reset()
    sim.set_ctrl(0, 0, lim, lim)
    for _ in range(300):
        sim.step()
    out["reach_deg"] = round(math.degrees(sim.joint("swing_l")), 1)

    # 2. get-up attempts from lying on its back
    strategies = {
        "push_up": lambda s, k: (
            -0.025, -0.025,
            max(-lim, min(lim, -_norm(s.pose()[1]))),
            max(-lim, min(lim, -_norm(s.pose()[1])))),
        "reaction_swing": lambda s, k: (-0.02, -0.02, lim, lim),
        "pump": lambda s, k: (-0.02, -0.02,
                              lim * math.sin(k / 200 * 2 * math.pi * 1.5),
                              lim * math.sin(k / 200 * 2 * math.pi * 1.5)),
        "catch_upright": lambda s, k: _catch(s, k, lim),
    }
    for name, fn in strategies.items():
        sim = TarsSim(wide=wide)
        _knock_over(sim)
        for k in range(1200):
            sim.step(fn(sim, k))
        pos, pitch = sim.pose()
        out[f"getup_{name}"] = {
            "z": round(float(pos[2]), 3),
            "pitch_deg": round(math.degrees(_norm(pitch)), 1),
            "up": bool(abs(_norm(pitch)) < 0.5 and pos[2] > 0.15),
        }

    # 3. can it flip itself over by oscillating both legs?
    sim = TarsSim(wide=wide)
    sim.reset()
    for k in range(2000):
        s = lim * math.sin(k / 200 * 2 * math.pi * 1.5)
        sim.step((-0.02, -0.02, s, s))
    pos, pitch = sim.pose()
    out["reaction_flip"] = {"z": round(float(pos[2]), 3),
                            "pitch_deg": round(math.degrees(_norm(pitch)), 1)}
    return out


def _catch(sim: TarsSim, k: int, lim: float) -> tuple:
    pos, pitch = sim.pose()
    p = _norm(pitch)
    if abs(p) < 0.35 and pos[2] > 0.14:      # nearly up: hold with a PD
        return (0.0, 0.0, -0.8 * p, -0.8 * p)
    return (-0.025, -0.025, max(-lim, min(lim, -p)), max(-lim, min(lim, -p)))


# ---------------------------------------------------------------- plotting
def plot_trace(trace: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(trace["x"])) / CTRL_HZ
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(t, trace["x"]); ax[0].set_ylabel("forward x (m)")
    ax[1].plot(t, trace["z"]); ax[1].axhline(NOMINAL_Z, ls="--", c="gray")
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
    ap.add_argument("--freq", type=float, default=0.9, help="gait frequency (Hz)")
    ap.add_argument("--amp", type=float, default=0.25, help="leg swing amplitude (rad)")
    ap.add_argument("--lift", type=float, default=0.02, help="swing leg lift (m)")
    ap.add_argument("--balance", type=float, default=0.9, help="pitch feedback gain")
    ap.add_argument("--wide", action="store_true",
                    help="widen the leg hinges to +/-166 deg (v2 joint)")
    ap.add_argument("--capabilities", action="store_true",
                    help="run the wide-joint capability battery")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mass", type=float, default=None,
                    help="override total mass in kg (match the training run)")
    ap.add_argument("--battery", type=float, default=None,
                    help="override only the battery pack mass in kg")
    ap.add_argument("--torque", type=float, default=None,
                    help="override servo torque limit in Nm (match the training run)")
    ap.add_argument("--target", type=float, default=None,
                    help="walk this far forward, then stop (closed loop in sim)")
    ap.add_argument("--policy", type=Path, default=None,
                    help="play a trained policy JSON (see train_policy.py)")
    ap.add_argument("--video", type=Path, default=None,
                    help="render the run to an mp4 (see visualize.py)")
    ap.add_argument("--catch", action="store_true",
                    help="run the contact-triggered catch gait")
    ap.add_argument("--json", action="store_true", help="machine-readable metrics")
    ap.add_argument("--plot", type=Path, help="save x/z/pitch plot to this file")
    ap.add_argument("--rl-check", action="store_true", help="run the RL env with random actions")
    args = ap.parse_args()

    if args.rl_check:
        out = run_rl_check(seed=args.seed)
    elif args.capabilities:
        out = run_capabilities(wide=args.wide)
    elif args.catch:
        out = run_catch(args.duration)
    elif args.policy:
        out = run_policy(args.policy, args.duration,
                         mass_kg=args.mass, torque_nm=args.torque,
                         battery_kg=args.battery)
    else:
        out = run_scripted(args.duration, args.freq, args.amp, args.lift,
                           args.balance, args.seed, wide=args.wide,
                           target=args.target)

    if "trace" in out:
        trace = out.pop("trace")
        if args.plot:
            plot_trace(trace, args.plot)
        if args.video:
            from visualize import render
            render(trace, args.video, src_hz=CTRL_HZ)
        if args.plot and "trace" in out:
            plot_trace(out.pop("trace"), args.plot)
        else:
            out.pop("trace", None)

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for k, v in out.items():
            print(f"{k:>16}: {v}")


if __name__ == "__main__":
    main()
