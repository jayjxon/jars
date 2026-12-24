#!/usr/bin/env python3
"""Render a trained policy in 3D using the CAD meshes.

The physics still comes from tars/sim/tars.xml (the exact model the policy
was trained on); the visible geometry is swapped for the first-pass OpenSCAD
parts in tars/cad/stl. Note CAD proportions differ from the sim collision
boxes (wider torso, thinner leg panel), so the motion is exact trained
sim motion but the shell geometry is illustrative until CAD is reconciled.

    nix develop .#sim
    python tars/sim/visualize_cad.py tars/sim/policies/ppo_walk_robust_t20.mlp.json \\
        -o /tmp/walk_cad.mp4 --seed 1000
    python tars/sim/visualize_cad.py tars/sim/policies/ppo_getup_wide_t20.mlp.json \\
        -o /tmp/getup_cad.mp4 --seed 0

Environment options recorded in the policy JSON (torque, latency, DR, ...)
are applied automatically, so the replay matches what was evaluated.
The STLs are gitignored; generate them once with:
    nix shell nixpkgs#openscad -c tars/cad/render.sh
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_sim import (CTRL_HZ, TarsEnv, full_realism_gaps,  # noqa: E402
                      policy_env_options)
from benchmark_policy import make_act_fn  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STL_DIR = ROOT / "tars" / "cad" / "stl"


def _to_binary_stl(src: Path, dst: Path) -> None:
    """OpenSCAD writes ASCII STL; MuJoCo's loader wants binary."""
    raw = src.read_bytes()
    if not raw.startswith(b"solid"):
        dst.write_bytes(raw)
        return
    verts = []
    for line in raw.decode("ascii", "replace").splitlines():
        tok = line.split()
        if len(tok) == 4 and tok[0] == "vertex":
            verts.append(tuple(float(v) for v in tok[1:]))
    tris = [verts[i:i + 3] for i in range(0, len(verts) - 2, 3)]
    out = bytearray(80)
    out += struct.pack("<I", len(tris))
    for a, b, c in tris:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        out += struct.pack("<12fH", nx / ln, ny / ln, nz / ln,
                           *a, *b, *c, 0)
    dst.write_bytes(bytes(out))


def _prepare_meshes() -> Path:
    names = ("torso", "hip", "leg", "foot")
    missing = [n for n in names if not (STL_DIR / f"{n}.stl").exists()]
    if missing:
        raise SystemExit(
            f"missing CAD STL(s) {missing} in {STL_DIR}\n"
            "generate them with: nix shell nixpkgs#openscad -c "
            "tars/cad/render.sh")
    cache = Path(tempfile.gettempdir()) / "tars_cad_bin"
    cache.mkdir(parents=True, exist_ok=True)
    for n in names:
        src, dst = STL_DIR / f"{n}.stl", cache / f"{n}.stl"
        if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
            _to_binary_stl(src, dst)
    return cache


def visual_xml(meshdir: Path) -> str:
    """Visual-only copy of tars.xml's kinematic tree with CAD meshes.

    Joint order and qpos layout match tars/sim/tars.xml exactly (root free
    joint then lift/roll/swing per leg), so the sim's qpos can be copied
    straight in. Mesh placement follows tars/cad/tars_mini.scad's assembly:
    torso centre at the origin, hip towers bolted to the torso sides with
    their swing bearing 4 mm inboard of the leg panel, legs/foot at the
    sim's hip points and foot offset.
    """
    return f"""<mujoco model="tars-mini-cad">
  <compiler angle="radian" autolimits="true" meshdir="{meshdir}"/>
  <option timestep="0.001" gravity="0 0 0"/>
  <visual>
    <global offwidth="2560" offheight="1440"/>
    <headlight ambient="0.30 0.30 0.30" diffuse="0.55 0.55 0.55" specular="0.25 0.25 0.25"/>
    <map znear="0.01" zfar="30"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient"
             rgb1="0.11 0.13 0.17" rgb2="0.015 0.015 0.02" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker"
             rgb1="0.24 0.26 0.29" rgb2="0.20 0.22 0.25" width="256" height="256"
             mark="edge" markrgb="0.33 0.35 0.39"/>
    <material name="floor_mat" texture="grid" texrepeat="10 10" reflectance="0.05"/>
    <mesh name="torso_m" file="torso.stl" scale="0.001 0.001 0.001"/>
    <mesh name="hip_m" file="hip.stl" scale="0.001 0.001 0.001"/>
    <mesh name="leg_m" file="leg.stl" scale="0.001 0.001 0.001"/>
    <mesh name="foot_m" file="foot.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <light pos="1 -1 2" dir="-0.4 0.4 -1" directional="true"
           diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2" castshadow="false"/>
    <geom name="floor" type="plane" size="8 8 0.05" material="floor_mat"
          contype="0" conaffinity="0"/>
    <body name="torso" pos="0 0 0.228">
      <freejoint name="root"/>
      <geom name="torso_g" type="mesh" mesh="torso_m" rgba="0.82 0.82 0.77 1"/>
      <geom name="battery_g" type="box" size="0.035 0.02 0.025" pos="0 0 -0.07"
            rgba="0.25 0.35 0.55 1"/>
      <geom name="hip_l_g" type="mesh" mesh="hip_m" pos="0 0.066 0.06005"
            rgba="0.30 0.31 0.34 1"/>
      <geom name="hip_r_g" type="mesh" mesh="hip_m" pos="0 -0.066 0.06005"
            quat="0 0 0 1" rgba="0.30 0.31 0.34 1"/>
      <body name="leg_l" pos="0 0.07 0">
        <joint name="lift_l" type="slide" axis="0 0 1" range="-0.025 0.025"/>
        <joint name="roll_l" type="hinge" axis="1 0 0" range="-2.9 2.9"/>
        <joint name="swing_l" type="hinge" axis="0 1 0" range="-2.9 2.9"/>
        <geom name="leg_l_g" type="mesh" mesh="leg_m" rgba="0.36 0.55 0.76 1"/>
        <geom name="foot_l_g" type="mesh" mesh="foot_m" pos="0 0 -0.212"
              rgba="0.13 0.14 0.16 1"/>
      </body>
      <body name="leg_r" pos="0 -0.07 0">
        <joint name="lift_r" type="slide" axis="0 0 1" range="-0.025 0.025"/>
        <joint name="roll_r" type="hinge" axis="1 0 0" range="-2.9 2.9"/>
        <joint name="swing_r" type="hinge" axis="0 1 0" range="-2.9 2.9"/>
        <geom name="leg_r_g" type="mesh" mesh="leg_m" rgba="0.88 0.53 0.24 1"/>
        <geom name="foot_r_g" type="mesh" mesh="foot_m" pos="0 0 -0.212"
              rgba="0.13 0.14 0.16 1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def sim_visual_xml() -> str:
    """Visual-only model with the exact tars.xml collision-box proportions.

    The CAD shell is still a rough first pass (wide torso, thin leg panel),
    so this mode shows the geometry the physics actually sees: 100x60x200 mm
    torso, 60x50x200 mm leg boxes at y=+-70 mm, 90x50x12 mm feet.
    """
    return """<mujoco model="tars-mini-sim-boxes">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 0"/>
  <visual>
    <global offwidth="2560" offheight="1440"/>
    <headlight ambient="0.30 0.30 0.30" diffuse="0.55 0.55 0.55" specular="0.25 0.25 0.25"/>
    <map znear="0.01" zfar="30"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient"
             rgb1="0.11 0.13 0.17" rgb2="0.015 0.015 0.02" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker"
             rgb1="0.24 0.26 0.29" rgb2="0.20 0.22 0.25" width="256" height="256"
             mark="edge" markrgb="0.33 0.35 0.39"/>
    <material name="floor_mat" texture="grid" texrepeat="10 10" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="1 -1 2" dir="-0.4 0.4 -1" directional="true"
           diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2" castshadow="false"/>
    <geom name="floor" type="plane" size="8 8 0.05" material="floor_mat"
          contype="0" conaffinity="0"/>
    <body name="torso" pos="0 0 0.228">
      <freejoint name="root"/>
      <geom name="torso_g" type="box" size="0.05 0.03 0.10"
            rgba="0.82 0.82 0.77 1"/>
      <geom name="battery_g" type="box" size="0.035 0.02 0.025" pos="0 0 -0.07"
            rgba="0.25 0.35 0.55 1"/>
      <body name="leg_l" pos="0 0.07 0">
        <joint name="lift_l" type="slide" axis="0 0 1" range="-0.025 0.025"/>
        <joint name="roll_l" type="hinge" axis="1 0 0" range="-0.14 0.5"/>
        <joint name="swing_l" type="hinge" axis="0 1 0" range="-1.0 1.0"/>
        <geom name="leg_l_g" type="box" size="0.03 0.025 0.10" pos="0 0 -0.10"
              rgba="0.36 0.55 0.76 1"/>
        <geom name="foot_l_g" type="box" size="0.045 0.025 0.006" pos="0 0 -0.206"
              rgba="0.13 0.14 0.16 1"/>
      </body>
      <body name="leg_r" pos="0 -0.07 0">
        <joint name="lift_r" type="slide" axis="0 0 1" range="-0.025 0.025"/>
        <joint name="roll_r" type="hinge" axis="1 0 0" range="-0.5 0.14"/>
        <joint name="swing_r" type="hinge" axis="0 1 0" range="-1.0 1.0"/>
        <geom name="leg_r_g" type="box" size="0.03 0.025 0.10" pos="0 0 -0.10"
              rgba="0.88 0.53 0.24 1"/>
        <geom name="foot_r_g" type="box" size="0.045 0.025 0.006" pos="0 0 -0.206"
              rgba="0.13 0.14 0.16 1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def _env_kwargs(data: dict, seconds: float) -> dict:
    """Reconstruct the training/eval TarsEnv options from policy metadata."""
    opts = policy_env_options(data)
    if "sensor_noise" not in opts:
        opts["sensor_noise"] = True    # conservative legacy playback default
    opts["max_steps"] = int(round(seconds * CTRL_HZ))
    return opts


def render(policy_path: Path, out_path: Path, seed: int, seconds: float,
           width: int, height: int, fps: int, azimuth: float,
           elevation: float, distance: float, geometry: str = "cad") -> dict:
    import mujoco

    data = json.loads(policy_path.read_text())
    task = data.get("task", "walk") or "walk"
    env_kwargs = _env_kwargs(data, seconds)
    gaps = full_realism_gaps(env_kwargs)
    if gaps:
        print(f"WARNING {policy_path.name}: replay has realism gaps: "
              + "; ".join(gaps), flush=True)
    env = TarsEnv(task=task, **env_kwargs)
    act = make_act_fn(data, env)
    env.rng = np.random.default_rng(seed)
    obs = env.reset(randomize=True)
    x0 = env.sim.pose()[0][0]

    if geometry == "cad":
        mesh_dir = _prepare_meshes()
        vm = mujoco.MjModel.from_xml_string(visual_xml(mesh_dir))
    else:
        vm = mujoco.MjModel.from_xml_string(sim_visual_xml())
    vd = mujoco.MjData(vm)
    renderer = mujoco.Renderer(vm, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance

    def sync_and_render() -> np.ndarray:
        vd.qpos[:] = env.sim.data.qpos
        vd.qvel[:] = env.sim.data.qvel
        mujoco.mj_forward(vm, vd)
        pos = env.sim.pose()[0]
        cam.lookat[:] = [pos[0], pos[1],
                         max(0.08, min(float(pos[2]) - 0.015, 0.26))]
        renderer.update_scene(vd, camera=cam)
        return np.ascontiguousarray(renderer.render())

    stride = max(1, int(round(CTRL_HZ / fps)))
    out_fps = CTRL_HZ / stride
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", f"{out_fps:.6f}", "-i", "-",
        "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ], stdin=subprocess.PIPE)

    frames = 0
    done = False
    info = {}
    ff.stdin.write(sync_and_render().tobytes())
    frames += 1
    while ((not done or task == "getup")
           and env.n_steps < env.max_steps):
        obs, _, done, info = env.step(act(obs))
        if task == "getup":
            # Render the whole episode even after the 0.5 s standing hold is
            # achieved, so the replay shows whether the robot stays up.
            step_done = False
        else:
            step_done = done
        if env.n_steps % stride == 0 or step_done:
            ff.stdin.write(sync_and_render().tobytes())
            frames += 1
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit(f"ffmpeg failed writing {out_path}")
    renderer.close()

    pos, _ = env.sim.pose()
    survived = not env.sim.fallen()
    up = float(info.get("up", env.sim.up()))
    cl, cr = env.sim.contacts()
    z = float(pos[2])
    if task == "getup":
        status = (f"success={bool(info.get('success', False))}  "
                  f"final_standing={bool(info.get('standing_ok', False))}  "
                  f"final_up={up:+.2f}  z={z:.3f} m "
                  f"(stand {env.sim.standing_z:.3f})  "
                  f"feet={int(cl)}{int(cr)}  "
                  f"loads={env.sim.foot_loads()[0]:.1f}/"
                  f"{env.sim.foot_loads()[1]:.1f} N")
    else:
        status = f"survived={survived}  up={up:+.2f}  z={z:.3f} m"
    geom_note = ("cad (APPROXIMATE shell geometry; use --geometry sim for "
                 "the exact collision boxes)" if geometry == "cad" else
                 "sim (exact tars.xml collision boxes)")
    print(f"wrote {out_path}  {frames} frames @ {out_fps:g} fps  "
          f"task={task} seed={seed}  x={pos[0] - x0:+.2f} m  "
          f"{status}  steps={env.n_steps}  size={width}x{height}  "
          f"geometry={geom_note}")
    return {"frames": frames, "survived": bool(survived), "up": up,
            "realism_gaps": gaps}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("/tmp/tars_cad.mp4"))
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--seconds", type=float, default=None,
                    help="episode length (default: policy's training seconds)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=25,
                    help="target video fps (snapped to a divisor of 50 Hz)")
    ap.add_argument("--azimuth", type=float, default=135.0,
                    help="camera azimuth deg (0/90/180/270 orbit)")
    ap.add_argument("--elevation", type=float, default=-18.0)
    ap.add_argument("--distance", type=float, default=0.72)
    ap.add_argument("--geometry", choices=["cad", "sim"], default="sim",
                    help="sim = exact tars.xml collision-box proportions "
                         "(default, what physics runs); cad = OpenSCAD shell "
                         "meshes (approximate: wide torso/thin legs)")
    args = ap.parse_args()

    data = json.loads(args.policy.read_text())
    if args.seconds is None:
        args.seconds = float(data.get("seconds", 8.0))
    render(args.policy, args.out, args.seed, args.seconds,
           args.width, args.height, args.fps,
           args.azimuth, args.elevation, args.distance,
           geometry=args.geometry)


if __name__ == "__main__":
    main()
