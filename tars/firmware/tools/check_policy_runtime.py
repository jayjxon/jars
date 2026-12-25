#!/usr/bin/env python3
"""Host check: generated C++ policy runtime matches the simulator policy.

Compiles a tiny C++ harness against ``gen_policy_header.py`` output and
``tars_gait/policy_runtime.h`` for every observation layout, then checks:

  * MLP forward pass with VecNormalize mean/std and clipping,
  * linear / phase-binned forward pass,
  * ``layout_observation()`` channel positions and zero-filled channels,
  * exact equality with ``TarsEnv(hardware_obs=True).obs()`` so the firmware
    sees the same observation layout as deployment training.

Run from the repo root (inside the sim shell for the MuJoCo part):

    python tars/firmware/tools/check_policy_runtime.py
"""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "tars" / "firmware" / "tools" / "gen_policy_header.py"
RUNTIME = ROOT / "tars" / "firmware" / "tars_gait" / "policy_runtime.h"
JOINTS = 6

HARNESS = r'''
#include <cstdio>
#include <cstring>
#include "policy_runtime.h"

int main(int argc, char **argv) {
  bool layout = argc > 1 && std::strcmp(argv[1], "layout") == 0;
  if (layout) {
    float v[20];
    for (int j = 0; j < 20; j++) {
      if (std::scanf("%f", &v[j]) != 1) return 2;
    }
    PolicyInputs in;
    in.heightError = v[19];
    in.pitchRad = v[0];
    in.pitchRateRad = v[1];
    in.rollRad = v[2];
    in.rollRateRad = v[3];
    for (int j = 0; j < 6; j++) in.joint[j] = v[4 + j];
    in.clockPhase = v[10];
    in.yawRad = v[11];
    in.yawRateRad = v[12];
    for (int j = 0; j < 6; j++) in.jointVel[j] = v[13 + j];
    float obs[POLICY_OBS];
    layout_observation(in, obs);
    for (int j = 0; j < POLICY_OBS; j++) {
      std::printf("%.9g%c", obs[j], j + 1 == POLICY_OBS ? '\n' : ' ');
    }
    return 0;
  }
  float obs[POLICY_OBS];
  while (true) {
    for (int j = 0; j < POLICY_OBS; j++) {
      if (std::scanf("%f", &obs[j]) != 1) return 0;
    }
    float action[POLICY_ACT];
    policy_forward(obs, action);
    for (int k = 0; k < POLICY_ACT; k++) {
      std::printf("%.9g%c", action[k], k + 1 == POLICY_ACT ? '\n' : ' ');
    }
  }
}
'''


def run(cmd, **kwargs):
    return subprocess.run(cmd, check=True, text=True, **kwargs)


def make_policy(task: str, obs_features: str, kind: str,
                bins: int = 1, heading_obs: bool = False) -> tuple[dict, int]:
    rng = random.Random(1234 + bins + len(obs_features) * 7
                         + (100 if task == "getup" else 0)
                         + (1000 if heading_obs else 0))
    has_roll = obs_features in ("roll", "full")
    has_contact = obs_features == "full" and task != "getup"
    has_root_vel = task != "getup"
    has_heading = bool(heading_obs)
    dim = (17 + 2 * has_roll + 2 * has_contact + 3 * has_root_vel
           + 2 * has_heading)
    if kind == "mlp":
        layers = []
        sizes = [dim, 12, 8, JOINTS]
        for a, b in zip(sizes, sizes[1:]):
            layers.append({
                "W": [[rng.uniform(-0.6, 0.6) for _ in range(a)]
                      for _ in range(b)],
                "b": [rng.uniform(-0.2, 0.2) for _ in range(b)],
            })
        return {
            "kind": "mlp", "activation": "tanh", "layers": layers,
            "task": task, "obs_features": obs_features,
            "hardware_obs": True, "heading_obs": has_heading,
            "obs_mean": [rng.uniform(-1.0, 1.0) for _ in range(dim)],
            "obs_std": [rng.uniform(0.2, 2.0) for _ in range(dim)],
        }, dim
    A = [[rng.uniform(-0.5, 0.5) for _ in range(dim)]
         for _ in range(JOINTS * bins)]
    return {
        "kind": "linear", "task": task, "obs_features": obs_features,
        "hardware_obs": True, "heading_obs": has_heading,
        "policy_bins": bins,
        "A": A,
        "mean": [rng.uniform(-1.0, 1.0) for _ in range(dim)],
        "std": [rng.uniform(0.2, 2.0) for _ in range(dim)],
    }, dim


def python_forward(data: dict, obs: list[float]) -> list[float]:
    if data.get("kind") == "mlp":
        x = [float(v) for v in obs]
        mean = data["obs_mean"]
        std = data["obs_std"]
        x = [max(-10.0, min(10.0, (v - m) / (s + 1e-8)))
             for v, m, s in zip(x, mean, std)]
        layers = data["layers"]
        for i, layer in enumerate(layers):
            y = []
            for row, b in zip(layer["W"], layer["b"]):
                s = b + sum(w * v for w, v in zip(row, x))
                if i < len(layers) - 1:
                    s = math.tanh(s)
                y.append(s)
            x = y
        return [max(-1.0, min(1.0, v)) for v in x]
    A = data["A"]
    mean, std = data["mean"], data["std"]
    bins = max(1, int(data.get("policy_bins", 1)))
    x = [(v - m) / (s + 1e-8) for v, m, s in zip(obs, mean, std)]
    if bins > 1:
        ang = (math.atan2(x[-2], x[-1]) + 2 * math.pi) % (2 * math.pi)
        b = min(bins - 1, int(ang / (2 * math.pi / bins)))
        A = A[b * JOINTS:(b + 1) * JOINTS]
    return [max(-1.0, min(1.0, sum(w * v for w, v in zip(row, x))))
            for row in A]


def expected_layout(task: str, obs_features: str, vals: list[float],
                    heading_obs: bool = False):
    pitch, pitch_rate, roll, roll_rate = vals[:4]
    joints = vals[4:10]
    phase = vals[10]
    yaw, yaw_rate = vals[11], vals[12]
    joint_vels = vals[13:19] if len(vals) >= 19 else [0.0] * 6
    height = vals[19] if len(vals) >= 20 else 0.0
    has_roll = obs_features in ("roll", "full")
    has_contact = obs_features == "full" and task != "getup"
    has_root_vel = task != "getup"
    obs = [height, pitch, pitch_rate]
    if has_roll:
        obs += [roll, roll_rate]
    obs += joints
    obs += joint_vels
    if has_root_vel:
        obs += [0.0] * 3
    if has_contact:
        obs += [0.0, 0.0]
    if heading_obs:
        obs += [yaw, yaw_rate]
    obs += [math.sin(phase), math.cos(phase)]
    return obs


def compile_harness(tmp: Path, data: dict, dim: int) -> Path:
    policy_path = tmp / "policy.json"
    policy_path.write_text(json.dumps(data))
    header = tmp / "policy.h"
    run([sys.executable, str(GEN), str(policy_path), "--out", str(header)])
    shutil.copyfile(RUNTIME, tmp / "policy_runtime.h")
    (tmp / "harness.cpp").write_text(HARNESS)
    exe = tmp / "harness"
    run(["g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-o", str(exe),
         str(tmp / "harness.cpp")], cwd=tmp)
    return exe


def check_close(got: list[float], want: list[float], what: str,
                tol: float = 2e-4) -> None:
    if len(got) != len(want):
        raise AssertionError(f"{what}: length {len(got)} != {len(want)}")
    for i, (g, w) in enumerate(zip(got, want)):
        if abs(g - w) > tol:
            raise AssertionError(f"{what}[{i}]: C++ {g} != Python {w}")


def check_policy_case(tmp: Path, task: str, obs_features: str, kind: str,
                      bins: int = 1, heading_obs: bool = False) -> tuple[Path, dict, int]:
    data, dim = make_policy(task, obs_features, kind, bins, heading_obs)
    exe = compile_harness(tmp, data, dim)
    rng = random.Random(99 + dim)

    # Forward pass: random + out-of-range observations to exercise clipping.
    samples = []
    for k in range(12):
        if k == 0:
            samples.append([1e4 if i % 2 else -1e4 for i in range(dim)])
        else:
            samples.append([rng.uniform(-4.0, 4.0) for _ in range(dim)])
    stdin = "\n".join(" ".join(f"{v:.9g}" for v in s) for s in samples) + "\n"
    out = run([str(exe)], input=stdin, capture_output=True).stdout
    got_rows = [[float(v) for v in line.split()] for line in out.splitlines()]
    if len(got_rows) != len(samples):
        raise AssertionError(f"{what(task, obs_features, kind, bins)}: "
                             f"{len(got_rows)} outputs")
    for n, (obs, got) in enumerate(zip(samples, got_rows)):
        want = python_forward(data, obs)
        check_close(got, want,
                    f"{what(task, obs_features, kind, bins, heading_obs)} "
                    f"forward[{n}]")

    # Layout pass: structure matches the simulator observation layout.
    if kind == "mlp":
        for n in range(5):
            vals = [rng.uniform(-1.5, 1.5) for _ in range(10)]
            vals.append(rng.uniform(-math.pi, math.pi))
            vals += [rng.uniform(-math.pi, math.pi),
                     rng.uniform(-2.0, 2.0)]
            vals += [rng.uniform(-2.0, 2.0) for _ in range(6)]
            vals.append(rng.uniform(-0.2, 0.2))
            stdin = " ".join(f"{v:.9g}" for v in vals) + "\n"
            out = run([str(exe), "layout"], input=stdin,
                      capture_output=True).stdout.strip()
            got = [float(v) for v in out.split()]
            want = expected_layout(task, obs_features, vals, heading_obs)
            check_close(got, want,
                        f"{what(task, obs_features, kind, bins, heading_obs)} "
                        f"layout[{n}]", tol=2e-6)
    return exe, data, dim


def what(task, obs_features, kind, bins, heading_obs=False):
    return (f"{kind}(task={task},obs={obs_features},bins={bins},"
            f"heading={int(bool(heading_obs))})")


def check_sim_hardware_obs(exes: dict, tmp: Path) -> None:
    sys.path.insert(0, str(ROOT / "tars" / "sim"))
    import mujoco  # noqa: F401
    import numpy as np
    from tars_sim import TarsEnv

    action = [0.4, -0.3, 0.2, -0.2, 0.1, -0.1]
    for task, obs_features, heading_obs, height_sensor in (
            ("walk", "full", False, False), ("walk", "roll", False, False),
            ("walk", "basic", False, False), ("getup", "roll", False, False),
            ("getup", "basic", False, False), ("walk", "full", True, False),
            ("walk", "roll", True, False), ("getup", "roll", True, False),
            ("getup", "roll", False, True), ("walk", "full", True, True)):
        env = TarsEnv(max_steps=100, task=task, hardware_obs=True,
                      sensor_noise=False, obs_features=obs_features,
                      heading_obs=heading_obs, height_sensor=height_sensor,
                      randomize=False)
        ref = TarsEnv(max_steps=100, task=task, hardware_obs=False,
                      sensor_noise=False, obs_features=obs_features,
                      heading_obs=heading_obs, height_sensor=height_sensor,
                      randomize=False)
        env.rng = np.random.default_rng(7)
        ref.rng = np.random.default_rng(7)
        obs = env.reset(randomize=False)
        ref_obs = ref.reset(randomize=False)
        for _ in range(3):
            obs, _, _, _ = env.step(action)
            ref_obs, _, _, _ = ref.step(action)
        key = (task, obs_features, heading_obs)
        exe, data, dim = exes[key]
        tag = (f"{task}/{obs_features}/heading={int(heading_obs)}/"
               f"height_sensor={int(height_sensor)}")
        if env.obs_dim != dim:
            raise AssertionError(f"{tag}: env obs_dim "
                                 f"{env.obs_dim} != generated {dim}")
        if len(obs) != dim or len(ref_obs) != dim:
            raise AssertionError(f"{tag}: obs length "
                                 f"{len(obs)}/{len(ref_obs)} != {dim}")

        has_roll = obs_features in ("roll", "full")
        jpos = 5 if has_roll else 3
        jvel = jpos + 6
        masked = set() if height_sensor else {0}
        root_end = jvel + 6
        if task != "getup":
            masked |= set(range(root_end, root_end + 3))
            root_end += 3
        if task != "getup" and obs_features == "full":
            masked |= set(range(root_end, root_end + 2))
        for idx in masked:
            if abs(float(obs[idx])) > 1e-7:
                raise AssertionError(f"{tag}: masked obs[{idx}]"
                                     f" = {obs[idx]} (expected 0)")
        for idx in range(dim):
            if idx in masked:
                continue
            if abs(float(obs[idx]) - float(ref_obs[idx])) > 1e-7:
                raise AssertionError(
                    f"{tag}: obs[{idx}] changed by "
                    f"hardware_obs ({obs[idx]} vs {ref_obs[idx]}); should "
                    "only zero unmeasured channels")

        # Feed the simulator's measurable channels through the compiled C++
        # layout_observation() and compare the whole vector.
        joints = [float(v) for v in obs[jpos:jpos + 6]]
        joint_vels = [float(v) for v in obs[jvel:jvel + 6]]
        phase = math.atan2(float(obs[-2]), float(obs[-1]))
        if heading_obs:
            yaw, yaw_rate = float(obs[-4]), float(obs[-3])
        else:
            yaw, yaw_rate = 0.0, 0.0
        vals = [float(obs[1]), float(obs[2]), 0.0, 0.0,
                *joints, phase, yaw, yaw_rate, *joint_vels, float(obs[0])]
        if has_roll:
            vals[2], vals[3] = float(obs[3]), float(obs[4])
        stdin = " ".join(f"{v:.9g}" for v in vals) + "\n"
        out = run([str(exe), "layout"], input=stdin,
                  capture_output=True).stdout.strip()
        got = [float(v) for v in out.split()]
        check_close(got, [float(v) for v in obs],
                    f"sim hardware_obs layout {tag}", tol=2e-5)

def main() -> None:
    cases = [
        ("walk", "full", "mlp", 1, False),
        ("walk", "full", "linear", 1, False),
        ("walk", "full", "linear", 4, False),
        ("walk", "roll", "mlp", 1, False),
        ("walk", "basic", "mlp", 1, False),
        ("turn", "full", "mlp", 1, False),
        ("getup", "full", "mlp", 1, False),   # getup full == roll 19-channel layout
        ("getup", "roll", "mlp", 1, False),
        ("getup", "basic", "mlp", 1, False),
        ("getup", "roll", "linear", 1, False),
        ("walk", "full", "mlp", 1, True),
        ("walk", "roll", "linear", 1, True),
        ("walk", "full", "linear", 4, True),
        ("getup", "roll", "mlp", 1, True),
    ]
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        exes = {}
        for n, (task, obs_features, kind, bins, heading_obs) in enumerate(cases):
            tmp = base / f"case{n}"
            tmp.mkdir()
            exe, data, dim = check_policy_case(tmp, task, obs_features,
                                               kind, bins, heading_obs)
            exes[(task, obs_features, heading_obs)] = (exe, data, dim)
            print(f"PASS  C++ runtime parity: "
                  f"{what(task, obs_features, kind, bins, heading_obs)} "
                  f"obs={dim}")
        check_sim_hardware_obs(exes, base)
        print("PASS  simulator hardware_obs layout matches firmware")


if __name__ == "__main__":
    main()
