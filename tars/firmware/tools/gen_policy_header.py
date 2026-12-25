#!/usr/bin/env python3
"""Generate policy.h for the TARS-mini firmware from a trained policy JSON.

Both policy formats exported by the simulator are understood:

  linear (ARS):  {"A": [[...]], "mean": [...], "std": [...],
                  "policy_bins": n, "obs_features": "basic|roll|full"}
  MLP (PPO):     {"kind": "mlp", "activation": "tanh",
                  "layers": [{"W": [[...]], "b": [...]}, ...]}

The observation layout is the one TarsEnv.obs() produces in tars/sim:
`--obs` selects it, defaulting to the JSON's own `obs_features` (older
policies have none; the simulator default is `full`).

    python tars/firmware/tools/gen_policy_header.py \\
        tars/sim/policies/forward_ars16_basic.json
    python tars/firmware/tools/gen_policy_header.py \\
        tars/sim/policies/ppo_t108.mlp.json --obs full

The header lands next to the sketch (tars/firmware/tars_gait/policy.h), which
is gitignored: it is a build artefact of this script and a trained policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "tars_gait" / "policy.h"

# obs_features -> (has roll channels, has foot contacts).  A getup policy
# also drops the 3 root linear-velocity slots in TarsEnv.obs(), because the
# robot has no root-velocity sensor and the getup task trains without them.
FEATURES = {"basic": (False, False), "roll": (True, False), "full": (True, True)}
JOINTS = 6


def cfloat(v: float) -> str:
    """A valid C float literal (0.0f, 1e-05f, ... - never bare 0f)."""
    s = f"{float(v):.9g}"
    if not any(ch in s for ch in ".eE"):
        s += ".0"
    return s + "f"


def c_array(ctype: str, name: str, values, per_line: int = 8) -> str:
    vals = list(values)
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append("  " + ", ".join(cfloat(v) for v in vals[i:i + per_line]) + ",")
    return (f"const {ctype} {name}[{len(vals)}] = {{\n"
            + "\n".join(lines) + "\n};\n")


def policy_task(data: dict) -> str:
    return str(data.get("task") or "walk")


def policy_obs_name(data: dict, override: str | None = None) -> str:
    if override:
        return override
    env = data.get("env_options") or {}
    chosen = data.get("obs_features") or env.get("obs_features")
    if chosen:
        return str(chosen)
    # Keep the legacy distinction used by the simulator: old getup policies
    # trained on the roll layout; everything else defaulted to full.
    return "roll" if policy_task(data) == "getup" else "full"


def check_obs(obs_dim: int, obs_name: str, task: str,
              heading_obs: bool = False) -> tuple[bool, bool, bool, bool]:
    has_roll, has_contact = FEATURES[obs_name]
    has_contact = has_contact and task != "getup"
    has_root_vel = task != "getup"
    has_heading = bool(heading_obs)
    # 17 = height error + pitch pair + 6 joint pos + 6 joint vel + clock pair
    expected = (17 + 2 * has_roll + 3 * has_root_vel + 2 * has_contact
                + 2 * has_heading)
    if obs_dim != expected:
        raise SystemExit(
            f"policy observation is {obs_dim} wide but task={task!r} with "
            f"obs_features={obs_name!r}, heading_obs={has_heading} gives "
            f"{expected}. Pass --obs basic|roll|full to match how the policy "
            "was trained.")
    return has_roll, has_contact, has_root_vel, has_heading


def layout_block(has_roll: bool, has_contact: bool, has_root_vel: bool,
                 has_heading: bool) -> str:
    return (
        f"constexpr bool POLICY_HAS_ROLL = {'true' if has_roll else 'false'};\n"
        f"constexpr bool POLICY_HAS_CONTACT = {'true' if has_contact else 'false'};\n"
        f"constexpr bool POLICY_HAS_ROOT_VEL = "
        f"{'true' if has_root_vel else 'false'};\n"
        f"constexpr bool POLICY_HAS_HEADING = "
        f"{'true' if has_heading else 'false'};\n")


def linear_header(data: dict, obs_name: str, task: str,
                  heading_obs: bool = False) -> str:
    A = data["A"]
    mean, std = data["mean"], data["std"]
    bins = max(1, int(data.get("policy_bins", 1)))
    rows, cols = len(A), len(A[0])
    if rows % bins or rows // bins != JOINTS:
        raise SystemExit(
            f"A is {rows}x{cols} with {bins} bins -> {rows // bins} actions per "
            f"bin; this firmware drives {JOINTS} joints")
    for row in A:
        if len(row) != cols:
            raise SystemExit("A has ragged rows")
    if len(mean) != cols or len(std) != cols:
        raise SystemExit(f"mean/std are {len(mean)}/{len(std)}, A expects {cols}")
    has_roll, has_contact, has_root_vel, has_heading = check_obs(
        cols, obs_name, task, heading_obs)
    flat = [A[b * JOINTS + k][j] for b in range(bins) for k in range(JOINTS)
            for j in range(cols)]
    return (
        "#pragma once\n"
        f"constexpr int POLICY_OBS = {cols};\n"
        f"constexpr int POLICY_ACT = {JOINTS};\n"
        f"constexpr int POLICY_BINS = {bins};\n"
        + layout_block(has_roll, has_contact, has_root_vel, has_heading)
        + "#define POLICY_IS_MLP 0\n\n"
        "// action = clip(A[bin] * (obs - mean) / std, -1, 1)\n"
        + c_array("float", "POLICY_MEAN", mean) + "\n"
        + c_array("float", "POLICY_STD", std) + "\n"
        + c_array("float", "POLICY_A", flat)
    )


def mlp_header(data: dict, obs_name: str, task: str,
               heading_obs: bool = False) -> str:
    if data.get("activation", "tanh") != "tanh":
        raise SystemExit("only tanh MLP policies are supported")
    layers = data["layers"]
    if not layers:
        raise SystemExit("MLP has no layers")
    in_dim = len(layers[0]["W"][0])
    sizes = [in_dim]
    weights, biases = [], []
    for i, layer in enumerate(layers):
        W, b = layer["W"], layer["b"]
        if len(W) != len(b):
            raise SystemExit(f"layer {i}: {len(W)} W rows but {len(b)} biases")
        if len(W[0]) != sizes[-1]:
            raise SystemExit(
                f"layer {i}: input {len(W[0])} but previous output {sizes[-1]}")
        for row in W:
            if len(row) != sizes[-1]:
                raise SystemExit(f"layer {i}: ragged W rows")
            weights.extend(row)
        biases.extend(b)
        sizes.append(len(b))
    if sizes[-1] != JOINTS:
        raise SystemExit(
            f"MLP outputs {sizes[-1]} actions; this firmware drives {JOINTS} joints")
    has_roll, has_contact, has_root_vel, has_heading = check_obs(
        in_dim, obs_name, task, heading_obs)
    mean = data.get("obs_mean")
    std = data.get("obs_std")
    if (mean is None) != (std is None):
        raise SystemExit("MLP policy has only one of obs_mean / obs_std")
    use_norm = mean is not None
    if use_norm:
        if len(mean) != in_dim or len(std) != in_dim:
            raise SystemExit(
                f"obs_mean/obs_std are {len(mean)}/{len(std)} wide, "
                f"MLP expects {in_dim}")
        if any(float(v) <= 0.0 for v in std):
            raise SystemExit("obs_std contains a non-positive value")
        mean_v, std_v = mean, std
    else:
        mean_v = [0.0] * in_dim
        std_v = [1.0] * in_dim
    size_lines = ", ".join(str(s) for s in sizes)
    return (
        "#pragma once\n"
        f"constexpr int POLICY_OBS = {in_dim};\n"
        f"constexpr int POLICY_ACT = {JOINTS};\n"
        f"constexpr int POLICY_BINS = 1;\n"
        + layout_block(has_roll, has_contact, has_root_vel, has_heading)
        + "#define POLICY_IS_MLP 1\n"
        f"constexpr bool POLICY_MLP_USE_NORM = "
        f"{'true' if use_norm else 'false'};\n"
        f"constexpr int POLICY_MLP_LAYERS = {len(layers)};\n"
        f"constexpr int POLICY_MLP_SIZES[POLICY_MLP_LAYERS + 1] = {{{size_lines}}};\n"
        f"constexpr int POLICY_MAX_NODES = {max(sizes)};\n\n"
        "// x = clip((obs - mean) / (std + 1e-8), -10, 10) when USE_NORM;\n"
        "// then tanh(W x + b) per layer, last layer linear, clip to [-1, 1]\n"
        + c_array("float", "POLICY_MLP_MEAN", mean_v)
        + "\n" + c_array("float", "POLICY_MLP_STD", std_v)
        + "\n" + c_array("float", "POLICY_MLP_W", weights)
        + "\n" + c_array("float", "POLICY_MLP_B", biases)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="policy JSON from the simulator")
    ap.add_argument("--obs", choices=sorted(FEATURES), default=None,
                    help="observation set the policy was trained with "
                         "(default: the JSON's obs_features, else full)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"output header (default: {DEFAULT_OUT})")
    args = ap.parse_args()

    data = json.loads(args.policy.read_text())
    task = policy_task(data)
    obs_name = policy_obs_name(data, args.obs)
    if obs_name not in FEATURES:
        raise SystemExit(f"unknown obs_features {obs_name!r} in {args.policy}")
    env = data.get("env_options") or {}
    hw_obs = data.get("hardware_obs", env.get("hardware_obs"))
    height_sensor = bool(data.get("height_sensor",
                                  env.get("height_sensor", False)))
    settle = data.get("settle_rule") or {}
    has_settle = bool(settle)
    raw_heading = data.get("heading_obs")
    if raw_heading is None:
        raw_heading = env.get("heading_obs", False)
    heading_obs = bool(raw_heading)
    warning = ""
    if not hw_obs:
        warning = ("// WARNING: policy was not recorded as trained with "
                   "--hardware-obs; the robot still zeros unmeasured channels,\n"
                   "// so deployment observations will differ from training.\n")
    elif task == "getup" and not height_sensor:
        warning = ("// WARNING: getup policy expects height error but no height "
                   "sensor was recorded (--height-sensor);\n"
                   "// the firmware height channel will read 0.\n")
    settle_block = (
        f"constexpr bool POLICY_HAS_HEIGHT_SENSOR = "
        f"{'true' if height_sensor else 'false'};\n"
        f"constexpr bool POLICY_HAS_SETTLE_RULE = "
        f"{'true' if has_settle else 'false'};\n"
        f"constexpr float POLICY_SETTLE_UP = "
        f"{cfloat(settle.get('up_threshold', 0.99))};\n"
        f"constexpr int POLICY_SETTLE_HOLD = "
        f"{int(settle.get('hold_steps', 50))};\n"
    )
    kind = "mlp" if data.get("kind") == "mlp" else "linear"
    body = (mlp_header(data, obs_name, task, heading_obs) if kind == "mlp"
            else linear_header(data, obs_name, task, heading_obs))
    header = (
        "// Auto-generated by tars/firmware/tools/gen_policy_header.py - do not edit.\n"
        f"// Source: {args.policy.name}  (kind={kind}, task={task}, "
        f"obs={obs_name}, heading={heading_obs})\n"
        + warning + settle_block + body
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
