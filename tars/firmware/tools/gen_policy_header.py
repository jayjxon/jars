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

# obs_features -> (has roll channels, has foot contacts)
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


def check_obs(obs_dim: int, obs_name: str) -> tuple[bool, bool]:
    has_roll, has_contact = FEATURES[obs_name]
    expected = 20 + 2 * has_roll + 2 * has_contact
    if obs_dim != expected:
        raise SystemExit(
            f"policy observation is {obs_dim} wide but obs_features="
            f"{obs_name!r} gives {expected}. Pass --obs basic|roll|full to "
            f"match how the policy was trained.")
    return has_roll, has_contact


def layout_block(has_roll: bool, has_contact: bool) -> str:
    return (
        f"constexpr bool POLICY_HAS_ROLL = {'true' if has_roll else 'false'};\n"
        f"constexpr bool POLICY_HAS_CONTACT = {'true' if has_contact else 'false'};\n")


def linear_header(data: dict, obs_name: str) -> str:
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
    has_roll, has_contact = check_obs(cols, obs_name)
    flat = [A[b * JOINTS + k][j] for b in range(bins) for k in range(JOINTS)
            for j in range(cols)]
    return (
        "#pragma once\n"
        f"constexpr int POLICY_OBS = {cols};\n"
        f"constexpr int POLICY_ACT = {JOINTS};\n"
        f"constexpr int POLICY_BINS = {bins};\n"
        + layout_block(has_roll, has_contact)
        + "#define POLICY_IS_MLP 0\n\n"
        "// action = clip(A[bin] * (obs - mean) / std, -1, 1)\n"
        + c_array("float", "POLICY_MEAN", mean) + "\n"
        + c_array("float", "POLICY_STD", std) + "\n"
        + c_array("float", "POLICY_A", flat)
    )


def mlp_header(data: dict, obs_name: str) -> str:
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
    has_roll, has_contact = check_obs(in_dim, obs_name)
    size_lines = ", ".join(str(s) for s in sizes)
    return (
        "#pragma once\n"
        f"constexpr int POLICY_OBS = {in_dim};\n"
        f"constexpr int POLICY_ACT = {JOINTS};\n"
        f"constexpr int POLICY_BINS = 1;\n"
        + layout_block(has_roll, has_contact)
        + "#define POLICY_IS_MLP 1\n"
        f"constexpr int POLICY_MLP_LAYERS = {len(layers)};\n"
        f"constexpr int POLICY_MLP_SIZES[POLICY_MLP_LAYERS + 1] = {{{size_lines}}};\n"
        f"constexpr int POLICY_MAX_NODES = {max(sizes)};\n\n"
        "// x = tanh(W x + b) per layer, last layer linear, then clip to [-1, 1]\n"
        + c_array("float", "POLICY_MLP_W", weights)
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
    obs_name = args.obs or data.get("obs_features") or "full"
    if obs_name not in FEATURES:
        raise SystemExit(f"unknown obs_features {obs_name!r} in {args.policy}")

    kind = "mlp" if data.get("kind") == "mlp" else "linear"
    body = mlp_header(data, obs_name) if kind == "mlp" else linear_header(data, obs_name)
    header = (
        "// Auto-generated by tars/firmware/tools/gen_policy_header.py - do not edit.\n"
        f"// Source: {args.policy.name}  (kind={kind}, obs={obs_name})\n"
        + body
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
