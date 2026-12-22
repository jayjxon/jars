#!/usr/bin/env python3
"""Render a TARS-mini simulation trace to video.

Draws a 2D side view from the recorded joint states - torso slab, both leg
panels, feet - so you can watch the gait instead of trusting numbers.

    python tars/sim/tars_sim.py --duration 10 --video /tmp/gait.mp4
    python tars/sim/tars_sim.py --policy tars/sim/policies/forward_ars3.json --video /tmp/policy.mp4
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def render(trace: dict, out_path: Path, fps: int = 30, src_hz: int = 50):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.transforms import Affine2D

    x = np.asarray(trace["x"])
    z = np.asarray(trace["z"])
    p = np.asarray(trace["pitch"])
    n = len(x)
    sl = np.asarray(trace.get("sl", np.zeros(n)))
    sr = np.asarray(trace.get("sr", np.zeros(n)))
    ll = np.asarray(trace.get("ll", np.zeros(n)))
    lr = np.asarray(trace.get("lr", np.zeros(n)))
    rl = np.asarray(trace.get("rl", np.zeros(n)))
    rr = np.asarray(trace.get("rr", np.zeros(n)))
    cl = np.asarray(trace.get("cl", np.zeros(n, dtype=bool)))
    cr = np.asarray(trace.get("cr", np.zeros(n, dtype=bool)))
    load = np.asarray(trace.get("load", np.zeros(n)))

    step = max(1, int(round(src_hz / fps)))
    fps = src_hz / step          # what the writer actually gets
    frames = list(range(0, n, step))

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_aspect("equal")
    ax.set_ylim(-0.12, 0.45)
    ax.set_xlabel("forward (m)")
    ax.set_title("TARS-mini")
    fig.tight_layout()

    # ground
    ax.axhline(0.0, color="0.35", lw=1)
    ax.fill_between([-100, 100], -0.3, 0.0, color="0.92", zorder=0)

    def patch(w, h, color, alpha=1.0, z_=3):
        r = Rectangle((0, 0), w, h, facecolor=color, edgecolor="k",
                      linewidth=0.6, alpha=alpha, zorder=z_)
        ax.add_patch(r)
        return r

    torso = patch(0.10, 0.20, "0.80")
    leg_l = patch(0.06, 0.20, "#4c78a8", alpha=0.9)
    leg_r = patch(0.06, 0.20, "#f58518", alpha=0.9)
    foot_l = patch(0.09, 0.012, "#2a2a2a", z_=4)
    foot_r = patch(0.09, 0.012, "#2a2a2a", z_=4)
    dots = [Circle((0, 0), 0.008, color="0.45", zorder=6) for _ in range(2)]
    for d in dots:
        ax.add_patch(d)
    load_bar = Rectangle((0.76, 0.90), 0.02, 0.03, transform=ax.transAxes,
                         facecolor="#2ecc71", edgecolor="k", lw=0.5, zorder=6)
    ax.add_patch(load_bar)
    ax.text(0.76, 0.95, "servo load", transform=ax.transAxes, fontsize=8,
            family="monospace", color="0.4")
    label = ax.text(0.02, 0.92, "", transform=ax.transAxes, family="monospace",
                    fontsize=10, va="top")

    def place(rect, px, py, w, h, angle_rad, pivot="top"):
        if pivot == "top":
            rect.set_xy((px - w / 2, py - h))
        else:
            rect.set_xy((px - w / 2, py - h / 2))
        rect.set_transform(
            Affine2D().rotate_deg_around(px, py, -math.degrees(angle_rad))
            + ax.transData)

    def update(i):
        xi, zi, pi = float(x[i]), float(z[i]), float(p[i])
        ax.set_xlim(xi - 0.6, xi + 0.6)

        place(torso, xi, zi, 0.10, 0.20, pi, pivot="center")

        for rect, foot, s, lift, roll, contact, dot in (
                (leg_l, foot_l, sl[i], ll[i], rl[i], cl[i], dots[0]),
                (leg_r, foot_r, sr[i], lr[i], rr[i], cr[i], dots[1])):
            hx = xi + lift * math.sin(pi)
            hz = zi + lift * math.cos(pi)
            ang = s + pi
            length = 0.20 * math.cos(roll)   # side view foreshortens a rolled leg
            place(rect, hx, hz, 0.06, length, ang)
            foot_x = hx - length * math.sin(ang)
            foot_z = hz - length * math.cos(ang)
            place(foot, foot_x, foot_z, 0.09, 0.012, ang, pivot="center")
            dot.center = (foot_x, foot_z)
            dot.set_color("#2ecc71" if contact else "0.45")

        load_bar.set_width(float(min(1.0, load[i])) * 0.20)
        load_bar.set_facecolor("#2ecc71" if load[i] < 0.7 else "#e74c3c")

        label.set_text(f"t={i / src_hz:5.2f}s   x={xi:5.2f}m   "
                       f"pitch={math.degrees(pi):+4.0f}deg   "
                       f"load={load[i]:.2f}")
        return torso, leg_l, leg_r, foot_l, foot_r, label, *dots, load_bar

    ani = FuncAnimation(fig, update, frames=frames, interval=1000 / fps,
                        blit=False)
    ani.save(str(out_path), writer=FFMpegWriter(fps=fps, bitrate=1800))
    plt.close(fig)
    print(f"saved video -> {out_path}")
