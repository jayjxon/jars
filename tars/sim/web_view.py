#!/usr/bin/env python3
"""Live web view of the TARS-mini simulation.

    python tars/sim/web_view.py                        # scripted gait
    python tars/sim/web_view.py --policy tars/sim/policies/forward_ars6_realistic.json

Then open http://<host>:8080 in a browser. No external JS or deps: the page
polls /state and draws the robot on a canvas.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tars_sim import (CTRL_HZ, TarsEnv, full_realism_gaps,  # noqa: E402
                      policy_env_options)
from benchmark_policy import make_act_fn  # noqa: E402


class SimRunner(threading.Thread):
    """Runs the sim at real time and publishes the latest state."""

    def __init__(self, policy: Path | None = None, task: str = "walk",
                 realtime: bool = True):
        super().__init__(daemon=True)
        self.policy = policy
        self.task = task
        self.realtime = realtime
        self.stop_flag = False
        self.lock = threading.Lock()
        self.episode = 0
        self.state = {k: 0.0 for k in
                      ("t", "x", "z", "pitch", "yaw", "sl", "sr", "ll", "lr",
                       "rl", "rr", "speed", "load")} | {
            "episode": 0, "task": task, "cl": False, "cr": False}

    def run(self):
        data = None
        task = self.task
        opts = {}
        if self.policy:
            data = json.loads(Path(self.policy).read_text())
            task = data.get("task", self.task) or self.task
            opts = policy_env_options(data)
            if "sensor_noise" not in opts:
                opts["sensor_noise"] = True
            gaps = full_realism_gaps(opts)
            if gaps:
                print(f"WARNING {Path(self.policy).name}: replay has realism "
                      f"gaps: " + "; ".join(gaps), flush=True)
        env = TarsEnv(max_steps=10**9, task=task, randomize=False, **opts)
        act = make_act_fn(data, env) if data is not None else None

        obs = env.reset()
        x0 = env.sim.pose()[0][0]
        phase = 0.0
        next_t = time.time()

        while not self.stop_flag:
            if act is not None:
                action = act(obs)
            else:
                phase += 2 * np.pi * 0.9 / CTRL_HZ
                action = np.array([
                    0.5 * max(0.0, np.cos(phase)),
                    0.5 * max(0.0, -np.cos(phase)),
                    0.4 * np.sin(phase),
                    -0.4 * np.sin(phase),
                    0.0, 0.0,
                ])
            obs, _, done, _ = env.step(action)
            pos, pitch = env.sim.pose()
            cl, cr = env.sim.contacts()
            load = env.sim.servo_load()

            with self.lock:
                self.state = {
                    "t": round(env.n_steps / CTRL_HZ, 2),
                    "x": round(float(pos[0] - x0), 3),
                    "z": round(float(pos[2]), 4),
                    "pitch": round(float(pitch), 4),
                    "yaw": round(float(env.sim.yaw()), 4),
                    "sl": round(env.sim.joint("swing_l"), 3),
                    "sr": round(env.sim.joint("swing_r"), 3),
                    "ll": round(env.sim.joint("lift_l"), 4),
                    "lr": round(env.sim.joint("lift_r"), 4),
                    "rl": round(env.sim.joint("roll_l"), 3),
                    "rr": round(env.sim.joint("roll_r"), 3),
                    "speed": round(float(env.sim.data.qvel[0]), 3),
                    "load": round(load, 3),
                    "cl": bool(cl), "cr": bool(cr),
                    "episode": self.episode,
                    "task": task,
                }

            if done:
                self.episode += 1
                obs = env.reset()
                x0 = env.sim.pose()[0][0]
                phase = 0.0

            if self.realtime:
                next_t += 1.0 / CTRL_HZ
                delay = next_t - time.time()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.time()


PAGE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>TARS-mini live</title>
<style>
  body { background:#111114; color:#ddd; font-family: ui-monospace, monospace; margin:0; }
  canvas { display:block; margin:0 auto; }
  #hud { position:absolute; left:18px; top:14px; font-size:14px; white-space:pre; color:#ccc; }
  #foot { text-align:center; color:#666; font-size:12px; margin-top:4px; }
</style>
</head>
<body>
<canvas id="c" width="960" height="440"></canvas>
<div id="hud"></div>
<div id="foot">TARS-mini live view &mdash; polling /state</div>
<script>
const c = document.getElementById('c'), ctx = c.getContext('2d');
const S = 480;              // px per metre
const groundY = 360;
let camX = 0, hist = [], last = 0;

const X = x => c.width / 2 + (x - camX) * S;
const Y = z => groundY - z * S;

function poly(pts, fill, stroke) {
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.closePath();
  ctx.fillStyle = fill; ctx.fill();
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
}

// rectangle in the x-z plane, rotated CCW, pivot at top-centre or centre
function box(cx, cz, w, h, ccw, pivotTop) {
  const pts = pivotTop
    ? [[-w/2, 0], [w/2, 0], [w/2, -h], [-w/2, -h]]
    : [[-w/2, h/2], [w/2, h/2], [w/2, -h/2], [-w/2, -h/2]];
  const co = Math.cos(ccw), si = Math.sin(ccw);
  return pts.map(([x, z]) => [X(cx + x*co - z*si), Y(cz + x*si + z*co)]);
}

async function frame(ts) {
  requestAnimationFrame(frame);
  if (ts - last < 33) return;          // ~30 fps
  last = ts;

  let s;
  try { s = await (await fetch('/state')).json(); } catch (e) { return; }
  camX = s.x;

  ctx.clearRect(0, 0, c.width, c.height);
  ctx.fillStyle = '#191920';
  ctx.fillRect(0, groundY, c.width, c.height - groundY);
  ctx.strokeStyle = '#55555f';
  ctx.beginPath(); ctx.moveTo(0, groundY); ctx.lineTo(c.width, groundY); ctx.stroke();

  // torso
  poly(box(s.x, s.z, 0.10, 0.20, -s.pitch, false), '#cfcfc4', '#222');

  // legs (roll foreshortens the side view)
  const legs = [[s.sl, s.ll, s.rl, '#4c78a8'], [s.sr, s.lr, s.rr, '#f58518']];
  for (const [sw, lift, roll, col] of legs) {
    const hx = s.x + lift * Math.sin(s.pitch);
    const hz = s.z + lift * Math.cos(s.pitch);
    const len = 0.20 * Math.cos(roll);
    const ccw = -(sw + s.pitch);
    poly(box(hx, hz, 0.06, len, ccw, true), col, '#222');
    const fx = hx - len * Math.sin(sw + s.pitch);
    const fz = hz - len * Math.cos(sw + s.pitch);
    poly(box(fx, fz, 0.09, 0.012, ccw, false), '#26262c');
  }

  // speed sparkline
  hist.push(s.speed); if (hist.length > 240) hist.shift();
  ctx.strokeStyle = '#3fa7a0'; ctx.beginPath();
  hist.forEach((v, i) => {
    const px = 12 + i, py = c.height - 12 - Math.max(-0.4, Math.min(0.4, v)) * 60;
    i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
  });
  ctx.stroke();

  document.getElementById('hud').textContent =
    `t ${s.t.toFixed(2)}s   x ${s.x.toFixed(2)}m   speed ${s.speed.toFixed(2)}m/s\n` +
    `pitch ${(s.pitch*57.2958).toFixed(0)}deg   yaw ${(s.yaw*57.2958).toFixed(0)}deg   ` +
    `episode ${s.episode}   task ${s.task}\n` +
    `contact L${s.cl ? '#' : '.'} R${s.cr ? '#' : '.'}   servo load ${(s.load*100).toFixed(0)}%`;
}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def make_handler(runner: SimRunner):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode()
                ctype = "text/html; charset=utf-8"
            elif self.path == "/state":
                with runner.lock:
                    body = json.dumps(runner.state).encode()
                ctype = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):   # keep the console clean
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, default=None)
    ap.add_argument("--task", choices=["walk", "turn"], default="walk")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--fast", action="store_true", help="run faster than real time")
    args = ap.parse_args()

    runner = SimRunner(args.policy, args.task, realtime=not args.fast)
    runner.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(runner))
    print(f"TARS-mini live view: http://localhost:{args.port}/  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop_flag = True
        server.server_close()


if __name__ == "__main__":
    main()
