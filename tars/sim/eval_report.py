#!/usr/bin/env python3
"""Multi-episode evaluation report with uncertainty and pairwise decisions.

Runs benchmarks (or ingests `benchmark_policy.py --json` summaries) and prints
per-config mean +/- 95% CI and a pairwise comparison with an explicit
A better / B better / inconclusive decision (Welch's t-test, alpha 0.05).

    # run 100 episodes per policy, then compare every pair
    python tars/sim/eval_report.py run A.json B.json --episodes 100

    # ingest cached benchmark output (list of rows from benchmark_policy --json)
    python tars/sim/eval_report.py ingest bench_a.json bench_b.json

Per-episode CIs are bootstrap (percentile, 10k resamples over episodes);
ingested summaries without episodes fall back to a t-based CI. Survival CIs
are Wilson. numpy is enough; scipy is used for the t distribution when present.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ALPHA = 0.05
N_BOOT = 10_000

try:  # optional
    from scipy import stats as _sstats
except Exception:  # pragma: no cover
    _sstats = None


# ---------------------------------------------------------------- t distribution
def _betacf(a: float, b: float, x: float) -> float:
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student t, no scipy needed."""
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    tail = 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))
    return tail if t >= 0 else 1.0 - tail


# ---------------------------------------------------------------- statistics
def welch(a: np.ndarray, b: np.ndarray) -> dict:
    na, nb = len(a), len(b)
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se2 = va / na + vb / nb
    diff = ma - mb
    if se2 <= 0:
        return {"diff": diff, "ci": (diff, diff), "t": float("nan"),
                "df": float("nan"), "p": 1.0}
    se = math.sqrt(se2)
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t = diff / se
    p = 2 * t_sf(abs(t), df) if _sstats is None else float(
        2 * _sstats.t.sf(abs(t), df))
    crit = 1.959963984540054 if _sstats is None else float(
        _sstats.t.ppf(1 - ALPHA / 2, df))
    return {"diff": diff, "ci": (diff - crit * se, diff + crit * se),
            "t": t, "df": df, "p": p}


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return (float("nan"),) * 3
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if len(x) < 2:
        return (float(x.mean()), float(x.mean())) if len(x) else (float("nan"),) * 2
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def t_ci(mean: float, sd: float, n: int) -> tuple[float, float]:
    if n < 2:
        return (mean, mean)
    crit = 1.959963984540054 if _sstats is None else float(
        _sstats.t.ppf(1 - ALPHA / 2, n - 1))
    h = crit * sd / math.sqrt(n)
    return mean - h, mean + h


# ---------------------------------------------------------------- data loading
def run_policy(path: Path, episodes: int, duration: float, seed0: int,
               noise: bool | None = None) -> dict:
    """Same episode loop as benchmark_policy.benchmark, keeping every episode.

    The policy JSON's stored env_options (servo realism, latency, surface DR,
    obs masking) are reproduced unless an explicit noise override is given.
    """
    from benchmark_policy import make_act_fn
    from tars_sim import (CTRL_HZ, TarsEnv, full_realism_gaps,  # noqa: E402
                          policy_env_options)

    data = json.loads(path.read_text())
    opts = policy_env_options(data)
    if noise is not None:
        opts["sensor_noise"] = bool(noise)
    elif "sensor_noise" not in opts:
        opts["sensor_noise"] = True
    gaps = full_realism_gaps(opts)
    if gaps:
        print(f"WARNING {path.name}: full-realism gaps: " + "; ".join(gaps),
              file=sys.stderr, flush=True)
    env = TarsEnv(max_steps=int(round(duration * CTRL_HZ)),
                  task=data.get("task", "walk"), **opts)
    act = make_act_fn(data, env)
    dists, speeds, survived = [], [], []
    for ep in range(episodes):
        env.rng = np.random.default_rng(seed0 + ep)
        obs = env.reset(randomize=True)
        x0 = env.sim.pose()[0][0]
        steps, done = 0, False
        while not done and steps < env.max_steps:
            obs, _, done, _ = env.step(act(obs))
            steps += 1
        d = env.sim.pose()[0][0] - x0
        dists.append(d)
        speeds.append(d / (steps / CTRL_HZ))
        survived.append(0.0 if env.sim.fallen() else 1.0)
    return {"name": path.stem, "dist": np.array(dists),
            "speed": np.array(speeds), "surv": np.array(survived)}


def ingest(path: Path) -> list[dict]:
    """Read benchmark_policy.py --json output (list of rows).

    benchmark_policy prints a human-readable line before the JSON, so skip to
    the first '[' or '{'.
    """
    text = path.read_text()
    import re
    m = re.search(r"^[\[{]", text, re.M)
    if not m:
        raise SystemExit(f"{path}: no JSON found")
    rows = json.loads(text[m.start():])
    if isinstance(rows, dict):
        rows = [rows]
    out = []
    for r in rows:
        if "dist_mean" not in r and "distances" not in r:
            print(f"warning: {path}: not a benchmark row, skipped", file=sys.stderr)
            continue
        n = int(r.get("episodes", 0))
        dist = np.array(r.get("distances", []), dtype=float)
        if dist.size:
            rec = {"dist": dist, "n": dist.size}
        else:
            rec = {"dist": None, "n": n,
                   "dist_mean": float(r.get("dist_mean", float("nan"))),
                   "dist_std": float(r.get("dist_std", float("nan")))}
        surv_pct = float(r.get("survival_pct", float("nan")))
        rec.update({
            "name": f"{path.stem}:{r.get('policy', '?')}",
            "speed_mean": float(r.get("speed_mean", float("nan"))),
            "surv_pct": surv_pct,
            "surv_k": None if math.isnan(surv_pct) else surv_pct / 100.0 * n,
        })
        out.append(rec)
    return out


class Config:
    def __init__(self, rec: dict):
        self.name = rec["name"]
        self.dist = rec.get("dist")
        self.n = int(self.dist.size) if self.dist is not None else rec["n"]
        if self.dist is not None:
            self.d_mean, self.d_sd = float(np.mean(self.dist)), float(
                np.std(self.dist, ddof=1)) if self.n > 1 else 0.0
        else:
            self.d_mean, self.d_sd = rec["dist_mean"], rec["dist_std"]
        self.speed = rec.get("speed")
        self.speed_mean = (float(np.mean(self.speed)) if self.speed is not None
                           else rec.get("speed_mean", float("nan")))
        self.speed_sd = (float(np.std(self.speed, ddof=1)) if self.speed is not None
                         and self.n > 1 else float("nan"))
        self.surv = rec.get("surv")
        if self.surv is not None:
            self.surv_k = float(np.sum(self.surv))
        else:
            self.surv_k = rec.get("surv_k")


def report(cfgs: list[Config]) -> None:
    rng = np.random.default_rng(0)
    print(f"{'config':32s} {'n':>4s}  {'survival [95% CI]':>22s}  "
          f"{'distance m [95% CI]':>28s}  {'speed m/s':>18s}")
    for c in cfgs:
        if c.surv_k is not None and c.n:
            p, lo, hi = wilson(int(round(c.surv_k)), c.n)
            s = f"{100*p:5.1f}% [{100*lo:4.1f},{100*hi:5.1f}]"
        else:
            s = " " * 22
        if c.dist is not None:
            lo, hi = boot_ci(c.dist, rng)
        else:
            lo, hi = t_ci(c.d_mean, c.d_sd, c.n)
        d = f"{c.d_mean:+.3f} [{lo:+.3f},{hi:+.3f}]"
        sp = (f"{c.speed_mean:+.3f}" if math.isnan(c.speed_sd)
              else f"{c.speed_mean:+.3f}±{c.speed_sd:.3f}")
        print(f"{c.name:32s} {c.n:4d}  {s:>22s}  {d:>28s}  {sp:>18s}")

    print(f"\npairwise Welch t-test, alpha={ALPHA} two-sided "
          f"(decision on distance unless noted)")
    for i in range(len(cfgs)):
        for j in range(i + 1, len(cfgs)):
            A, B = cfgs[i], cfgs[j]
            print(f"\n{A.name}  vs  {B.name}")
            lines = []
            if A.dist is not None and B.dist is not None:
                w = welch(A.dist, B.dist)
            else:
                w = welch_summary(A.d_mean, A.d_sd, A.n, B.d_mean, B.d_sd, B.n)
            lines.append(("distance", A.d_mean, B.d_mean, w))
            if A.speed is not None and B.speed is not None:
                ws = welch(A.speed, B.speed)
            else:
                ws = welch_summary(A.speed_mean, A.speed_sd, A.n,
                                   B.speed_mean, B.speed_sd, B.n)
            lines.append(("speed   ", A.speed_mean, B.speed_mean, ws))
            for name, ma, mb, w in lines:
                dec = ("A better" if w["diff"] > 0 else "B better") if w["p"] < ALPHA \
                    else "inconclusive"
                print(f"  {name}  {ma:+.3f} vs {mb:+.3f}  "
                      f"diff {w['diff']:+.3f} [{w['ci'][0]:+.3f},{w['ci'][1]:+.3f}]  "
                      f"t={w['t']:+.2f} df={w['df']:.0f} p={w['p']:.3g}  -> {dec}")
            if A.surv_k is not None and B.surv_k is not None and A.n and B.n:
                pa, pb = A.surv_k / A.n, B.surv_k / B.n
                p = fisher_p(A.surv_k, A.n, B.surv_k, B.n)
                dec = (("A better" if pa > pb else "B better") if p < ALPHA
                       else "inconclusive")
                print(f"  survival {100*pa:.0f}% vs {100*pb:.0f}%  "
                      f"Fisher p={p:.3g}  -> {dec}")


def welch_summary(ma, sa, na, mb, sb, nb) -> dict:
    if na < 2 or nb < 2 or not math.isfinite(sa) or not math.isfinite(sb):
        return {"diff": ma - mb, "ci": (float("nan"),) * 2,
                "t": float("nan"), "df": float("nan"), "p": 1.0}
    return _welch_stats(ma, sa, na, mb, sb, nb)


def _welch_stats(ma, sa, na, mb, sb, nb) -> dict:
    se2 = sa * sa / na + sb * sb / nb
    diff = ma - mb
    if se2 <= 0:
        return {"diff": diff, "ci": (diff, diff), "t": float("nan"),
                "df": float("nan"), "p": 1.0}
    se = math.sqrt(se2)
    df = se2 ** 2 / ((sa * sa / na) ** 2 / (na - 1) + (sb * sb / nb) ** 2 / (nb - 1))
    t = diff / se
    p = 2 * t_sf(abs(t), df) if _sstats is None else float(
        2 * _sstats.t.sf(abs(t), df))
    crit = 1.959963984540054 if _sstats is None else float(
        _sstats.t.ppf(1 - ALPHA / 2, df))
    return {"diff": diff, "ci": (diff - crit * se, diff + crit * se),
            "t": t, "df": df, "p": p}


def fisher_p(k1, n1, k2, n2) -> float:
    if _sstats is not None:
        return float(_sstats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])
    # fallback: chi-square without correction
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se2 = p * (1 - p) * (1 / n1 + 1 / n2)
    if se2 <= 0:
        return 1.0
    z = abs(p1 - p2) / math.sqrt(se2)
    return math.erfc(z / math.sqrt(2))


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run", help="benchmark policy JSONs")
    r.add_argument("policies", nargs="+", type=Path)
    r.add_argument("--episodes", type=int, default=100)
    r.add_argument("--duration", type=float, default=8.0)
    r.add_argument("--seed", type=int, default=1000)
    r.add_argument("--noise", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="override stored sensor noise (default: policy env_options)")
    i = sub.add_parser("ingest", help="benchmark_policy.py --json output files")
    i.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()

    if args.mode == "run":
        if args.episodes < 100:
            print(f"WARNING: --episodes {args.episodes} < 100 is noisy; "
                  "decisions require >=100 episodes", flush=True)
        cfgs = [Config(run_policy(p, args.episodes, args.duration, args.seed,
                                  noise=args.noise))
                for p in args.policies]
    else:
        cfgs = [Config(rec) for f in args.files for rec in ingest(f)]
    report(cfgs)


if __name__ == "__main__":
    main()
