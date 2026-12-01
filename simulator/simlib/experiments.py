"""Calibration, main comparison, sensitivity sweeps and break-even search."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .model import METRICS, POLICIES, run_replication
from .params import LAMERE_SKIP_BY_30S, Params

CAL_SEEDS = range(1000, 1020)   # calibration seeds (kept apart from experiment seeds)
EXP_SEEDS = range(1, 31)        # 30 replications, fixed seeds


def _job(args):
    p, seed, n, policies, tag = args
    return [{**tag, **row} for row in run_replication(p, seed, n, policies)]


def run_many(jobs, workers=None) -> pd.DataFrame:
    workers = workers or min(12, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as ex:
        out = [row for rows in ex.map(_job, jobs, chunksize=4) for row in rows]
    return pd.DataFrame(out)


# ---------------- calibration ---------------------------------------------------

def asis_early_skip(p: Params, n=3000) -> float:
    df = run_many([(p, s, n, ("AS-IS",), {}) for s in CAL_SEEDS])
    return float(df.early_skip_rate_pct.mean())


def calibrate_p_miss(p: Params, target_pct=100 * LAMERE_SKIP_BY_30S, tol=0.05, log=None):
    """Bisection on p_miss so that the AS-IS early-skip rate hits the literature target."""
    lo, hi = 0.01, p.p_hit
    trace = []
    for _ in range(25):
        mid = (lo + hi) / 2
        val = asis_early_skip(p.with_(p_miss=mid))
        trace.append({"p_hit": p.p_hit, "p_miss": mid, "asis_early_skip_pct": val})
        if abs(val - target_pct) < tol:
            break
        if val > target_pct:   # too many skips -> raise acceptance of misfits
            lo = mid
        else:
            hi = mid
    if log is not None:
        log.extend(trace)
    return p.with_(p_miss=mid), val


# ---------------- main comparison and sweeps ------------------------------------

def main_comparison(p: Params, n=5000) -> pd.DataFrame:
    return run_many([(p, s, n, POLICIES, {}) for s in EXP_SEEDS])


MIXES = {
    "uniform": (0.25, 0.25, 0.25, 0.25),
    "default": (0.30, 0.15, 0.25, 0.30),
    "focus-heavy": (0.55, 0.15, 0.15, 0.15),
    "single-dominant": (0.85, 0.05, 0.05, 0.05),
}

SWEEPS = {
    "adoption": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "misdeclaration": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "declaration_time": [0.0, 2.0, 4.0, 8.0, 12.0, 20.0, 30.0],
    "profile_noise": [0.0, 0.1, 0.2, 0.3, 0.4],
    "patience_k": [1, 2, 3, 4, 5, 6],
    "context_mix": list(MIXES),
    "inference_accuracy": [0.25, 0.4, 0.6, 0.8, 1.0],
    "targeting_precision": [0.5, 0.65, 0.8, 0.95],
    "noise_filter": [0.0, 0.25, 0.5, 0.75, 1.0],
    "p_hit": [0.70, 0.75, 0.80, 0.85, 0.90, 0.95],   # fit lift; p_miss re-calibrated per point
}


def sweep_params(p: Params, name: str, value, cal_log=None) -> Params:
    if name == "context_mix":
        return p.with_(context_mix=MIXES[value])
    q = p.with_(**{name: value})
    if name == "p_hit":
        q, _ = calibrate_p_miss(q, log=cal_log)
    return q


def sensitivity(p: Params, n=2000, cal_log=None) -> pd.DataFrame:
    jobs = []
    for name, values in SWEEPS.items():
        for v in values:
            q = sweep_params(p, name, v, cal_log)
            tag = {"sweep": name, "value": str(v), "value_order": values.index(v),
                   "p_miss_used": q.p_miss}
            jobs += [(q, s, n, POLICIES, tag) for s in EXP_SEEDS]
    return run_many(jobs)


def heatmap_grid(p: Params, n=2000) -> pd.DataFrame:
    jobs = []
    for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        for acc in (0.25, 0.4, 0.6, 0.8, 1.0):
            q = p.with_(adoption=a, inference_accuracy=acc)
            jobs += [(q, s, n, POLICIES, {"adoption": a, "inference_accuracy": acc})
                     for s in EXP_SEEDS]
    return run_many(jobs)


# ---------------- break-even ------------------------------------------------------

def _crossing(xs, ys):
    """First x where ys changes sign (linear interpolation); None if no crossing."""
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if abs(y0) < 1e-12:
            if i == 0:
                continue     # identical policies at the end of the range (e.g. adoption = 0)
            return xs[i]
        if y0 * y1 < 0:
            return xs[i] + (xs[i + 1] - xs[i]) * (-y0) / (y1 - y0)
    return None


def break_even(sens: pd.DataFrame, metrics=("early_skip_rate_pct", "ttfa_mean_s",
                                           "manual_search_rate_pct")) -> pd.DataFrame:
    """Where does TO-BE A stop beating AS-IS, and where does it overtake / fall behind TO-BE B?
    Lower is better for all three metrics. Differences are mean paired differences over seeds."""
    rows = []
    numeric = [k for k in SWEEPS if k != "context_mix"]
    for name in numeric:
        g = sens[sens.sweep == name]
        piv = g.groupby(["value_order", "policy"])[list(metrics)].mean().unstack("policy")
        xs = [float(SWEEPS[name][i]) for i in piv.index]
        for m in metrics:
            a, b, base = piv[(m, "TO-BE A")].values, piv[(m, "AS-IS")].values, piv[(m, "TO-BE B")].values
            for comp, ref in (("TO-BE A - AS-IS", b), ("TO-BE A - TO-BE B", base)):
                d = a - ref
                x = _crossing(xs, list(d))
                inner = d[np.abs(d) > 1e-12]   # ignore points where the policies coincide
                if x is None and inner.size:
                    d = inner
                rows.append({"sweep": name, "metric": m, "comparison": comp,
                             "diff_at_min": d[0], "diff_at_max": d[-1],
                             "range": f"{xs[0]}..{xs[-1]}",
                             "break_even_value": x if x is not None else np.nan,
                             "note": ("A better (lower) everywhere in range" if (d < 0).all() else
                                      "A worse (higher) everywhere in range" if (d > 0).all() else
                                      "sign changes at break_even_value")})
    return pd.DataFrame(rows)
