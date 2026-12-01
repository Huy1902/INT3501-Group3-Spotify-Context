"""Check the simulator against closed forms (like the Erlang C check in the L4 notebook).

Simplified case "CONST": every feed track is kept with the same probability p,
no open time, no declaration. Then the number of early skips before the first
kept track is geometric:
  (V1) E[skips before first keep]            = (1-p)/p                (no patience limit)
  (V2) early-skip rate                        = 1-p                    (no patience limit)
  (V3) E[time to first kept track]            = (1-p)/p * E[skip time] (no patience limit)
  (V4) P(K skips in a row before first keep)  = (1-p)^K
  (V5) E[skips before keep or patience break] = (1-p)(1-(1-p)^K)/p
Full policies, default parameters:
  (V6) P(first track kept) = analytic mixture over context / adoption / declaration branches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import POLICIES, analytic_first_track_accept, draw_randoms, simulate
from .params import Params, mean_skip_time
from .stats import ci95

NO_LIMIT = 10**9


def _row(case, quantity, formula_txt, formula, samples):
    m, lo, hi = ci95(samples)
    return {"case": case, "quantity": quantity, "formula": formula_txt,
            "closed_form": formula, "sim_mean": m, "ci95_low": lo, "ci95_high": hi,
            "abs_error": abs(m - formula), "inside_ci": bool(lo <= formula <= hi)}


def run_verification(p: Params, n_reps=30, n_sessions=4000, seed0=5000) -> pd.DataFrame:
    rows = []
    es = mean_skip_time()
    block = 0  # every case gets its own independent block of seeds
    for pk in (0.3, 0.5, 0.7):
        v1, v2, v3 = [], [], []
        block += 1
        for s in range(n_reps):
            r = draw_randoms(seed0 + 1000 * block + s, n_sessions, 200)
            o = simulate(p, "CONST", r, const_p=pk, patience=NO_LIMIT, fixed_len=200, open_time=False)
            v1.append(o["skips_before"].mean())
            v2.append(o["early_skips"].sum() / o["started"].sum())
            v3.append(np.nanmean(o["ttfa"]))
        case = f"p={pk}, K=inf"
        rows.append(_row(case, "E[skips before first keep]", "(1-p)/p", (1 - pk) / pk, v1))
        rows.append(_row(case, "early-skip rate", "1-p", 1 - pk, v2))
        rows.append(_row(case, "E[time to first kept track] (s)", "(1-p)/p*E[skip time]",
                         (1 - pk) / pk * es, v3))
    for pk in (0.4, 0.6):
        for K in (2, 3, 5):
            v4, v5 = [], []
            block += 1
            for s in range(n_reps):
                r = draw_randoms(seed0 + 1000 * block + s, n_sessions, 20)
                o = simulate(p, "CONST", r, const_p=pk, patience=K, fixed_len=20, open_time=False)
                v4.append(o["break_before"].mean())
                v5.append(o["skips_before"].mean())
            case = f"p={pk}, K={K}"
            q = 1 - pk
            rows.append(_row(case, "P(patience break before first keep)", "(1-p)^K", q**K, v4))
            rows.append(_row(case, "E[skips before keep or break]", "(1-p)(1-(1-p)^K)/p",
                             q * (1 - q**K) / pk, v5))
    for pol in POLICIES:
        v6 = []
        block += 1
        for s in range(n_reps):
            r = draw_randoms(seed0 + 1000 * block + s, n_sessions, p.session_len_max)
            v6.append(simulate(p, pol, r)["first_kept"].mean())
        rows.append(_row(f"{pol}, default params", "P(first track kept)",
                         "mixture over branches", analytic_first_track_accept(p, pol), v6))
    return pd.DataFrame(rows)
