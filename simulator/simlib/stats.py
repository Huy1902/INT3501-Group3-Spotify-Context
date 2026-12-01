"""Confidence intervals and paired differences across replications."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def ci95(x) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m = float(x.mean())
    if x.size < 2:
        return m, np.nan, np.nan
    h = float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return m, m - h, m + h


def summarize(df: pd.DataFrame, metrics, by=("policy",)) -> pd.DataFrame:
    """Mean and 95% CI (t, across replications) of each metric."""
    rows = []
    for key, g in df.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for m in metrics:
            mean, lo, hi = ci95(g[m])
            rows.append({**dict(zip(by, key)), "metric": m, "mean": mean,
                         "ci95_low": lo, "ci95_high": hi, "n_reps": int(g[m].notna().sum())})
    return pd.DataFrame(rows)


def paired_diff(df: pd.DataFrame, metrics, base="AS-IS", by=()) -> pd.DataFrame:
    """Per-replication differences policy - base (same seed => common random numbers)."""
    rows = []
    groups = df.groupby(list(by), sort=False) if by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        b = g[g.policy == base].set_index("seed")
        for pol in [x for x in g.policy.unique() if x != base]:
            o = g[g.policy == pol].set_index("seed")
            for m in metrics:
                d = (o[m] - b[m]).dropna()
                mean, lo, hi = ci95(d)
                base_mean = float(b[m].mean())
                rows.append({**dict(zip(by, key)), "policy": pol, "vs": base, "metric": m,
                             "diff_mean": mean, "diff_ci95_low": lo, "diff_ci95_high": hi,
                             "rel_change_pct": 100 * mean / base_mean if base_mean else np.nan,
                             "significant": bool(lo > 0 or hi < 0) if not np.isnan(lo) else False})
    return pd.DataFrame(rows)
