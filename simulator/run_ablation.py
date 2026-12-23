"""Ablation: how small does the gain of knowing the context get when the assumptions are relaxed?

The default gain of TO-BE A (-5.3 points of early skips) rests on assumptions that favour
the context: a large fit lift (p_hit - p_miss = 0.29), precise targeting, a noise filter,
few wrong tags and a balanced context mix. This script removes them, first the fit lift
alone, then each assumption one at a time and finally all together. In every
configuration the AS-IS baseline is re-calibrated to 35.05% early skips, so only the
relaxed assumption changes. Same 30 seeds and common random numbers as run_all.py.

Real-data anchors (Chapter 5, results of the neural experiment):
  * fit lift: in the raw MSSD logs, tracks closest to what the listener kept in the first
    five plays are skipped 45.8% of the time and the farthest 56.6%, a lift of about 0.11;
  * context mix: the four listening modes cover 56.4 / 26.4 / 10.3 / 6.9% of sessions;
  * inference: the time-of-day classifier is no better than always guessing the largest
    mode (56.4%).

    .venv/bin/python run_ablation.py              (full run, about 5 min)
    .venv/bin/python run_ablation.py --plot-only  (redraw the figure from the saved CSVs)

Outputs: results/ablation_lift.csv, results/ablation_scenarios.csv,
         results/figures/sim_ablation_lift.png (also copied to ../report/figures/sim/)
"""
from __future__ import annotations

import json
import sys
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simlib import experiments as ex  # noqa: E402
from simlib.model import POLICIES_WITH_C  # noqa: E402
from simlib.params import DEFAULT, Params  # noqa: E402
from simlib.stats import paired_diff  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = RES / "figures"
REPORT_FIG = HERE.parent / "report" / "figures" / "sim"
N = 5000
METRICS = ("early_skip_rate_pct", "manual_search_rate_pct", "ttfa_mean_s")

REAL_LIFT = 0.566 - 0.458                       # MSSD logs, farthest minus closest fifth
REAL_MIX = (0.564, 0.264, 0.103, 0.069)         # MSSD listening modes
REAL_INFERENCE = 0.564                          # = always guessing the largest mode

base = DEFAULT.with_(p_miss=json.loads((RES / "run_info.json").read_text())["calibrated_p_miss"])


def calibrated(q: Params) -> Params:
    """Re-solve p_miss so that AS-IS keeps 35.05% early skips under q."""
    return ex.calibrate_p_miss(q)[0]


def with_lift(q: Params, lift: float) -> Params:
    """Bisection on p_hit so that p_hit - p_miss (p_miss re-calibrated) equals `lift`."""
    lo, hi = 0.66, 0.95
    for _ in range(10):
        mid = (lo + hi) / 2
        c = calibrated(q.with_(p_hit=mid))
        if c.p_hit - c.p_miss < lift:
            lo = mid
        else:
            hi = mid
    return c


def run(q: Params, tag: dict) -> pd.DataFrame:
    return ex.run_many([(q, s, N, POLICIES_WITH_C, tag) for s in ex.EXP_SEEDS])


def gains(df: pd.DataFrame, by: str) -> pd.DataFrame:
    d = paired_diff(df, METRICS, by=(by,))
    d["cell"] = d.apply(lambda r: f"{r.diff_mean:+.2f} [{r.diff_ci95_low:+.2f}, {r.diff_ci95_high:+.2f}]", axis=1)
    return d


def plot(lift_tab: pd.DataFrame, sc_tab: pd.DataFrame):
    """Early skips avoided (up = better) against how much more often a fitting track is kept."""
    ink, muted, grid = "#1f1f1e", "#6b6a64", "#e6e5e0"
    series = [("TO-BE B", "#eb6834", "s", "B: service guesses the context"),
              ("TO-BE A", "#2a78d6", "o", "A: one tag (our proposal)"),
              ("TO-BE C", "#1baf7a", "^", "C: two tags")]
    g = lift_tab[lift_tab.metric == "early_skip_rate_pct"].sort_values("lift")
    sc = sc_tab[(sc_tab.metric == "early_skip_rate_pct") & (sc_tab.policy == "TO-BE A")].set_index("scenario")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for pol, col, mk, label in series:
        h = g[g.policy == pol]
        x = np.r_[0.0, 100 * h.lift.values]
        y = np.r_[0.0, -h.diff_mean.values]
        ax.fill_between(x, np.r_[0.0, -h.diff_ci95_high.values], np.r_[0.0, -h.diff_ci95_low.values],
                        color=col, alpha=0.18, lw=0)
        ax.plot(x, y, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=label)
        ax.text(x[-1] + 0.8, y[-1], label, color=ink, fontsize=8.5, va="center")
    default = sc.loc["1 Default (Table 4.3)"]
    real = sc.loc["6 Real-data fit lift (0.11)"]
    low = sc.loc["7 All relaxed (lower bound)"]
    # the three highlighted points of A, each with a short tag
    tags = [(default, "default: 5.3", (0.9, -0.6), "left"),
            (real, "real logs: 1.8", (-1.0, 0.9), "right"),
            (low, "lower bound: 0.45", (1.2, 0.0), "left")]
    for row, tag, (dx, dy), ha in tags:
        x0, y0 = 100 * row.lift, -row.diff_mean
        hollow = row.name.startswith("7")
        ax.plot(x0, y0, marker="o", ms=10, mfc="white" if hollow else "#2a78d6", mec="#2a78d6", mew=2, zorder=5)
        ax.text(x0 + dx, y0 + dy, tag, fontsize=8, color=ink, ha=ha, va="center")
    ax.axhline(0, color=muted, lw=0.8)
    ax.set_xlim(0, 58)
    ax.set_ylim(-0.4, 12.8)
    ax.set_xlabel("How much more often a track that fits the context is kept (percentage points)",
                  color=ink, fontsize=9)
    ax.set_ylabel("Early skips avoided vs AS-IS (points)", color=ink, fontsize=9)
    ax.set_title("Gain shrinks as fitting tracks are preferred less (simulated)",
                 color=ink, fontsize=10.5, loc="left")
    ax.grid(color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted, labelsize=8)
    fig.text(0.01, -0.03, "Simulated data under stated assumptions; not real user data. AS-IS re-calibrated to "
             "35.05% early skips at every point. 30 replications x 5,000 sessions, 95% CI (shaded).",
             fontsize=7, color=muted)
    fig.tight_layout()
    fig.savefig(FIG / "sim_ablation_lift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    if REPORT_FIG.is_dir():
        shutil.copy2(FIG / "sim_ablation_lift.png", REPORT_FIG / "sim_ablation_lift.png")


if "--plot-only" in sys.argv:
    plot(pd.read_csv(RES / "ablation_lift.csv"), pd.read_csv(RES / "ablation_scenarios.csv"))
    sys.exit(0)

# ---------------------------------------------------------------- 1. fit-lift sweep
rows = []
for p_hit in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.67):
    q = base if p_hit == base.p_hit else calibrated(base.with_(p_hit=p_hit))
    lift = round(q.p_hit - q.p_miss, 3)
    print(f"p_hit={p_hit:.2f}  p_miss={q.p_miss:.3f}  lift={lift:.3f}")
    rows.append(run(q, {"p_hit": p_hit, "p_miss": round(q.p_miss, 4), "lift": lift}))
lift_runs = pd.concat(rows)
asis = (lift_runs[lift_runs.policy == "AS-IS"].groupby("lift").early_skip_rate_pct.mean()
        .rename("asis_early_skip_pct"))
lift_tab = gains(lift_runs, "lift").merge(asis, on="lift")
lift_tab.to_csv(RES / "ablation_lift.csv", index=False)
print(lift_tab[lift_tab.metric == "early_skip_rate_pct"]
      .pivot(index="lift", columns="policy", values="cell").sort_index(ascending=False).to_string())

# ---------------------------------------------------------------- 2. ablation scenarios
real_mix = calibrated(base.with_(context_mix=REAL_MIX))
relaxed = with_lift(base.with_(context_mix=REAL_MIX, targeting_precision=0.5, noise_filter=0.0,
                               misdeclaration=0.3, inference_accuracy=REAL_INFERENCE), REAL_LIFT)
scenarios = {
    "1 Default (Table 4.3)": base,
    "2 No noise filter": base.with_(noise_filter=0.0),
    "3 Weak targeting (0.5)": base.with_(targeting_precision=0.5),
    "4 More wrong tags (0.3)": base.with_(misdeclaration=0.3),
    "5 Real-data context mix": real_mix,
    "6 Real-data fit lift (0.11)": with_lift(base, REAL_LIFT),
    "7 All relaxed (lower bound)": relaxed,
}
rows = []
for name, q in scenarios.items():
    print(f"{name}: p_hit={q.p_hit:.3f} p_miss={q.p_miss:.3f} lift={q.p_hit - q.p_miss:.3f}")
    rows.append(run(q, {"scenario": name, "p_hit": round(q.p_hit, 4), "p_miss": round(q.p_miss, 4),
                        "lift": round(q.p_hit - q.p_miss, 3)}))
sc_runs = pd.concat(rows)
sc_tab = gains(sc_runs, "scenario")
meta = sc_runs.groupby("scenario")[["p_hit", "p_miss", "lift"]].first()
asis_sc = sc_runs[sc_runs.policy == "AS-IS"].groupby("scenario").early_skip_rate_pct.mean().rename(
    "asis_early_skip_pct")
sc_tab = sc_tab.merge(meta, on="scenario").merge(asis_sc, on="scenario")
sc_tab.to_csv(RES / "ablation_scenarios.csv", index=False)
print(sc_tab.pivot_table(index="scenario", columns=["metric", "policy"], values="cell", aggfunc="first")
      ["early_skip_rate_pct"].to_string())

plot(lift_tab, sc_tab)
print("done")
