"""Live demo for the presentation: compare AS-IS, TO-BE A and TO-BE B in a few seconds.

    .venv/bin/python demo.py                              # report defaults
    .venv/bin/python demo.py --adoption 0.8 --decl 1.5    # what if most listeners tap, and fast?
    .venv/bin/python demo.py --accuracy 0.4               # what if inference is poor?

Uses the calibrated p_miss from the full run (results/run_info.json) instead of
re-calibrating, and fewer replications than run_all.py, so the numbers are close
to the report but not identical. All output is SIMULATED data.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from simlib import experiments as ex
from simlib.model import POLICIES
from simlib.params import DEFAULT

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adoption", type=float, default=DEFAULT.adoption, help="share of sessions that declare (TO-BE A)")
    ap.add_argument("--decl", type=float, default=DEFAULT.declaration_time, help="seconds to declare (TO-BE A)")
    ap.add_argument("--accuracy", type=float, default=DEFAULT.inference_accuracy, help="inference accuracy (TO-BE B)")
    ap.add_argument("--reps", type=int, default=8, help="replications (report uses 30)")
    ap.add_argument("--sessions", type=int, default=2000, help="sessions per replication (report uses 5000)")
    a = ap.parse_args()

    info = json.loads((HERE / "results" / "run_info.json").read_text())
    p = DEFAULT.with_(p_miss=info["calibrated_p_miss"], adoption=a.adoption,
                      declaration_time=a.decl, inference_accuracy=a.accuracy)
    t0 = time.time()
    df = ex.run_many([(p, s, a.sessions, POLICIES, {}) for s in range(1, a.reps + 1)])
    cols = {"early_skip_rate_pct": "Early skips %", "manual_search_rate_pct": "Manual search %",
            "ttfa_mean_s": "Time to 1st kept track (s)", "abandon_rate_pct": "Abandon %"}
    table = df.groupby("policy", sort=False)[list(cols)].mean().rename(columns=cols)
    print(f"\nSIMULATED  adoption={a.adoption}  declaration={a.decl}s  inference accuracy={a.accuracy}"
          f"  ({a.reps} reps x {a.sessions} sessions, {time.time() - t0:.1f}s)\n")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(table.to_string())
    best = table["Early skips %"].idxmin()
    print(f"\nFewest early skips: {best}\n")


if __name__ == "__main__":
    main()
