"""TO-BE C (listener declares a mix of two tags) in the Chapter 4 model.

Runs separately from run_all.py so the published AS-IS / TO-BE A / TO-BE B results,
figures and verification table are untouched. Uses the calibrated p_miss of the
committed run and the same 30 seeds (common random numbers), so AS-IS / A / B
reproduce results/comparison_table.csv exactly.

    .venv/bin/python run_tobe_c.py

Outputs: results/tobe_c_comparison_table.csv, results/tobe_c_paired_diff.csv,
         results/tobe_c_misdeclaration.csv, results/tobe_c_verification.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from simlib import experiments as ex
from simlib.model import (METRICS, POLICIES_WITH_C, analytic_first_track_accept, draw_randoms,
                          simulate)
from simlib.params import DEFAULT
from simlib.stats import ci95, paired_diff, summarize

RES = Path(__file__).resolve().parent / "results"
p_miss = json.loads((RES / "run_info.json").read_text())["calibrated_p_miss"]
p = DEFAULT.with_(p_miss=p_miss)

# 1. main comparison, all four policies, same seeds as the report
main = ex.run_many([(p, s, 5000, POLICIES_WITH_C, {}) for s in ex.EXP_SEEDS])
summ = summarize(main, METRICS)
wide = summ.assign(cell=lambda d: d.apply(
    lambda r: f"{r['mean']:.2f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}]", axis=1)
).pivot(index="metric", columns="policy", values="cell").reindex(METRICS)
wide.to_csv(RES / "tobe_c_comparison_table.csv")
old = pd.read_csv(RES / "comparison_table.csv", index_col=0)
same = all(wide.loc[m, c] == old.loc[m, c] for m in METRICS for c in old.columns)
print("AS-IS / A / B identical to the published table:", same)
print(wide.to_string())

diff = pd.concat([paired_diff(main, METRICS),
                  paired_diff(main[main.policy.isin(["TO-BE A", "TO-BE C"])], METRICS, base="TO-BE A")])
diff.to_csv(RES / "tobe_c_paired_diff.csv", index=False)
print(diff[diff.policy == "TO-BE C"].to_string())

# 2. does a second tag protect against a wrong main tag? sweep mis-declaration, A vs C
rows = []
for m in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    q = p.with_(misdeclaration=m)
    rows.append(ex.run_many([(q, s, 2000, ("AS-IS", "TO-BE A", "TO-BE C"), {"misdeclaration": m})
                             for s in ex.EXP_SEEDS]))
sweep = pd.concat(rows)
sw = sweep.groupby(["misdeclaration", "policy"])[["early_skip_rate_pct", "manual_search_rate_pct",
                                                  "ttfa_mean_s"]].mean().unstack("policy").round(2)
sw.to_csv(RES / "tobe_c_misdeclaration.csv")
print(sw.to_string())

# 3. closed-form check of P(first track kept) for TO-BE C
v = [simulate(p, "TO-BE C", draw_randoms(9_000 + s, 4000, p.session_len_max))["first_kept"].mean()
     for s in range(30)]
m, lo, hi = ci95(v)
cf = analytic_first_track_accept(p, "TO-BE C")
pd.DataFrame([{"case": "TO-BE C, default params", "quantity": "P(first track kept)",
               "closed_form": cf, "sim_mean": m, "ci95_low": lo, "ci95_high": hi,
               "inside_ci": bool(lo <= cf <= hi)}]).to_csv(RES / "tobe_c_verification.csv", index=False)
print(f"closed form {cf:.4f} vs simulation {m:.4f} [{lo:.4f}, {hi:.4f}] inside={lo <= cf <= hi}")
