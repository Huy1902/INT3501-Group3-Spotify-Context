"""Regenerate every simulated table and figure.

    python run_all.py            # full run (~10-15 min on 12 cores)
    python run_all.py --quick    # smoke test with few replications (numbers NOT for the report)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from simlib import experiments as ex
from simlib import figures as fg
from simlib.model import METRICS
from simlib.params import DEFAULT, LAMERE_SKIP_BY_30S, PARAM_META, mean_skip_time
from simlib.stats import paired_diff, summarize
from simlib.verification import run_verification

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = RES / "figures"
REPORT_FIG = HERE.parent / "report" / "figures" / "sim"


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def main(quick: bool):
    global RES, FIG
    if quick:  # never overwrite the real results with smoke-test numbers
        RES, FIG = HERE / "results_quick", HERE / "results_quick" / "figures"
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    if quick:
        ex.EXP_SEEDS = range(1, 6)
        ex.CAL_SEEDS = range(1000, 1004)
        for k in ex.SWEEPS:
            ex.SWEEPS[k] = ex.SWEEPS[k][:2] + ex.SWEEPS[k][-1:]
    n_main, n_sens, n_ver = (800, 400, 800) if quick else (5000, 2000, 4000)
    target = 100 * LAMERE_SKIP_BY_30S

    # 1. calibration of the default model
    cal_log = []
    p, achieved = ex.calibrate_p_miss(DEFAULT, target_pct=target, log=cal_log)
    log(f"calibrated p_miss={p.p_miss:.4f} -> AS-IS early-skip {achieved:.2f}% (target {target:.2f}%)")

    # 2. verification against closed forms
    ver = run_verification(p, n_reps=len(ex.EXP_SEEDS), n_sessions=n_ver)
    ver.to_csv(RES / "verification.csv", index=False)
    log(f"verification: {ver.inside_ci.sum()}/{len(ver)} closed forms inside the 95% CI")

    # 3. main comparison (common random numbers, 30 replications)
    main_df = ex.main_comparison(p, n=n_main)
    main_df.to_csv(RES / "replications_main.csv", index=False)
    summ = summarize(main_df, METRICS)
    summ.to_csv(RES / "comparison_summary.csv", index=False)
    diff = paired_diff(main_df, METRICS)
    diff_ab = paired_diff(main_df[main_df.policy != "AS-IS"], METRICS, base="TO-BE B")
    pd.concat([diff, diff_ab]).to_csv(RES / "comparison_paired_diff.csv", index=False)
    wide = summ.assign(cell=lambda d: d.apply(
        lambda r: f"{r['mean']:.2f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}]", axis=1)
    ).pivot(index="metric", columns="policy", values="cell").reindex(METRICS)
    wide.to_csv(RES / "comparison_table.csv")
    log("main comparison done\n" + wide.to_string())

    # 4. sensitivity sweeps (+ re-calibration for the p_hit sweep) and break-even
    sens = ex.sensitivity(p, n=n_sens, cal_log=cal_log)
    sens.to_csv(RES / "replications_sensitivity.csv", index=False)
    s_sum = summarize(sens, METRICS, by=("sweep", "value", "policy"))
    s_sum.to_csv(RES / "sensitivity_summary.csv", index=False)
    s_diff = paired_diff(sens, METRICS, by=("sweep", "value"))
    s_diff.to_csv(RES / "sensitivity_paired_diff.csv", index=False)
    for name in ex.SWEEPS:
        s_diff[s_diff.sweep == name].to_csv(RES / f"sensitivity_{name}.csv", index=False)
    be = ex.break_even(sens)
    be.to_csv(RES / "break_even.csv", index=False)
    pd.DataFrame(cal_log).to_csv(RES / "calibration_trace.csv", index=False)
    log("sensitivity done")

    grid = ex.heatmap_grid(p, n=n_sens)
    grid.to_csv(RES / "replications_grid_adoption_x_inference.csv", index=False)
    log("grid done")

    # 5. parameters actually used
    pd.DataFrame([{"parameter": k, "value": json.dumps(v), "unit": PARAM_META.get(k, ("", "", ""))[0],
                   "source": PARAM_META.get(k, ("", "", ""))[1], "rationale": PARAM_META.get(k, ("", "", ""))[2]}
                  for k, v in asdict(p).items()]).to_csv(RES / "parameters_used.csv", index=False)
    (RES / "run_info.json").write_text(json.dumps({
        "quick": quick, "n_replications": len(ex.EXP_SEEDS), "sessions_main": n_main,
        "sessions_sensitivity": n_sens, "calibrated_p_miss": p.p_miss,
        "asis_early_skip_at_calibration_pct": achieved, "target_pct": target,
        "mean_skip_time_s": mean_skip_time(), "python": sys.version}, indent=2))

    # 6. figures
    fg.fig_verification(ver, FIG / "sim_verification.png")
    fg.fig_comparison(summ, FIG / "sim_comparison.png")
    for m in ("early_skip_rate_pct", "ttfa_mean_s", "manual_search_rate_pct"):
        fg.fig_sensitivity(sens, m, FIG / f"sim_sensitivity_{m}.png")
    fg.fig_heatmap(grid, "early_skip_rate_pct", FIG / "sim_heatmap_A_vs_B_early_skip.png")
    fg.fig_heatmap(grid, "ttfa_mean_s", FIG / "sim_heatmap_A_vs_B_ttfa.png")
    fg.fig_calibration(pd.DataFrame(cal_log), target, FIG / "sim_calibration_p_hit.png")
    if not quick:
        REPORT_FIG.mkdir(parents=True, exist_ok=True)
        for f in FIG.glob("*.png"):
            shutil.copy2(f, REPORT_FIG / f.name)
        log(f"figures copied to {REPORT_FIG}")
    log("all done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
