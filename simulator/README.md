# Listening-session simulator (INT3501, Group 3)

Discrete-event simulation of listening sessions on a music recommendation feed, used in Chapter 4 of the report. It compares the current process (AS-IS) with three alternatives:

- **TO-BE A**: the listener may declare the context with one tag.
- **TO-BE B**: the service infers the context from time of day and device.
- **TO-BE C**: the listener may declare two tags; the list mixes both.

All outputs are **simulated data** under the assumptions in `simlib/params.py`. They are not measurements of real listeners.

## 1. Setup

Requires Python 3.10 or newer.

```bash
cd simulator
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Run

| Command | What it does | Time |
|---|---|---|
| `.venv/bin/python run_all.py` | Full run: calibration, verification, AS-IS vs TO-BE A and B, sensitivity sweeps, figures | 5–15 min |
| `.venv/bin/python run_all.py --quick` | Smoke test with few replications; writes to `results_quick/` (not for the report) | about 30 s |
| `.venv/bin/python run_tobe_c.py` | Adds TO-BE C with the same seeds; run after `run_all.py` | about 30 s |
| `.venv/bin/python run_ablation.py` | Ablation: relaxes the assumptions one at a time and together (report Section 4.9); `--plot-only` redraws the figure | about 5 min |
| `.venv/bin/python demo.py` | Quick comparison of AS-IS, TO-BE A and B for a live demo | about 1 s |

Seeds are fixed, so every run gives the same numbers.

`demo.py` options:

```bash
.venv/bin/python demo.py --adoption 0.8 --decl 1.5   # most listeners declare, in 1.5 s
.venv/bin/python demo.py --accuracy 0.4              # inference is poor
.venv/bin/python demo.py --reps 30 --sessions 5000   # same size as the report
```

`demo_visuals/listener_view.html` is an interactive illustration of the three screens (AS-IS, TO-BE A, TO-BE B). Open it in a browser; nothing needs to be installed. It plays single example sessions and is not used for any number in the report.

## 3. Outputs

| Path | Content |
|---|---|
| `results/comparison_table.csv` | AS-IS vs TO-BE A vs TO-BE B, mean [95% CI] (report Table 4.3) |
| `results/comparison_summary.csv`, `comparison_paired_diff.csv` | Same in long form; paired differences against AS-IS and A against B |
| `results/tobe_c_*.csv` | TO-BE C: comparison table, paired differences, mis-declaration sweep, closed-form check |
| `results/ablation_lift.csv`, `ablation_scenarios.csv` | Ablation: gain against the fit lift, and the relaxed configurations (report Table 4.5) |
| `results/verification.csv`, `verification_recheck_60x8000.csv` | Simulation against closed-form values (report Section 4.5) |
| `results/sensitivity_*.csv`, `break_even.csv` | One-at-a-time sweeps and break-even points (report Table 4.4) |
| `results/replications_*.csv` | One row per policy and replication: the raw results |
| `results/calibration_trace.csv`, `parameters_used.csv`, `run_info.json`, `run_log.txt` | Calibration and run details |
| `results/figures/*.png` | Figures of the report; a full run also copies them to `../report/figures/sim/` |

## 4. Code

| File | Content |
|---|---|
| `simlib/params.py` | Every parameter, with its default value and source. Change assumptions here, then rerun. |
| `simlib/model.py` | The session model (SimPy) and the four policies |
| `simlib/experiments.py` | Calibration, main comparison, sensitivity sweeps, break-even search |
| `simlib/verification.py` | Closed-form checks |
| `simlib/stats.py` | 95% confidence intervals across replications and paired differences |
| `simlib/figures.py` | Charts |
| `run_all.py`, `run_tobe_c.py`, `run_ablation.py`, `demo.py` | Entry points (section 2) |

The model, its assumptions and the metrics are described in the report, Chapter 4 and Appendix B.
