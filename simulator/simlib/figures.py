"""All figures: 300 dpi, English labels, 'simulated' in every title."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiments import MIXES, SWEEPS
from .stats import ci95

COLORS = {"AS-IS": "#6b7280", "TO-BE A": "#2563eb", "TO-BE B": "#d97706"}
LABELS = {
    "early_skip_rate_pct": "Early-skip rate (%)",
    "ttfa_mean_s": "Time to first kept track, mean (s)",
    "ttfa_p90_s": "Time to first kept track, P90 (s)",
    "manual_search_rate_pct": "Manual-search rate (% sessions)",
    "abandon_rate_pct": "Abandon rate (% sessions)",
    "decl_overhead_s": "Declaration overhead (s/session)",
}
SWEEP_LABELS = {
    "adoption": "Adoption rate (TO-BE A)", "misdeclaration": "Mis-declaration rate (TO-BE A)",
    "declaration_time": "Declaration time (s, TO-BE A)", "profile_noise": "Profile noise share",
    "patience_k": "Patience K (skips in a row)", "context_mix": "Context mix",
    "inference_accuracy": "Inference accuracy (TO-BE B)",
    "targeting_precision": "Targeting precision", "noise_filter": "Noise removed by context filter",
    "p_hit": "P(keep | fits context)  [p_miss re-calibrated]",
}
FOOT = "Simulated data under stated assumptions; not real user data. 30 replications, 95% CI."


def _save(fig, path):
    fig.text(0.5, 0.005, FOOT, ha="center", fontsize=7, color="#555")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_verification(ver: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    rel_err = (ver.sim_mean - ver.closed_form) / ver.closed_form.abs()
    lo = (ver.ci95_low - ver.closed_form) / ver.closed_form.abs()
    hi = (ver.ci95_high - ver.closed_form) / ver.closed_form.abs()
    y = np.arange(len(ver))
    ax.errorbar(100 * rel_err, y, xerr=[100 * (rel_err - lo), 100 * (hi - rel_err)], fmt="o",
                color="#2563eb", ms=4, capsize=2)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, [f"{c} | {q}" for c, q in zip(ver.case, ver.quantity)], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("(simulation - closed form) / closed form  (%), with 95% CI")
    ax.set_title("Verification: simulated vs closed form (simulated)", fontsize=10)
    _save(fig, path)


def fig_comparison(summ: pd.DataFrame, path):
    ms = ["early_skip_rate_pct", "ttfa_mean_s", "manual_search_rate_pct", "abandon_rate_pct"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, m in zip(axes, ms):
        g = summ[summ.metric == m]
        x = np.arange(len(g))
        ax.bar(x, g["mean"], color=[COLORS[p] for p in g.policy],
               yerr=[g["mean"] - g.ci95_low, g.ci95_high - g["mean"]], capsize=4)
        ax.set_xticks(x, g.policy)
        ax.set_title(LABELS[m], fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("AS-IS vs TO-BE A vs TO-BE B at default parameters (simulated)", fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def fig_sensitivity(sens: pd.DataFrame, metric: str, path):
    names = list(SWEEPS)
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.8), sharey=False)
    for ax, name in zip(axes.flat, names):
        g = sens[sens.sweep == name]
        orders = sorted(g.value_order.unique())
        labels = [str(SWEEPS[name][o]) for o in orders]
        xs = np.arange(len(orders)) if name == "context_mix" else np.array([float(SWEEPS[name][o]) for o in orders])
        base = g[g.policy == "AS-IS"].set_index(["value_order", "seed"])[metric]
        for pol in ("TO-BE A", "TO-BE B"):
            d = (g[g.policy == pol].set_index(["value_order", "seed"])[metric] - base)
            st = [ci95(d.loc[o].values) for o in orders]
            m = np.array([s[0] for s in st]); lo = np.array([s[1] for s in st]); hi = np.array([s[2] for s in st])
            ax.plot(xs, m, "o-", color=COLORS[pol], label=f"{pol} - AS-IS", ms=3)
            ax.fill_between(xs, lo, hi, color=COLORS[pol], alpha=0.2)
        ax.axhline(0, color="k", lw=0.8)
        if name == "context_mix":
            ax.set_xticks(xs, labels, rotation=20, fontsize=7)
        ax.set_xlabel(SWEEP_LABELS[name], fontsize=8)
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"Sensitivity: paired difference vs AS-IS in {LABELS[metric]} "
                 "(simulated; below 0 = better than AS-IS)", fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def fig_heatmap(grid: pd.DataFrame, metric: str, path):
    a = grid[grid.policy == "TO-BE A"].set_index(["adoption", "inference_accuracy", "seed"])[metric]
    b = grid[grid.policy == "TO-BE B"].set_index(["adoption", "inference_accuracy", "seed"])[metric]
    d = (a - b).groupby(level=[0, 1]).mean().unstack("inference_accuracy")
    fig, ax = plt.subplots(figsize=(6.4, 5))
    lim = np.nanmax(np.abs(d.values))
    im = ax.imshow(d.values, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    ax.set_xticks(range(d.shape[1]), [f"{v:g}" for v in d.columns])
    ax.set_yticks(range(d.shape[0]), [f"{v:g}" for v in d.index])
    ax.set_xlabel("Inference accuracy of TO-BE B")
    ax.set_ylabel("Adoption rate of TO-BE A")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, f"{d.values[i, j]:+.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label=f"TO-BE A - TO-BE B, {LABELS[metric]}")
    ax.set_title(f"Where declaring beats inferring (blue = A better)\n{LABELS[metric]} (simulated)",
                 fontsize=10)
    _save(fig, path)


def fig_calibration(cal: pd.DataFrame, target: float, path):
    g = cal.groupby("p_hit").tail(1)
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot(g.p_hit, g.p_miss, "o-", color="#2563eb")
    for _, r in g.iterrows():
        ax.annotate(f"{r.asis_early_skip_pct:.2f}%", (r.p_hit, r.p_miss), fontsize=7,
                    textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("P(keep | track fits context) = p_hit")
    ax.set_ylabel("Calibrated P(keep | misfit) = p_miss")
    ax.set_title(f"Calibration: AS-IS early-skip rate held at {target:.2f}% (simulated)", fontsize=10)
    ax.grid(alpha=0.25)
    _save(fig, path)
