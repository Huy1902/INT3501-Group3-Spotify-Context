"""Discrete-event model of one listening session (SimPy), following the BPMN:

  need arises (hidden context) -> open app -> [TO-BE A: declare context]
  -> recommender serves tracks -> listener keeps (>=30 s) or early-skips each track
  -> after K early skips in a row: abandon (share) or manual search (time cost)
  -> search succeeds: listener continues with self-picked tracks; fails: session ends
  -> session ends after L tracks started (L ~ U{10..20}, Brost et al. 2019).

Common random numbers: all random draws for a replication are generated once by
`draw_randoms` and reused by every policy, so policy differences are paired.
"""
from __future__ import annotations

import math

import numpy as np
import simpy

from .params import (CONTEXTS, SKIP_TIME_BINS, SKIP_TIME_PROBS, Params)

POLICIES = ("AS-IS", "TO-BE A", "TO-BE B")
POLICIES_WITH_C = POLICIES + ("TO-BE C",)  # TO-BE C: declare a mix of two tags
NC = len(CONTEXTS)


def draw_randoms(seed: int, n: int, slots: int) -> dict:
    """All uniforms / exponentials for one replication (policy-independent)."""
    rng = np.random.default_rng(np.random.SeedSequence([20261117, seed]))
    u = lambda *shape: rng.random(shape)
    return dict(
        n=n, slots=slots,
        ctx=u(n), length=u(n), open_e=rng.standard_exponential(n),
        adopt=u(n), misd=u(n), misd_pick=u(n), infer=u(n), infer_pick=u(n),
        noise=u(n, slots), prec=u(n, slots), tag=u(n, slots), accept=u(n, slots),
        skip_bin=u(n, slots), skip_pos=u(n, slots),
        abandon=u(n, slots), search=u(n, slots), search_e=rng.standard_exponential((n, slots)),
        # TO-BE C draws, appended last so that every draw above is unchanged
        mix_pick=u(n), mix_slot=u(n, slots),
    )


def _pick_from_mix(u: np.ndarray, mix) -> np.ndarray:
    cum = np.cumsum(np.asarray(mix, float))
    cum[-1] = 1.0 + 1e-12
    return np.searchsorted(cum, u, side="right")


def _wrong_context(true_ctx: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Uniform choice among the NC-1 contexts that are not the true one."""
    k = np.minimum((u * (NC - 1)).astype(int), NC - 2)
    return np.where(k >= true_ctx, k + 1, k)


def _skip_times(r: dict) -> np.ndarray:
    probs = np.cumsum(SKIP_TIME_PROBS)
    b = np.minimum(np.searchsorted(probs, r["skip_bin"], side="right"), len(SKIP_TIME_BINS) - 1)
    lo = np.array([a for a, _ in SKIP_TIME_BINS])[b]
    hi = np.array([c for _, c in SKIP_TIME_BINS])[b]
    return lo + (hi - lo) * r["skip_pos"]


def policy_setup(p: Params, policy: str, r: dict, ctx: np.ndarray):
    """Return (target context per session or -1, declaration time per session)."""
    n = r["n"]
    target = np.full(n, -1)
    decl = np.zeros(n)
    if policy == "TO-BE A":
        adopt = r["adopt"] < p.adoption
        declared = np.where(r["misd"] < p.misdeclaration, _wrong_context(ctx, r["misd_pick"]), ctx)
        target = np.where(adopt, declared, -1)
        decl = np.where(adopt, p.declaration_time, 0.0)
    elif policy == "TO-BE B":
        target = np.where(r["infer"] < p.inference_accuracy, ctx, _wrong_context(ctx, r["infer_pick"]))
    elif policy == "TO-BE C":   # same as A, plus a second tag; target2 is set in accept_matrix
        adopt = r["adopt"] < p.adoption
        declared = np.where(r["misd"] < p.misdeclaration, _wrong_context(ctx, r["misd_pick"]), ctx)
        target = np.where(adopt, declared, -1)
        decl = np.where(adopt, p.declaration_time_mix, 0.0)
    elif policy not in ("AS-IS", "CONST"):
        raise ValueError(policy)
    return target, decl


def accept_matrix(p: Params, policy: str, r: dict, ctx: np.ndarray, target: np.ndarray,
                  const_p: float | None = None) -> np.ndarray:
    """P(track in slot j is kept >=30 s) for feed tracks (not self-picked)."""
    if policy == "CONST":
        return np.full((r["n"], r["slots"]), const_p)
    targeted = (target >= 0)[:, None]
    eff_noise = np.where(targeted, p.profile_noise * (1 - p.noise_filter), p.profile_noise)
    is_noise = r["noise"] < eff_noise
    profile_tag = _pick_from_mix(r["tag"], p.context_mix)
    use_target = targeted & (r["prec"] < p.targeting_precision)
    tgt = np.broadcast_to(target[:, None], r["noise"].shape)
    if policy == "TO-BE C":     # second tag: uniform among the other contexts; used for a share of slots
        second = _wrong_context(target.clip(0), r["mix_pick"])
        tgt = np.where(r["mix_slot"] < p.mix_main_weight, target[:, None], second[:, None])
    tag = np.where(use_target, tgt, profile_tag)
    fits = (~is_noise) & (tag == ctx[:, None])
    return np.where(fits, p.p_hit, p.p_miss)


def simulate(p: Params, policy: str, r: dict, const_p: float | None = None,
             patience: int | None = None, fixed_len: int | None = None,
             open_time: bool = True) -> dict:
    """Run all sessions of one replication for one policy. Returns per-session arrays."""
    n, slots = r["n"], r["slots"]
    ctx = _pick_from_mix(r["ctx"], p.context_mix)
    if fixed_len is None:
        span = p.session_len_max - p.session_len_min + 1
        length = p.session_len_min + np.minimum((r["length"] * span).astype(int), span - 1)
    else:
        length = np.full(n, fixed_len)
    assert length.max() <= slots
    target, decl = policy_setup(p, policy, r, ctx)
    acc_p = accept_matrix(p, policy, r, ctx, target, const_p)
    accepted = r["accept"] < acc_p
    accepted_self = r["accept"] < p.p_self
    skip_t = _skip_times(r)
    search_t = p.search_time_mean * r["search_e"]
    open_t = p.open_time_mean * r["open_e"] if open_time else np.zeros(n)
    K = p.patience_k if patience is None else patience

    out = {k: np.zeros(n) for k in ("started", "early_skips", "searches", "breaks",
                                    "skips_before", "break_before")}
    out["ttfa"] = np.full(n, np.nan)
    out["first_kept"] = accepted[:, 0].astype(float)
    out["decl"] = decl
    out["ctx"] = ctx
    out["target"] = target

    env = simpy.Environment()

    def session(i):
        t0 = env.now
        yield env.timeout(open_t[i])
        if decl[i] > 0:
            yield env.timeout(decl[i])
        self_mode, consec = False, 0
        started = skips = searches = breaks = skips_before = 0
        first, break_before = math.nan, False
        for j in range(length[i]):
            started += 1
            kept = accepted_self[i, j] if self_mode else accepted[i, j]
            if kept:
                consec = 0
                if math.isnan(first):
                    first = env.now - t0           # start of first kept track
                yield env.timeout(p.accepted_listen_s)
                continue
            skips += 1
            consec += 1
            if math.isnan(first) and breaks == 0:
                skips_before += 1
            yield env.timeout(skip_t[i, j])
            if consec >= K:                         # patience exhausted: leave the feed
                if math.isnan(first) and breaks == 0:
                    break_before = True
                breaks += 1
                consec = 0
                if r["abandon"][i, j] < p.abandon_share:
                    break                           # close the app
                searches += 1
                yield env.timeout(search_t[i, j])
                if r["search"][i, j] >= p.search_success:
                    break                           # search found nothing
                self_mode = True
        o = out
        o["started"][i], o["early_skips"][i], o["searches"][i] = started, skips, searches
        o["breaks"][i], o["skips_before"][i], o["break_before"][i] = breaks, skips_before, break_before
        o["ttfa"][i] = first

    for i in range(n):
        env.process(session(i))
    env.run()
    return out


def metrics(o: dict) -> dict:
    """Replication-level metrics (units in the key names / README)."""
    ttfa = o["ttfa"][~np.isnan(o["ttfa"])]
    return {
        "early_skip_rate_pct": 100 * o["early_skips"].sum() / o["started"].sum(),
        "ttfa_mean_s": float(ttfa.mean()) if ttfa.size else np.nan,
        "ttfa_p90_s": float(np.percentile(ttfa, 90)) if ttfa.size else np.nan,
        "manual_search_rate_pct": 100 * float(np.mean(o["searches"] >= 1)),
        "abandon_rate_pct": 100 * float(np.mean(np.isnan(o["ttfa"]))),
        "decl_overhead_s": float(o["decl"].mean()),
    }


METRICS = ("early_skip_rate_pct", "ttfa_mean_s", "ttfa_p90_s",
           "manual_search_rate_pct", "abandon_rate_pct", "decl_overhead_s")


def run_replication(p: Params, seed: int, n_sessions: int, policies=POLICIES) -> list[dict]:
    """One replication, all policies on the same random numbers (CRN)."""
    r = draw_randoms(seed, n_sessions, p.session_len_max)
    return [{"policy": pol, "seed": seed, **metrics(simulate(p, pol, r))} for pol in policies]


# ---------- closed forms used for verification ---------------------------------

def analytic_first_track_accept(p: Params, policy: str) -> float:
    """P(first feed track is kept), averaged over contexts and policy branches."""
    mix = np.asarray(p.context_mix, float)
    phi = p.targeting_precision

    def acc(c, t):
        if t < 0:
            noise, pfit = p.profile_noise, mix[c]
        else:
            noise = p.profile_noise * (1 - p.noise_filter)
            pfit = phi * (t == c) + (1 - phi) * mix[c]
        return noise * p.p_miss + (1 - noise) * (pfit * p.p_hit + (1 - pfit) * p.p_miss)

    def acc_wrong(c):  # target uniform over the other contexts
        return np.mean([acc(c, t) for t in range(NC) if t != c])

    total = 0.0
    for c in range(NC):
        if policy == "AS-IS":
            v = acc(c, -1)
        elif policy == "TO-BE A":
            v = (1 - p.adoption) * acc(c, -1) + p.adoption * (
                (1 - p.misdeclaration) * acc(c, c) + p.misdeclaration * acc_wrong(c))
        elif policy == "TO-BE B":
            v = p.inference_accuracy * acc(c, c) + (1 - p.inference_accuracy) * acc_wrong(c)
        elif policy == "TO-BE C":
            w = p.mix_main_weight

            def acc_mix(c, t):  # main tag t, second tag uniform over the others
                return np.mean([w * acc(c, t) + (1 - w) * acc(c, t2) for t2 in range(NC) if t2 != t])
            wrong = np.mean([acc_mix(c, t) for t in range(NC) if t != c])
            v = (1 - p.adoption) * acc(c, -1) + p.adoption * (
                (1 - p.misdeclaration) * acc_mix(c, c) + p.misdeclaration * wrong)
        else:
            raise ValueError(policy)
        total += mix[c] * v
    return float(total)
