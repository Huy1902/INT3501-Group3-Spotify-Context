"""Model parameters for the simulated listening-session study.

Every parameter carries a unit and a source tag:
  LITERATURE  -> value read from a cited source
  ASSUMPTION  -> value chosen by the modeller, with a rationale; these are swept
  CALIBRATED  -> solved by the code so that the AS-IS baseline matches a LITERATURE target

This file is the single authority for parameter values. README.md copies the table.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

CONTEXTS = ("Focus", "Workout", "Commute", "Chill")

# --- Literature values (read from source, see README "Sources") -----------------
# Lamere, P. (2014). "The Skip". Music Machinery blog, 2 May 2014. Spotify plays,
# "several billions of plays". Cumulative share of ALL plays skipped by time t:
LAMERE_SKIP_BY_5S = 0.2414
LAMERE_SKIP_BY_10S = 0.2897
LAMERE_SKIP_BY_30S = 0.3505  # calibration target for the AS-IS early-skip rate
# Brost, Mehrotra & Jehan (2019), WWW'19, arXiv:1901.09851, Sec. 4.1:
# "160 million sessions with lengths varying between 10 to 20 interactions".
BROST_SESSION_LEN_MIN = 10
BROST_SESSION_LEN_MAX = 20

# Conditional distribution of the moment of an early skip (seconds), derived
# from the Lamere cumulative shares: piecewise uniform on [0,5), [5,10), [10,30).
SKIP_TIME_BINS = ((0.0, 5.0), (5.0, 10.0), (10.0, 30.0))
SKIP_TIME_PROBS = (
    LAMERE_SKIP_BY_5S / LAMERE_SKIP_BY_30S,
    (LAMERE_SKIP_BY_10S - LAMERE_SKIP_BY_5S) / LAMERE_SKIP_BY_30S,
    (LAMERE_SKIP_BY_30S - LAMERE_SKIP_BY_10S) / LAMERE_SKIP_BY_30S,
)
EARLY_SKIP_THRESHOLD_S = 30.0


def mean_skip_time() -> float:
    """E[seconds listened before an early skip] under the piecewise-uniform law."""
    return sum(p * (a + b) / 2 for p, (a, b) in zip(SKIP_TIME_PROBS, SKIP_TIME_BINS))


@dataclass(frozen=True)
class Params:
    # Listener and context
    context_mix: tuple = (0.30, 0.15, 0.25, 0.30)   # share of sessions per hidden context
    p_hit: float = 0.85          # P(listen >=30 s | track fits the current context)
    p_miss: float = 0.58         # P(listen >=30 s | track does not fit); CALIBRATED at run time
    p_self: float = 0.80         # P(listen >=30 s | track the listener picked via search)
    patience_k: int = 3          # consecutive early skips before leaving the feed
    abandon_share: float = 0.30  # share of patience breaks that end in abandoning (else search)
    search_success: float = 0.85 # P(manual search yields a track to play)
    search_time_mean: float = 30.0  # s, mean time spent in manual search (exponential)
    open_time_mean: float = 10.0    # s, app open + scanning Home before first play (exponential)
    session_len_min: int = BROST_SESSION_LEN_MIN
    session_len_max: int = BROST_SESSION_LEN_MAX
    accepted_listen_s: float = 180.0  # s, time advanced after an accepted track (does not enter metrics)

    # Recommender
    profile_noise: float = 0.10   # share of feed slots polluted by off-profile history (shared account, accidental plays)
    targeting_precision: float = 0.80  # share of a context-targeted list that truly belongs to the target context
    noise_filter: float = 0.50    # share of profile noise removed when the list is context-targeted

    # TO-BE A: listener declares context
    adoption: float = 0.40        # share of sessions in which the listener declares a context
    misdeclaration: float = 0.10  # P(declared context != true context | declares)
    declaration_time: float = 4.0 # s per declaring session

    # TO-BE C: listener declares a mix of two tags (main + second)
    mix_main_weight: float = 0.60   # share of a mixed-target list drawn from the main tag
    declaration_time_mix: float = 6.0  # s per declaring session (two taps)

    # TO-BE B: context inferred from time of day / device
    inference_accuracy: float = 0.60  # P(inferred context == true context); 0.25 = chance with 4 contexts

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


# Metadata for the README assumptions table and results/assumptions.csv
PARAM_META = {
    "context_mix": ("share", "ASSUMPTION", "Plausible everyday mix of Focus/Workout/Commute/Chill; swept (uniform to single-dominant)."),
    "p_hit": ("probability", "ASSUMPTION", "Fit-to-context drives acceptance; the size of this lift over p_miss is THE benefit of knowing context, so it is swept (with p_miss re-calibrated)."),
    "p_miss": ("probability", "CALIBRATED", "Solved by bisection so that AS-IS early-skip rate = 35.05% (Lamere 2014)."),
    "p_self": ("probability", "ASSUMPTION", "Self-chosen tracks are kept more often than recommended ones; not swept."),
    "patience_k": ("tracks", "ASSUMPTION", "Small number of consecutive skips before leaving the feed; swept 1-6."),
    "abandon_share": ("share", "ASSUMPTION", "Some impatient listeners close the app rather than search."),
    "search_success": ("probability", "ASSUMPTION", "Most searches find something to play."),
    "search_time_mean": ("s", "ASSUMPTION", "Typing + scanning results; exponential distribution."),
    "open_time_mean": ("s", "ASSUMPTION", "Opening the app and scanning Home; exponential distribution."),
    "session_len_min": ("tracks", "LITERATURE", "Brost et al. 2019, Sec. 4.1: sessions of 10 to 20 interactions."),
    "session_len_max": ("tracks", "LITERATURE", "Brost et al. 2019, Sec. 4.1 (cap of 20 is a dataset privacy cut-off). Uniform shape is an ASSUMPTION."),
    "skip_time_law": ("s", "LITERATURE", "Lamere 2014: 24.14% / 28.97% / 35.05% of plays skipped by 5 / 10 / 30 s -> piecewise-uniform skip moment."),
    "accepted_listen_s": ("s", "ASSUMPTION", "Time-keeping only; no metric depends on it."),
    "profile_noise": ("share", "ASSUMPTION", "Shared accounts / accidental plays pollute the long-term profile; swept 0-0.4."),
    "targeting_precision": ("share", "ASSUMPTION", "A context-targeted list is not perfectly on-context; swept 0.5-0.95."),
    "noise_filter": ("share", "ASSUMPTION", "Filtering by context removes part of the off-profile noise; swept 0-1."),
    "adoption": ("share", "ASSUMPTION", "Unknown real uptake of an extra tap; swept 0-1."),
    "misdeclaration": ("probability", "ASSUMPTION", "Listeners sometimes pick the wrong tag; swept 0-0.6."),
    "declaration_time": ("s", "ASSUMPTION", "One or two taps; swept 0-30."),
    "mix_main_weight": ("share", "ASSUMPTION", "TO-BE C: weight of the main tag in a two-tag mix; the second tag gets the rest."),
    "declaration_time_mix": ("s", "ASSUMPTION", "TO-BE C: two taps instead of one (1.5 x declaration_time)."),
    "inference_accuracy": ("probability", "ASSUMPTION", "Time/device signals are imperfect; 0.25 = chance level; swept 0.25-1."),
}

DEFAULT = Params()
