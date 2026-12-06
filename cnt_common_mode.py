"""
cnt_common_mode.py - common-mode resistance of the tamper sensor suite.   CMVERSION 1.0

Follows cnt_tamper_interlock.py, which found that false trips and denial of service are set by common-mode events that
fool every sensor at once. Here the sensors have physical modalities, events couple to modalities unevenly, and a suite
is judged on three things:
  * false trips per year from natural events (plus independent coincidences),
  * detection of different real extraction methods (the WORST vector is what a careful thief picks),
  * how many modalities an attacker must drive at the same time to force a trip (denial-of-service cost).

Model (placeholders, change in CONFIG):
  Modalities : thermal, EM, mechanical, optical, power, radiation.
  Coupling   : an event (or an extraction method) couples to each modality with a probability c; a coupled sensor trips with
               probability p_sens, an uncoupled one with a tiny background probability eps.
  Diverse suite : one sensor per listed modality, independent given the event; trips counted k-of-n.
  Homogeneous suite : n sensors of ONE modality: the event couples to that modality as a whole (all or none), then each
               sensor trips independently.
Run: python3 cnt_common_mode.py
"""
import hashlib
import os
import itertools
import json
import numpy as np

CMVERSION = "1.0"
MODS = ["thermal", "EM", "mechanical", "optical", "power", "radiation"]
EVENTS = {   # coupling probability of each event class to each modality (rows follow MODS), natural events per year
    "thermal shock":   ([0.95, 0.02, 0.20, 0.05, 0.10, 0.00], 0.5),
    "EMI burst":       ([0.05, 0.95, 0.05, 0.05, 0.60, 0.02], 1.0),
    "vibration/shock": ([0.02, 0.05, 0.95, 0.20, 0.05, 0.00], 2.0),
    "light/laser":     ([0.30, 0.02, 0.00, 0.95, 0.05, 0.02], 0.2),
    "power glitch":    ([0.02, 0.30, 0.00, 0.05, 0.95, 0.00], 3.0),
    "radiation burst": ([0.00, 0.30, 0.00, 0.20, 0.30, 0.90], 0.05),
}
EXTRACTION = {   # how strongly each extraction method disturbs each modality
    "decap / drill":         [0.80, 0.50, 0.95, 0.90, 0.40, 0.00],
    "laser fault probing":   [0.40, 0.30, 0.10, 0.95, 0.30, 0.00],
    "contactless EM read":   [0.05, 0.90, 0.05, 0.05, 0.50, 0.00],
    "micro-probe via hole":  [0.30, 0.40, 0.90, 0.70, 0.50, 0.00],
}
SUITES = {   # name -> (modalities, k required)
    "5 mechanical, 3-of-5 (homogeneous)": (["mechanical"] * 5, 3),
    "5 diverse, 2-of-5": (["thermal", "EM", "mechanical", "optical", "power"], 2),
    "5 diverse, 3-of-5": (["thermal", "EM", "mechanical", "optical", "power"], 3),
    "6 diverse, 3-of-6": (MODS, 3),
    "6 diverse, 4-of-6": (MODS, 4),
}
CONFIG = dict(mods=MODS, events=EVENTS, extraction=EXTRACTION, suites={k: [v[0], v[1]] for k, v in SUITES.items()},
              p_sens=0.95, eps=0.001, f1_per_year=2.0, coincidence_h=1.0, attacker_modalities=[1, 2, 3])
FINGERPRINT = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "common_mode_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
H_YEAR = 8760.0


def at_least(probs, k):
    """P(at least k of independent Bernoulli(probs))."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for p in probs:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return float(dist[k:].sum())


def trip_prob(mods, k, coupling):
    c = CONFIG
    cm = dict(zip(MODS, coupling))
    if len(set(mods)) == 1:                                   # homogeneous: all-or-none coupling to the one modality
        n = len(mods)
        hit = at_least([c["p_sens"]] * n, k)
        miss = at_least([c["eps"]] * n, k)
        return cm[mods[0]] * hit + (1 - cm[mods[0]]) * miss
    return at_least([cm[m] * c["p_sens"] + (1 - cm[m]) * c["eps"] for m in mods], k)


def independent_false_per_year(n, k):
    from math import comb
    f_win = CONFIG["f1_per_year"] * CONFIG["coincidence_h"] / H_YEAR
    return comb(n, k) * CONFIG["f1_per_year"] * f_win ** (k - 1)


def combine(rows):
    return [1 - np.prod([1 - r[i] for r in rows]) for i in range(len(MODS))]


def run():
    c = CONFIG
    out = {}
    print(f"cnt_common_mode v{CMVERSION}, fingerprint {FINGERPRINT}; coupled sensor trips {c['p_sens']:.0%}, "
          f"natural events/year: " + ", ".join(f"{e} {v[1]:g}" for e, v in EVENTS.items()) + "\n")
    print(f"  {'suite':<36} | {'false trips/yr':>14} | {'extraction caught: worst vector':>31} | {'mean':>6} | "
          f"{'forced trip by attacker driving 1 / 2 / 3 modalities':>52}")
    for name, (mods, k) in SUITES.items():
        false = sum(rate * trip_prob(mods, k, cp) for cp, rate in EVENTS.values()) + independent_false_per_year(len(mods), k)
        det = {v: trip_prob(mods, k, cp) for v, cp in EXTRACTION.items()}
        worst = min(det, key=det.get)
        dos = []
        for m_a in c["attacker_modalities"]:
            best = max(trip_prob(mods, k, combine([EVENTS[list(EVENTS)[i]][0] for i in sub]))
                       for sub in itertools.combinations(range(len(EVENTS)), m_a))
            dos.append(best)
        print(f"  {name:<36} | {false:>14.3f} | {det[worst]:>14.1%} ({worst:<17}) | {np.mean(list(det.values())):>6.1%} | "
              + " / ".join(f"{d:>6.1%}" for d in dos))
        out[name] = dict(false_trips_per_year=false, detect=det, dos_by_modalities=dos)
    json.dump(dict(version=CMVERSION, fingerprint=FINGERPRINT, config=c, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
