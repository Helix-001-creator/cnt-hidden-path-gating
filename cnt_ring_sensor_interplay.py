"""
cnt_ring_sensor_interplay.py - ring check + sensor vote, and the side-channel gap.   RSVERSION 1.0

Follows cnt_common_mode.py, which found that a contactless EM read of the device is caught only ~6% of the time by a 3-of-5
diverse sensor vote. Question: does the quantum-state ring's own disturbance check close that gap?

Answer built into the model: it closes the DIRECT-read vectors, but not a contactless read of the CLASSICAL control lines
(switch timing, clocks), which never touches the quantum state. That path leaks a little of the hidden path sequence per
second without disturbing the ring. The sequence comes from a pseudo-random generator with an L-bit seed, so an attacker
who leaks r bits/second needs T_s = L / r seconds of listening before they can predict it.

  Direct reads (drill/decap, laser probing, micro-probe): caught by the ring with p_ring = 1 - (1 - p_c)^N_b, OR by the sensor vote.
  Contactless EM read of control lines: ring never sees it; only the sensor vote (or an added EM-signature quarantine detector).
  Attacker success = (1 - p_detect) * max(0, 1 - T/E) * exp(-T/D),  T = T_s + t_use, theft at a random point of an E-hour
  refresh cycle, owner notices after Exp(mean D) hours (same S2 logic as cnt_key_lifecycle.py).

Configurations for the contactless channel:
  sensors only      : the 3-of-5 diverse vote
  + quarantine      : an extra EM near-field signature detector that pauses switching and authentication (state kept,
                      manual verification needed), assumed to catch 85% of contactless reads
  + quarantine + masking: the same, with design measures (balanced, randomised switch timing) that cut the leak rate by 100x
All parameters are placeholders.   Run: python3 cnt_ring_sensor_interplay.py
"""
import hashlib
import os
import json
import numpy as np
import cnt_common_mode as cm

RSVERSION = "1.0"
CONFIG = dict(E_hours=[24, 72], t_use_h=0.25, D_owner_h=4.0, p_c=0.1, N_b=100, seed_bits=[128, 256],
              leak_bits_per_s=[0.01, 0.1, 1.0, 10.0], suite="5 diverse, 3-of-5", quarantine_detect=0.85,
              masking_factor=100, target=0.01, common_mode_fp=cm.FINGERPRINT)
FINGERPRINT = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ring_sensor_interplay_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
RING_VECTORS = ["decap / drill", "laser fault probing", "micro-probe via hole"]
SIDE_VECTOR = "contactless EM read"


def success(p_detect, T_h, E, D):
    return (1 - p_detect) * max(0.0, 1 - T_h / E) * np.exp(-T_h / D)


def max_leak(p_detect, E, L_bits, D, target, t_use):
    """Highest leak rate (bits/s) for which attacker success stays <= target; inf if detection alone suffices."""
    if success(p_detect, t_use, E, D) <= target:
        return float("inf")
    lo, hi = t_use, E
    for _ in range(60):
        mid = (lo + hi) / 2
        if success(p_detect, mid, E, D) > target:
            lo = mid
        else:
            hi = mid
    return L_bits / ((hi - t_use) * 3600.0)


def run():
    c = CONFIG
    mods, k = cm.SUITES[c["suite"]]
    p_ring = 1 - (1 - c["p_c"]) ** c["N_b"]
    q = c["quarantine_detect"]
    out = {}
    E0, D, tu = 24, c["D_owner_h"], c["t_use_h"]
    print(f"cnt_ring_sensor_interplay v{RSVERSION}, fingerprint {FINGERPRINT}; sensors: {c['suite']}; ring catches a disturbed read with "
          f"{p_ring:.3%} (p_c={c['p_c']}, {c['N_b']} bounces)\n")

    print(f"A) Direct reads of the ring (attacker success, {E0} h refresh cycle, owner notices after ~{D:g} h, needs {tu * 60:.0f} min)")
    print(f"   {'extraction method':<22} | {'sensors only':>12} | {'ring only':>10} | {'ring + sensors':>14}")
    for v in RING_VECTORS:
        ps = cm.trip_prob(mods, k, cm.EXTRACTION[v])
        s_sens, s_ring, s_both = (success(p, tu, E0, D) for p in (ps, p_ring, 1 - (1 - ps) * (1 - p_ring)))
        print(f"   {v:<22} | {s_sens:>12.3%} | {s_ring:>10.4%} | {s_both:>14.5%}")
        out[f"direct_{v}"] = dict(sensors=s_sens, ring=s_ring, both=s_both)

    ps_em = cm.trip_prob(mods, k, cm.EXTRACTION[SIDE_VECTOR])
    cfgs = {"sensors only": (ps_em, 1.0), "+ quarantine": (1 - (1 - ps_em) * (1 - q), 1.0),
            "+ quarantine + masking": (1 - (1 - ps_em) * (1 - q), 1 / c["masking_factor"])}
    for L in c["seed_bits"]:
        print(f"\nB) Contactless EM read of the control lines, {L}-bit seed: attacker success, {E0} h cycle "
              f"(the ring cannot see this; sensor vote catches {ps_em:.1%})")
        print(f"   {'raw leak rate':>14} | " + " | ".join(f"{n:>24}" for n in cfgs))
        for r in c["leak_bits_per_s"]:
            row = []
            for name, (pd, scale) in cfgs.items():
                T = L / (r * scale) / 3600.0 + tu
                row.append(success(pd, T, E0, D))
            print(f"   {r:>10g} b/s | " + " | ".join(f"{x:>24.3%}" for x in row))
            out[f"side_L{L}_leak{r}"] = dict(zip(cfgs, row))

    print(f"\nC) Highest tolerable raw leak rate (bits/second) for attacker success <= {c['target']:.0%}")
    print(f"   {'seed bits':>9} {'cycle':>6} | " + " | ".join(f"{n:>24}" for n in cfgs))
    for L in c["seed_bits"]:
        for E in c["E_hours"]:
            row = []
            for name, (pd, scale) in cfgs.items():
                m = max_leak(pd, E, L, D, c["target"], tu)
                row.append(m / scale if np.isfinite(m) else float("inf"))
            fmt = lambda x: "no limit" if not np.isfinite(x) else (f"{x:.4f}" if x < 1 else f"{x:.2f}")
            print(f"   {L:>9} {f'{E}h':>6} | " + " | ".join(f"{fmt(x):>24}" for x in row))
            out[f"maxleak_L{L}_E{E}"] = dict(zip(cfgs, [None if not np.isfinite(x) else x for x in row]))
    json.dump(dict(version=RSVERSION, fingerprint=FINGERPRINT, config=c, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
