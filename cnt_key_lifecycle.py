"""
cnt_key_lifecycle.py - lifecycle model for the hidden path sequence (the twin-device secret).   KLVERSION 1.0

Design under test (user's proposal):
  * The path sequence shared by the device and its verifier-side twin EXPIRES: it only stays valid for E hours, then a
    manual two-party refresh (rotation + resynchronisation with fresh randomness) replaces it. A stolen old state is dead
    after the next refresh.
  * The state lives in a ring of nodes that bounce it between them. Interrupting the loop destroys the state and
    triggers a refresh (or a lockdown that needs manual verification).
Numbers carried in from the earlier studies (toy sims): a learned clone of an OPEN device needs about 210,022 chosen probes
at 16 modes to be accepted half the time (measured, cnt_quantum_gating.py); at other mode counts this uses the fitted
N^2.5 growth from cnt_quantum_attack.py (an extrapolation).

Scenarios (Monte Carlo, theft at a uniformly random point in the refresh cycle):
  S1  state leak + probing : the attacker has the sequence (e.g. leaked from the verifier side) but NOT the device, so they
                             must learn the device by probing it at its probe rate, then use the clone before expiry.
                             Optional owner detection of the leak (exponential delay) revokes early.
  S2  stolen device + state: the attacker holds the real device. An invasive extraction interrupts the bouncing loop with
                             probability p_det (state destroyed, attack fails); otherwise they can authenticate until
                             expiry or until the owner notices the theft (exponential delay) and forces a refresh.
Operational cost: scheduled refreshes, false tamper trips, downtime.

All parameters below are invented placeholders; change them in CONFIG.   Run: python3 cnt_key_lifecycle.py
"""
import hashlib
import os
import json
import numpy as np

KLVERSION = "1.0"
CONFIG = dict(expiry_hours=[1, 6, 24, 72, 168, 720], modes=[16, 32, 256, 1024], q16=210_022, growth=2.5,
              probe_rates=[1000, 100, 10, 1], t_use_h=0.25, owner_detect_mean_h=4.0, leak_detect_mean_h=24.0,
              p_det=[0.9, 0.5, 0.0], refresh_downtime_h=0.5, false_trips_per_year=2, n_mc=200_000, seed=20261203)
FINGERPRINT = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "key_lifecycle_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
HOURS_PER_YEAR = 8760.0


def q_needed(N):
    return CONFIG["q16"] * (N / 16) ** CONFIG["growth"]


def s1_success(E, N, rate, rng, detect=True):
    n = CONFIG["n_mc"]
    remaining = E - rng.uniform(0, E, n)                      # time left in the cycle when the state is stolen
    window = np.minimum(remaining, rng.exponential(CONFIG["leak_detect_mean_h"], n)) if detect else remaining
    t_learn = q_needed(N) / rate / 3600.0                      # hours of probing needed
    return float((window >= t_learn + CONFIG["t_use_h"]).mean())


def s2_success(E, p_det, rng):
    n = CONFIG["n_mc"]
    remaining = E - rng.uniform(0, E, n)
    window = np.minimum(remaining, rng.exponential(CONFIG["owner_detect_mean_h"], n))
    got_state = rng.random(n) >= p_det                        # extraction not caught by the bouncing-loop interlock
    return float((got_state & (window >= CONFIG["t_use_h"])).mean())


def run():
    c = CONFIG
    rng = np.random.default_rng(c["seed"])
    E_list, out = c["expiry_hours"], {}
    fmt_e = lambda e: f"{e}h" if e < 24 else f"{e // 24}d"
    print(f"cnt_key_lifecycle v{KLVERSION}, fingerprint {FINGERPRINT}; attack needs ~{c['q16']:,} probes at 16 modes "
          f"(N^{c['growth']} scaling beyond: extrapolated)\n")

    print("A) Design rule: the highest probe rate (probes/second) the device may allow so that learning a clone takes longer")
    print("   than the expiry, i.e. a leaked sequence can never be used (rate cap <= probes needed / expiry):")
    print(f"   {'modes':>6} | " + "  ".join(f"{fmt_e(e):>9}" for e in E_list))
    for N in c["modes"]:
        row = [q_needed(N) / (e * 3600) for e in E_list]
        print(f"   {N:>6} | " + "  ".join(f"{r:>9,.1f}" if r < 1000 else f"{r:>9,.0f}" for r in row)
              + ("   (measured at 16)" if N == 16 else "   (extrapolated)"))
        out[f"rate_cap_N{N}"] = dict(zip(map(str, E_list), row))

    print("\nB) S1, leaked sequence + probing: chance the attacker finishes learning and uses the clone before expiry")
    print("   (owner notices a leak after ~24 h on average; theft at a random point in the cycle)")
    for N in (16, 256):
        print(f"   {N} modes")
        print(f"     {'probe rate/s':>12} | " + "  ".join(f"{fmt_e(e):>7}" for e in E_list))
        for r in c["probe_rates"]:
            row = [s1_success(e, N, r, rng) for e in E_list]
            print(f"     {r:>12,} | " + "  ".join(f"{p:>7.1%}" for p in row))
            out[f"s1_N{N}_rate{r}"] = dict(zip(map(str, E_list), row))

    print("\nC) S2, stolen device + state: chance the attacker authenticates successfully before the window closes")
    print(f"   (owner notices the theft after ~{c['owner_detect_mean_h']:.0f} h on average; attacker needs {c['t_use_h'] * 60:.0f} min)")
    print(f"     {'loop catches extraction':>24} | " + "  ".join(f"{fmt_e(e):>7}" for e in E_list))
    for pd in c["p_det"]:
        row = [s2_success(e, pd, rng) for e in E_list]
        print(f"     {pd:>24.0%} | " + "  ".join(f"{p:>7.1%}" for p in row))
        out[f"s2_pdet{pd}"] = dict(zip(map(str, E_list), row))

    print(f"\nD) Operational burden ({c['refresh_downtime_h']} h manual refresh each; {c['false_trips_per_year']} false tamper trips a year, each forcing a refresh)")
    print(f"     {'expiry':>8} | {'refreshes/month':>15} | {'downtime h/year':>15} | {'availability':>12}")
    for e in E_list:
        n_ref = HOURS_PER_YEAR / e + c["false_trips_per_year"]
        down = n_ref * c["refresh_downtime_h"]
        print(f"     {fmt_e(e):>8} | {n_ref / 12:>15,.1f} | {down:>15,.0f} | {1 - down / HOURS_PER_YEAR:>12.2%}")
        out[f"burden_{e}h"] = dict(refreshes_per_month=n_ref / 12, downtime_h_per_year=down, availability=1 - down / HOURS_PER_YEAR)
    json.dump(dict(version=KLVERSION, fingerprint=FINGERPRINT, config=c, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
