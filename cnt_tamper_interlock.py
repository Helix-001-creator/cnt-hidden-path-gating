"""
cnt_tamper_interlock.py - tamper interlock, theft detection and denial-of-service model.   TIVERSION 1.0

Follows cnt_key_lifecycle.py (same S2 scenario: the attacker holds the real device AND its stored sequence state).
Design elements modelled (all parameters are placeholders to be replaced by real figures later):

 A) Extraction catch. The sequence state circulates in a ring of nodes. Each bounce, the receiving node checks the state's
    integrity and notices a disturbance with probability p_c. An extraction attempt that keeps the loop disturbed for N_b
    bounces is caught with probability  p_att = 1 - (1 - p_c)^N_b.  (If the stored state is classical and can be read
    non-invasively between bounces, N_b is effectively 1; a quantum-state ring makes N_b large by no-cloning. Which one is
    used matters more than anything else in this section.)
 B) Stolen device + state: the thief succeeds if extraction is not caught AND the device is still accepted for at least the
    t_use hours the attacker needs, i.e. neither the refresh deadline (E hours, thief arrives at a random point in the
    cycle) nor detection (exponential delay with mean D) cuts the window first:
        success = (1 - p_att) * (1 - t_use / E) * exp(-t_use / D)
    D can be hours (owner notices), or seconds-to-minutes if removing, moving or unpowering the device itself interrupts
    the ring (a dead-man loop).
 C) Sensor voting. Tamper sensors each catch a real extraction with probability p_s and raise independent false alarms f1
    per year; a trip needs k of n sensors to agree within a coincidence window. Events that fool ALL sensors at once
    (common-mode: temperature shock, EMI) are modelled separately because voting cannot help against them.
 D) Denial of service. An attacker (or the environment) induces trips at x per day. Policies:
        P1 always force a manual refresh after a trip            (downtime d1 per trip)
        P2 graded: a second trip within 24 h locks the system down until manual verification  (downtime d2)
    Availability is simulated over 365 days.

Run: python3 cnt_tamper_interlock.py
"""
import hashlib
import os
import json
import numpy as np

TIVERSION = "1.0"
CONFIG = dict(E_hours=24.0, t_use_h=0.25, p_c=[0.01, 0.05, 0.1, 0.3], N_b=[1, 10, 100, 1000],
              p_att=[0.9, 0.99, 0.999, 0.9999], D_hours=[4.0, 1.0, 0.25, 5 / 60, 1 / 60],
              p_s=0.9, f1_per_year=2.0, coincidence_h=1.0, common_mode_per_year=0.2,
              schemes=[(1, 1), (2, 3), (3, 5)], induced_per_day=[0.1, 1, 5, 20],
              d1_h=0.5, d2_h=8.0, lockdown_window_h=24.0, sim_days=365, sim_runs=200, seed=20261205)
FINGERPRINT = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tamper_interlock_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
H_YEAR = 8760.0


def catch(p_c, n_b):
    return 1 - (1 - p_c) ** n_b


def success(p_att, D_h):
    c = CONFIG
    return (1 - p_att) * (1 - c["t_use_h"] / c["E_hours"]) * np.exp(-c["t_use_h"] / D_h)


def vote_detect(p, k, n):
    from math import comb
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def vote_false_per_year(k, n):
    """Independent false alarms: k-of-n coincidence within a window, plus common-mode events that fool every sensor."""
    from math import comb
    c = CONFIG
    f_win = c["f1_per_year"] * c["coincidence_h"] / H_YEAR            # chance a given sensor alarms within the window
    indep = comb(n, k) * c["f1_per_year"] * f_win ** (k - 1)
    return indep + c["common_mode_per_year"]


def availability(policy, x_per_day, rng):
    c = CONFIG
    horizon = c["sim_days"] * 24.0
    ups = []
    for _ in range(c["sim_runs"]):
        t, down, recent = 0.0, 0.0, []
        while True:
            t += rng.exponential(24.0 / x_per_day)
            if t >= horizon:
                break
            recent = [r for r in recent if t - r < c["lockdown_window_h"]]
            if policy == "P2" and recent:
                d, recent = c["d2_h"], []
            else:
                d = c["d1_h"]
                recent.append(t)
            down += min(d, horizon - t)
            t += d                                                    # trips during downtime are moot
        ups.append(1 - down / horizon)
    return float(np.mean(ups))


def run():
    c = CONFIG
    rng = np.random.default_rng(c["seed"])
    out = {}
    fmt_d = lambda d: f"{d:g} h" if d >= 1 else f"{d * 60:g} min"
    print(f"cnt_tamper_interlock v{TIVERSION}, fingerprint {FINGERPRINT}\n")

    print("A) Chance an extraction attempt is caught, by per-bounce catch probability and bounces during the attempt")
    print(f"   {'p_c':>6} | " + "  ".join(f"N_b={n:>5}" for n in c["N_b"]))
    for p in c["p_c"]:
        print(f"   {p:>6.2f} | " + "  ".join(f"{catch(p, n):>10.5%}" for n in c["N_b"]))
    print("   (with a classical register that can be read between bounces, N_b ~ 1: the first column)")

    print(f"\nB) Stolen device + state: attacker success (24 h refresh cycle, attacker needs {c['t_use_h'] * 60:.0f} min)")
    print(f"   {'extraction caught':>17} | " + "  ".join(f"D = {fmt_d(d):>7}" for d in c["D_hours"]))
    for pa in c["p_att"]:
        row = [success(pa, d) for d in c["D_hours"]]
        print(f"   {pa:>17.2%} | " + "  ".join(f"{v:>11.4%}" for v in row))
        out[f"success_patt{pa}"] = dict(zip([str(d) for d in c["D_hours"]], row))

    print(f"\nC) Sensor voting (per-sensor catch {c['p_s']:.0%}, {c['f1_per_year']:g} independent false alarms/year each, "
          f"{c['coincidence_h']:g} h coincidence window, {c['common_mode_per_year']:g} common-mode events/year)")
    print(f"   {'scheme':>8} | {'real extraction caught':>22} | {'false trips / year':>18} | {'induced by single-sensor attack':>31}")
    for k, n in c["schemes"]:
        det = vote_detect(c["p_s"], k, n)
        fa = vote_false_per_year(k, n)
        blocked = "not blocked" if k == 1 else "blocked (needs all-sensor event)"
        print(f"   {f'{k}-of-{n}':>8} | {det:>22.3%} | {fa:>18.3f} | {blocked:>31}")
        out[f"vote_{k}of{n}"] = dict(detect=det, false_per_year=fa)

    print(f"\nD) Denial of service: availability when trips are induced at x per day that fool the voting (e.g. EMI), {c['sim_days']} days")
    print(f"   P1 = forced refresh every trip ({c['d1_h']} h down); P2 = second trip within {c['lockdown_window_h']:.0f} h locks down ({c['d2_h']} h down)")
    print(f"   {'induced trips/day':>17} | {'P1 availability':>15} | {'P2 availability':>15}")
    for x in c["induced_per_day"]:
        a1, a2 = availability("P1", x, rng), availability("P2", x, rng)
        print(f"   {x:>17g} | {a1:>15.2%} | {a2:>15.2%}")
        out[f"dos_{x}"] = dict(P1=a1, P2=a2)
    json.dump(dict(version=TIVERSION, fingerprint=FINGERPRINT, config=c, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
