"""
cnt_entangled_ratchet.py - quantum-memory version of the hidden path sequence.   ERVERSION 1.0

Idea under test: the device's crystal memory and the verifier-side twin's crystal memory hold halves of entangled pairs.
Measuring matched halves gives both sides identical random bits that nobody else holds. Those bits are fed into a ratchet:
the pseudo-random generator that sequences the hidden paths is re-keyed from fresh bits every epoch, so side-channel
bits leaked about an old key cannot accumulate toward the seed (the weakness quantified in cnt_ring_sensor_interplay.py).
Interception of the entanglement shows up as an error rate (QBER), and the memory's own decoherence gives a physical expiry.

Sections
  A  Finite-key requirement: how many sifted bits one epoch's key (256 bits) or a pool (4096 bits) needs, by QBER.
     Key length = n_key*(1 - h2(Q_ub)) - f*n_key*h2(Q) - overhead, Q_ub = Q + sqrt(ln(1/eps)/(2 m)) (Hoeffding bound on
     the m sampled bits), f = 1.16 error-correction inefficiency, overhead ~ 2log2(1/eps_sec) + log2(2/eps_cor).
  B  Three hardware tiers (placeholders): pair rate, total efficiency, baseline QBER -> secret-key rate and the raw leak
     rate the ratchet tolerates. Leak tolerance = (L - S) / epoch seconds with an L-bit epoch seed, S bits of security
     to preserve, and epoch seconds = L / key rate (assumes a cryptographic generator, so L leaked output bits reveal it).
  C  Interception detection: abort when the sampled error count exceeds the threshold giving 1e-6 false aborts on an honest
     link; intercept-resend of a fraction p of pairs gives QBER = Q0(1-p) + 0.25p. Includes a Monte Carlo check.
  D  Jamming: noise added by an attacker raises QBER and can block key generation (denial of service).
  E  Coherence expiry: stored pairs decay as F(t) = 1/2 + (F0 - 1/2) exp(-t/tau); usable until the total QBER passes
     the threshold. Note the limit: this only expires halves the thief leaves UNMEASURED; a thief who measures at once keeps bits.
Run: python3 cnt_entangled_ratchet.py
"""
import hashlib
import os
import json
from math import lgamma, log, log2, sqrt, exp

import numpy as np

ERVERSION = "1.0"
CONFIG = dict(eps=1e-10, f_ec=1.16, est_frac=0.1, epoch_seed_bits=256, preserved_security_bits=128, pool_bits=4096,
              qber_grid=[0.01, 0.03, 0.05, 0.07],
              tiers={"pessimistic": dict(pair_rate=50, eff=0.05, q0=0.05),
                     "moderate": dict(pair_rate=2_000, eff=0.2, q0=0.03),
                     "optimistic": dict(pair_rate=100_000, eff=0.4, q0=0.015)},
              fixed_seed_tolerance_bits_per_s=dict(sensors_only=0.0025, quarantine=0.0042, quarantine_masking=0.42),
              masking_factor=100, intercept_fractions=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0], sample_sizes=[100, 1000, 10000],
              false_abort=1e-6, jam_added_qber=[0.0, 0.01, 0.02, 0.04, 0.08], q_detector=0.01, f0=0.95,
              tau_seconds=[0.001, 0.1, 1.0, 60.0, 3600.0, 21600.0], mc_trials=20000, seed=20261206)
FINGERPRINT = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "entangled_ratchet_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
def h2(x):
    x = min(max(x, 1e-12), 1 - 1e-12)
    return -x * log2(x) - (1 - x) * log2(1 - x)


def key_length(n_sift, q):
    c = CONFIG
    m = int(c["est_frac"] * n_sift)
    if m < 2:
        return 0.0
    n_key = n_sift - m
    q_ub = min(0.5, q + sqrt(log(1 / c["eps"]) / (2 * m)))
    overhead = 2 * log2(1 / c["eps"]) + log2(2 / c["eps"])
    return max(0.0, n_key * (1 - h2(q_ub)) - c["f_ec"] * n_key * h2(q) - overhead)


def sifted_needed(target_bits, q):
    lo, hi = 1, 10
    while key_length(hi, q) < target_bits:
        hi *= 2
        if hi > 1e12:
            return float("inf")
    for _ in range(60):
        mid = (lo + hi) // 2
        if key_length(mid, q) >= target_bits:
            hi = mid
        else:
            lo = mid + 1
    return hi


def binom_tail_gt(n, p, c):
    """P(Bin(n, p) > c)."""
    p = min(max(p, 1e-15), 1 - 1e-15)
    k = np.arange(0, n + 1)
    logp = np.array([lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in k]) + k * log(p) + (n - k) * log(1 - p)
    pmf = np.exp(logp)
    return float(pmf[k > c].sum())


def abort_threshold(n, q0, alpha):
    c = int(n * q0)
    while binom_tail_gt(n, q0, c) > alpha:
        c += 1
    return c


def run():
    cfg = CONFIG
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    print(f"cnt_entangled_ratchet v{ERVERSION}, fingerprint {FINGERPRINT}\n")

    print("A) Finite-key requirement: sifted bits needed per batch (security parameter 1e-10)")
    print(f"   {'QBER':>5} | {'256-bit epoch key':>18} | {'4096-bit pool':>14} | {'yield at 4096-bit batch':>24}")
    for q in cfg["qber_grid"]:
        n1, n2 = sifted_needed(cfg["epoch_seed_bits"], q), sifted_needed(cfg["pool_bits"], q)
        print(f"   {q:>5.0%} | {n1:>18,.0f} | {n2:>14,.0f} | {cfg['pool_bits'] / n2:>23.1%}")
        out[f"finite_key_q{q}"] = dict(sifted_for_epoch=n1, sifted_for_pool=n2)
    print("   (small blocks lose most of the yield to the finite-size penalty, so generate in large batches into a pool)")

    print("\nB) Hardware tiers (placeholders): secret-key rate and the raw leak rate the ratchet tolerates")
    print(f"   {'tier':<12} {'pairs/s':>9} {'eff':>5} {'QBER':>5} | {'sec. key rate':>14} | {'tolerated raw leak':>19} | {'with 100x masking':>18}")
    base = cfg["fixed_seed_tolerance_bits_per_s"]
    for name, t in cfg["tiers"].items():
        n_sift = sifted_needed(cfg["pool_bits"], t["q0"])
        raw_pairs = n_sift / (0.5 * t["eff"])
        secs = raw_pairs / t["pair_rate"]
        rate = cfg["pool_bits"] / secs
        epoch_s = cfg["epoch_seed_bits"] / rate
        tol = (cfg["epoch_seed_bits"] - cfg["preserved_security_bits"]) / epoch_s
        print(f"   {name:<12} {t['pair_rate']:>9,} {t['eff']:>5.2f} {t['q0']:>5.1%} | {rate:>10.3f} b/s | {tol:>14.3f} b/s | {tol * cfg['masking_factor']:>13.1f} b/s")
        out[f"tier_{name}"] = dict(key_rate=rate, epoch_seconds=epoch_s, tolerated_leak=tol)
    print(f"   fixed-seed baseline (24 h cycle, 128-bit seed): sensors only {base['sensors_only']}, +quarantine {base['quarantine']}, "
          f"+quarantine+masking {base['quarantine_masking']} bits/s")

    print("\nC) Interception detection (abort threshold set for 1e-6 false aborts at the moderate tier's QBER)")
    q0 = cfg["tiers"]["moderate"]["q0"]
    print(f"   {'intercepted share':>17} | " + " | ".join(f"{f'n={n:,}':>10}" for n in cfg["sample_sizes"]))
    thr = {n: abort_threshold(n, q0, cfg["false_abort"]) for n in cfg["sample_sizes"]}
    for p in cfg["intercept_fractions"]:
        qp = q0 * (1 - p) + 0.25 * p
        row = [binom_tail_gt(n, qp, thr[n]) for n in cfg["sample_sizes"]]
        print(f"   {p:>17.0%} | " + " | ".join(f"{x:>10.4%}" for x in row))
        out[f"detect_p{p}"] = dict(zip(map(str, cfg["sample_sizes"]), row))
    n_chk, p_chk = 1000, 0.10
    qp = q0 * (1 - p_chk) + 0.25 * p_chk
    mc = float((rng.binomial(n_chk, qp, cfg["mc_trials"]) > thr[n_chk]).mean())
    print(f"   Monte Carlo check (n={n_chk}, 10% intercepted, {cfg['mc_trials']:,} trials): {mc:.4%} vs analytic "
          f"{binom_tail_gt(n_chk, qp, thr[n_chk]):.4%}")
    print("   An undetected partial interception is not a key leak by itself: privacy amplification is sized with the measured QBER.")

    print("\nD) Jamming: an attacker adding noise raises QBER (n=1000 sample, moderate tier)")
    print(f"   {'added QBER':>10} | {'abort probability':>17} | {'key still possible (asymptotic)':>31}")
    for dq in cfg["jam_added_qber"]:
        ab = binom_tail_gt(1000, q0 + dq, thr[1000])
        possible = 1 - (1 + cfg["f_ec"]) * h2(q0 + dq) > 0
        print(f"   {dq:>10.0%} | {ab:>17.2%} | {'yes' if possible else 'no':>31}")
        out[f"jam_{dq}"] = dict(abort=ab, key_possible=possible)

    print("\nE) Coherence expiry of stored pairs (total QBER = detector error + loss of fidelity; limit where key rate hits zero)")
    f_th = 1 + cfg["q_detector"] - next(q for q in np.arange(0.01, 0.2, 0.0005) if 1 - (1 + cfg["f_ec"]) * h2(q) <= 0)
    factor = log((cfg["f0"] - 0.5) / (f_th - 0.5))
    print(f"   F0 = {cfg['f0']}, usable until fidelity {f_th:.3f}: pairs stay usable for {factor:.3f} x tau")
    print(f"   {'coherence time tau':>18} | {'usable hold time':>16}")
    for tau in cfg["tau_seconds"]:
        t = factor * tau
        label = f"{t * 1000:.1f} ms" if t < 1 else (f"{t:.1f} s" if t < 120 else (f"{t / 60:.1f} min" if t < 7200 else f"{t / 3600:.1f} h"))
        tl = f"{tau * 1000:g} ms" if tau < 1 else (f"{tau:g} s" if tau < 120 else f"{tau / 3600:g} h")
        print(f"   {tl:>18} | {label:>16}")
        out[f"hold_tau{tau}"] = t
    json.dump(dict(version=ERVERSION, fingerprint=FINGERPRINT, config=cfg, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
