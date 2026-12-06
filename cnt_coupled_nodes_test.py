"""
Coupled and oscillating crystal nodes (builds on cnt_gate_nodes_test.py).

Two additions to the 6-node switched chain:
  coupling    : node j's switch is the challenge bit XOR a comparator on node j-1's OUTPUT (is the signal's
                spectral energy above or below 177 cm^-1, relative to a device-specific threshold). The path a
                challenge actually takes therefore depends on the device's own physics, like a feed-forward
                arbiter PUF. The comparator has noise, so a near-threshold node can flip.
  oscillation : each node has two lattice states (independent random filters, L and R). Under its own RNG
                the node spends a random fraction alpha of each integration window in the left state:
                alpha = 0.5 + OSC * N(0,1), clipped to [0,1]. The effective filter is the log-domain blend.

All nodes also saturate the signal (tanh), as in the earlier "nonlinear" variant. The verifier's reference
for each path is a noise-free, nominal-state, noise-free-comparator spectrum (a well-averaged enrolment).
Verification, attackers and thresholds are as in cnt_gate_nodes_test.py (6 bits = one of 63 paths, K paths per
attempt, mean/min correlation fused by LDA, threshold = 5th percentile of training genuine scores).

Variants:  A = plain nonlinear chain   B = + coupling   C = + oscillation   D = coupling + oscillation
           E = coupling + stable-challenge selection   F = coupling + oscillation + stable-challenge selection
Stable-challenge selection: the verifier only issues paths whose comparator margins (known from enrolment)
exceed 3 sigma of comparator noise, so a noisy comparator rarely flips the path.
Run:  python3 cnt_coupled_nodes_test.py high AB     (arg 1: noise level, arg 2: variant letters)
Env:  OSC (default 0.15), K, N_IMP, N_REP
"""
import os
import sys
import numpy as np
import cnt_lattice_sim as sim
import cnt_gate_nodes_test as gn
from cnt_fusion_test import fit, L

rng = sim.rng
G, PATHS, EPS, K = gn.G, gn.PATHS, gn.EPS, gn.K
OSC = float(os.environ.get("OSC", 0.15))
N_IMP, N_REP = gn.N_IMP, gn.N_REP
VARIANTS = {"A": (False, False, False), "B": (True, False, False), "C": (False, True, False),
            "D": (True, True, False), "E": (True, False, True), "F": (True, True, True)}
NAMES = {"A": "A: plain nonlinear", "B": "B: + coupling", "C": "C: + oscillation",
         "D": "D: coupling + oscillation", "E": "E: coupling + stable challenges",
         "F": "F: coupl. + osc. + stable chall."}


def make_dev():
    d = np.clip(rng.normal(1.4, 0.25, L), 0.8, 2.4)
    LL = np.array([gn.smooth_field() for _ in range(6)])
    LR = np.array([gn.smooth_field() for _ in range(6)])
    return 248.0 / d, LL, LR, rng.normal(0, 0.15, 6)


def respond(dev, bits, level, dv, coupled, osc, noisy=True, info=False, alpha_rand=False):
    w, LL, LR, thr = dev
    _, jit, noise = sim.NOISE[level]
    p = w * (1 + dv) * (1 + rng.normal(0, jit, w.size) * noisy)
    amp = np.clip(1 + rng.normal(0, 0.2, w.size) * noisy, 0.2, None)
    s = (amp * np.exp(-0.5 * ((G[:, None] - p[None, :]) / sim.SIG_H) ** 2)).sum(1)
    s = s / s.max()
    h, mm = 0, 9.0
    for j in range(6):
        b = int(bits[j]) ^ (h if (coupled and j > 0) else 0)
        a = float(np.clip(0.5 + (OSC * rng.normal() if (osc and (noisy or alpha_rand)) else 0.0), 0, 1))
        node = 1.5 * np.tanh(s * np.exp(a * LL[j] + (1 - a) * LR[j]) / 1.5)
        s = ((1 - EPS) * node + EPS * s) if b else ((1 - EPS) * s + EPS * node)
        if coupled:
            lo, hi = s[G < 177].sum(), s[G >= 177].sum()
            tilt0 = (hi - lo) / (hi + lo + 1e-9)
            h = int(tilt0 + rng.normal(0, 0.1 * noise) * noisy > thr[j])
            mm = min(mm, abs(tilt0 - thr[j]))
    s = s / s.max()
    out = s + rng.normal(0, noise, s.size) * noisy
    return (out, mm) if info else out


def session(dev, idxs, level, cfg):
    dv = rng.normal(0, sim.NOISE[level][0])
    return {i: respond(dev, PATHS[i], level, dv, cfg[0], cfg[1]) for i in idxs}


def model_attack(dev, level, cfg, n_obs, pairwise, new_idxs):
    obs = rng.choice(np.arange(1, 64), n_obs, replace=False)
    rec = session(dev, obs, level, cfg)
    Y = np.log(np.maximum(np.array([rec[i] for i in obs]), 0.05))
    Y -= Y.mean(1, keepdims=True)
    X = np.array([gn.design(PATHS[i], pairwise) for i in obs])
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    return {i: np.exp(gn.design(PATHS[i], pairwise) @ coef) for i in new_idxs}


def collect(level, cfg, n_dev=50, reads=4, n_imp=N_IMP, n_rep=0):
    cn = 0.1 * sim.NOISE[level][2]
    devs, raw, tried = [], [], 0
    while len(devs) < n_dev:       # with stable-challenge selection, devices with < 8 stable paths fail enrolment
        d = make_dev()
        tried += 1
        r = [respond(d, PATHS[i], level, 0.0, cfg[0], cfg[1], noisy=False, info=True) for i in range(64)]
        if (not cfg[2]) or sum(x[1] > 3 * cn for x in r[1:]) >= 8:
            devs.append(d)
            raw.append(r)
    yield_ = n_dev / tried
    enr = [np.array([r[0] for r in rr]) for rr in raw]
    cn = 0.1 * sim.NOISE[level][2]
    stable = [np.array([r[1] > 3 * cn for r in rr]) for rr in raw]      # margin > 3 sigma of comparator noise
    pool = [np.flatnonzero(st[1:]) + 1 if cfg[2] else np.arange(1, 64) for st in stable]
    frac = np.mean([len(p) for p in pool]) / 63
    chal = lambda d: rng.choice(pool[d], min(K, len(pool[d])), replace=False)
    gen, imp = [], []
    for di, (d, e) in enumerate(zip(devs, enr)):
        for _ in range(reads):
            c = chal(di)
            gen.append(gn.feats(e, session(d, c, level, cfg), c))
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        c = chal(a)
        imp.append(gn.feats(enr[a], session(devs[b], c, level, cfg), c))
    atk = {k: [] for k in ("partial", "full", "linear", "pairwise")}
    for _ in range(n_rep):
        k = rng.integers(n_dev)
        c, old = chal(k), chal(k)
        rec = session(devs[k], old, level, cfg)
        near = lambda i: min(old, key=lambda o: (PATHS[o] != PATHS[i]).sum() + rng.random() * 0.1)
        atk["partial"].append(gn.feats(enr[k], {i: rec[near(i)] for i in c}, c))
        atk["full"].append(gn.feats(enr[k], session(devs[k], range(1, 64), level, cfg), c))
        atk["linear"].append(gn.feats(enr[k], model_attack(devs[k], level, cfg, 12, False, c), c))
        atk["pairwise"].append(gn.feats(enr[k], model_attack(devs[k], level, cfg, 40, True, c), c))
    return np.array(gen), np.array(imp), {a: np.array(v) for a, v in atk.items()}, frac, yield_


if __name__ == "__main__":
    level = sys.argv[1] if len(sys.argv) > 1 else "high"
    letters = sys.argv[2] if len(sys.argv) > 2 else "ABCD"
    print(f"noise = {level}; node oscillation spread OSC = {OSC}; {K} random paths per verification; "
          f"threshold = 5th percentile of training genuine scores\n")
    print(f"  {'variant':<34} {'FRR':>6} {'FAR':>6} | {'partial':>8} {'full table':>10} {'linear fit':>10} {'pairwise fit':>12}")
    for v in letters:
        cfg = VARIANTS[v]
        tr, te = collect(level, cfg), collect(level, cfg, n_rep=N_REP)
        mu, sd, w = fit(tr[0], tr[1])
        f = lambda x: ((x - mu) / sd) @ w
        thr = np.quantile(f(tr[0]), 0.05)
        r = {a: (f(x) >= thr).mean() for a, x in te[2].items()}
        print(f"  {NAMES[v]:<34} {(f(te[0]) < thr).mean():>6.2%} {(f(te[1]) >= thr).mean():>6.2%} "
              f"| {r['partial']:>8.2%} {r['full']:>10.2%} {r['linear']:>10.2%} {r['pairwise']:>12.2%}"
              f"   (usable challenges {te[3]:.0%}, device yield {te[4]:.0%})", flush=True)
