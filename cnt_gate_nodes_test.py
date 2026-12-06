"""
Randomly switched chain of 6 crystalline nodes in the harmonics path (builds on cnt_lattice_sim.py).

Model (assumptions):
  * The harmonics pass is the RBM spectrum of the 64-layer nanotube lattice (as in earlier scripts).
  * Before light conversion the signal passes through a chain of 6 independent crystal nodes. A physical
    gate/switch with a random left/right setting decides, per node, whether the signal goes THROUGH the node
    or around it. A challenge = 6 random bits = one of 64 paths (the all-bypass path is not used).
  * Each node is a passive random filter: log T_j(w) is a smooth random function of Raman shift w.
    The switch is imperfect: a bypassed node still has 3% insertion and a used node leaks 3%.
  * Variant "linear":    the path response is the spectrum times the product of the used nodes' filters.
    Variant "nonlinear": each node also saturates the signal (tanh), so the nodes interact.
  * A gain stage normalises each spectrum to its maximum before detection; detector noise is then added.
  * Verification: K random paths per attempt; score = correlation with the enrolled spectrum for each path
    (best over a small global frequency rescale), summarised as mean and min, fused by LDA; threshold =
    5th percentile of training genuine scores. Everything is scored on a separate test population.

Attackers (test population only):
  partial  : recorded one genuine session of K paths; answers a new challenge with the nearest recorded path
  full     : recorded the whole 63-path table in one session (the limit case)
  linear   : recorded 12 random paths, fits log-spectrum = intercept + sum(bit_j * node_j) per frequency bin
  pairwise : recorded 40 random paths, fits the same plus node-pair interaction terms
Run:  python3 cnt_gate_nodes_test.py high    (levels: med, high, vhigh)
"""
import os
import sys
import numpy as np
import cnt_lattice_sim as sim
from cnt_fusion_test import fit, L

rng = sim.rng
G = sim.GRID_H
N_NODES = 6
K = int(os.environ.get("K", 4))
N_IMP, N_REP = int(os.environ.get("N_IMP", 1000)), int(os.environ.get("N_REP", 150))
EPS = 0.03
PATHS = np.array([[(p >> j) & 1 for j in range(N_NODES)] for p in range(2 ** N_NODES)], float)
PAIRS = [(i, j) for i in range(N_NODES) for j in range(i + 1, N_NODES)]
KERNEL = np.exp(-0.5 * (np.arange(-60, 61) / 12.0) ** 2)
KERNEL /= np.linalg.norm(KERNEL)


def smooth_field():
    f = np.convolve(rng.normal(0, 1, G.size + 200), KERNEL, mode="same")[100:100 + G.size]
    return 0.9 * (f - f.mean()) / f.std()


def make_dev():
    d = np.clip(rng.normal(1.4, 0.25, L), 0.8, 2.4)
    return 248.0 / d, np.array([smooth_field() for _ in range(N_NODES)])


def respond(dev, bits, level, dv, noisy=True, nonlinear=False):
    w, logT = dev
    _, jit, noise = sim.NOISE[level]
    p = w * (1 + dv) * (1 + rng.normal(0, jit, w.size) * noisy)
    amp = np.clip(1 + rng.normal(0, 0.2, w.size) * noisy, 0.2, None)
    s = (amp * np.exp(-0.5 * ((G[:, None] - p[None, :]) / sim.SIG_H) ** 2)).sum(1)
    if not nonlinear:
        s = s * np.exp((EPS + (1 - 2 * EPS) * bits) @ logT)
    else:
        for j in range(N_NODES):
            node = 1.5 * np.tanh(s * np.exp(logT[j]) / 1.5)
            s = ((1 - EPS) * node + EPS * s) if bits[j] else ((1 - EPS) * s + EPS * node)
    s = s / s.max()
    return s + rng.normal(0, noise, s.size) * noisy


def session(dev, idxs, level, nonlinear):
    dv = rng.normal(0, sim.NOISE[level][0])
    return {i: respond(dev, PATHS[i], level, dv, True, nonlinear) for i in idxs}


def feats(enr_d, resp, idxs):
    cs = [sim.score(enr_d[i], resp[i], G) for i in idxs]
    return [np.mean(cs), np.min(cs)]


def design(bits, pairwise):
    cols = [1.0, *bits]
    if pairwise:
        cols += [bits[i] * bits[j] for i, j in PAIRS]
    return np.array(cols)


def model_attack(dev, level, nonlinear, n_obs, pairwise, new_idxs):
    obs = rng.choice(np.arange(1, 64), n_obs, replace=False)
    rec = session(dev, obs, level, nonlinear)
    Y = np.log(np.maximum(np.array([rec[i] for i in obs]), 0.05))
    Y -= Y.mean(1, keepdims=True)                      # removes the per-read gain offset
    X = np.array([design(PATHS[i], pairwise) for i in obs])
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    return {i: np.exp(design(PATHS[i], pairwise) @ coef) for i in new_idxs}


def collect(level, nonlinear, n_dev=50, reads=4, n_imp=N_IMP, n_rep=0):
    devs = [make_dev() for _ in range(n_dev)]
    enr = [np.array([respond(d, PATHS[i], level, 0.0, True, nonlinear) for i in range(64)]) for d in devs]
    chal = lambda: rng.choice(np.arange(1, 64), K, replace=False)
    gen, imp = [], []
    for d, e in zip(devs, enr):
        for _ in range(reads):
            c = chal()
            gen.append(feats(e, session(d, c, level, nonlinear), c))
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        c = chal()
        imp.append(feats(enr[a], session(devs[b], c, level, nonlinear), c))
    atk = {k: [] for k in ("partial", "full", "linear", "pairwise")}
    for _ in range(n_rep):
        k = rng.integers(n_dev)
        c = chal()
        old = chal()
        rec = session(devs[k], old, level, nonlinear)
        near = lambda i: min(old, key=lambda o: (PATHS[o] != PATHS[i]).sum() + rng.random() * 0.1)
        atk["partial"].append(feats(enr[k], {i: rec[near(i)] for i in c}, c))
        atk["full"].append(feats(enr[k], session(devs[k], range(1, 64), level, nonlinear), c))
        atk["linear"].append(feats(enr[k], model_attack(devs[k], level, nonlinear, 12, False, c), c))
        atk["pairwise"].append(feats(enr[k], model_attack(devs[k], level, nonlinear, 40, True, c), c))
    return np.array(gen), np.array(imp), {a: np.array(v) for a, v in atk.items()}


if __name__ == "__main__":
    levels = sys.argv[1:] or ["high"]
    print(f"6 switched crystal nodes, 64 paths, {K} random paths per verification; "
          f"threshold = 5th percentile of training genuine scores\n")
    for level in levels:
        print(f"noise = {level}")
        print(f"  {'node chain':<22} {'FRR':>6} {'FAR':>6} | {'partial':>8} {'full table':>10} "
              f"{'linear fit':>10} {'pairwise fit':>12}")
        for name, nonlin in (("linear (product)", False), ("nonlinear (saturating)", True)):
            tr, te = collect(level, nonlin), collect(level, nonlin, n_rep=N_REP)
            mu, sd, w = fit(tr[0], tr[1])
            f = lambda x: ((x - mu) / sd) @ w
            thr = np.quantile(f(tr[0]), 0.05)
            r = {a: (f(v) >= thr).mean() for a, v in te[2].items()}
            print(f"  {name:<22} {(f(te[0]) < thr).mean():>6.2%} {(f(te[1]) >= thr).mean():>6.2%} "
                  f"| {r['partial']:>8.2%} {r['full']:>10.2%} {r['linear']:>10.2%} {r['pairwise']:>12.2%}", flush=True)
        print()
