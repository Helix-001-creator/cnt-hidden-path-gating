"""
2D resonance-map fingerprint (excitation energy x Raman shift), 64 layers.
Builds on cnt_lattice_sim.py / cnt_fusion_test.py.

Physics assumed (textbook-level scalings, invented noise):
  each layer has a vibration (RBM) frequency w = 248/d  and an optical transition energy
  E = c/d + scatter, with c = 1.64 (semiconducting) or 2.46 (metallic) and scatter ~ N(0, sigma_E)
  standing in for chirality/environment effects that make E NOT a clean function of w.
  A layer's Raman line at w only appears when the laser energy matches E (Gaussian width 0.04 eV).
  Challenge: the verifier picks K random laser energies (continuous, E_LO-E_HI) each time.
  sigma_E = 0 is the ablation: transition energy tied to diameter, i.e. no independent information.

Compared against the earlier two-pass setup (harmonics + light, both tied to diameter, fixed probe).
Fusion weights and the threshold (5th percentile of training genuine scores) come from a training
population; everything is scored on a separate test population.

Replay attackers (new setup):
  partial : recorded one genuine session (3 energies), answers a new challenge with the nearest
  coarse  : recorded a 12-energy map in one session, answers with the nearest
  fine    : recorded a 60-energy map in one session, answers with the nearest
For the old fixed-probe setup a replay is just a genuine-quality read, so its replay acceptance
equals genuine acceptance (1 - FRR); it is not simulated separately.
"""
import os
import sys
import numpy as np
import cnt_lattice_sim as sim
from cnt_fusion_test import fit, collect as old_collect, L

rng = sim.rng
GAMMA = 0.04
# challenge settings (override with env vars): number of laser energies per challenge and their range
K = int(os.environ.get("K", 3))
E_LO, E_HI = float(os.environ.get("E_LO", 0.9)), float(os.environ.get("E_HI", 2.7))
N_IMP, N_REP = int(os.environ.get("N_IMP", 1500)), int(os.environ.get("N_REP", 300))
E_GRID = np.arange(E_LO, E_HI + 1e-9, 0.025)       # enrolment energies
ESHIFT = {"med": 0.005, "high": 0.010, "vhigh": 0.020}   # laser / temperature shift of resonances (eV)


def make_dev(sigma_e):
    d = np.clip(rng.normal(1.4, 0.25, L), 0.8, 2.4)
    metallic = rng.random(L) < 1 / 3
    E = np.where(metallic, 2.46, 1.64) / d + rng.normal(0, sigma_e, L)
    return 248.0 / d, E


def spec(dev, e_laser, drift, eshift, jit, noise):
    w, E = dev
    amp = np.exp(-0.5 * ((e_laser + eshift - E) / GAMMA) ** 2) \
        * np.clip(1 + rng.normal(0, 0.2, w.size), 0.2, None)
    p = w * (1 + drift) * (1 + rng.normal(0, jit, w.size))
    s = (amp * np.exp(-0.5 * ((sim.GRID_H[:, None] - p[None, :]) / sim.SIG_H) ** 2)).sum(1)
    return s + rng.normal(0, noise, s.size)      # absolute detector noise (full resonant peak = 1)


def session(dev, energies, level):
    drift_s, jit, noise = sim.NOISE[level]
    d, es = rng.normal(0, drift_s), rng.normal(0, ESHIFT[level])
    return [spec(dev, e, d, es, jit, noise) for e in energies]


def feats(enr_d, energies, specs):
    cs = [sim.score(enr_d[np.abs(E_GRID - e).argmin()], s, sim.GRID_H) for e, s in zip(energies, specs)]
    return [np.mean(cs), np.min(cs)]


def nearest_answer(rec_e, rec_s, energies):
    return [rec_s[np.abs(np.asarray(rec_e) - e).argmin()] for e in energies]


def collect(level, sigma_e, n_dev=60, reads=4, n_imp=N_IMP, n_rep=0):
    _, jit, noise = sim.NOISE[level]
    devs = [make_dev(sigma_e) for _ in range(n_dev)]
    enr = [np.array([spec(d, e, 0, 0, jit, noise) for e in E_GRID]) for d in devs]
    ch = lambda: rng.uniform(E_LO, E_HI, K)
    gen, imp = [], []
    for d, e in zip(devs, enr):
        for _ in range(reads):
            c = ch()
            gen.append(feats(e, c, session(d, c, level)))
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        c = ch()
        imp.append(feats(enr[a], c, session(devs[b], c, level)))
    rep = {"partial": [], "coarse": [], "fine": []}
    for _ in range(n_rep):
        k = rng.integers(n_dev)
        c_new = ch()
        for name, n_rec in (("partial", K), ("coarse", 12), ("fine", 60)):
            e_rec = rng.uniform(E_LO, E_HI, K) if name == "partial" else np.linspace(E_LO, E_HI, n_rec)
            s_rec = session(devs[k], e_rec, level)
            rep[name].append(feats(enr[k], c_new, nearest_answer(e_rec, s_rec, c_new)))
    return np.array(gen), np.array(imp), {k: np.array(v) for k, v in rep.items()}


def evaluate(train, test):
    mu, sd, w = fit(train[0], train[1])
    f = lambda x: ((x - mu) / sd) @ w
    thr = np.quantile(f(train[0]), 0.05)
    out = dict(frr=(f(test[0]) < thr).mean(), far=(f(test[1]) >= thr).mean())
    out.update({k: (f(v) >= thr).mean() for k, v in test[2].items()})
    return out


if __name__ == "__main__":
    levels = sys.argv[1:] or ["high", "vhigh"]
    print(f"64 layers; {K} laser energies per challenge in {E_LO}-{E_HI} eV; threshold = 5th percentile of training genuine scores\n")
    for level in levels:
        print(f"noise = {level}")
        print(f"  {'setup':<34} {'FRR':>6} {'FAR':>6} | {'replay partial':>14} {'coarse map':>10} {'fine map':>9}")
        tg, ti = old_collect(level)
        eg, ei = old_collect(level)
        mu, sd, w = fit(tg, ti)
        f = lambda x: ((x - mu) / sd) @ w
        thr = np.quantile(f(tg), 0.05)
        frr = (f(eg) < thr).mean()
        print(f"  {'old: two-pass, fixed probe':<34} {frr:>6.2%} {(f(ei) >= thr).mean():>6.2%} "
              f"| {1 - frr:>14.2%} {1 - frr:>10.2%} {1 - frr:>9.2%}   (replay = genuine)")
        for sigma_e in (0.0, 0.03, 0.06):
            tr = collect(level, sigma_e)
            te = collect(level, sigma_e, n_rep=N_REP)
            r = evaluate(tr, te)
            label = f"new: resonance map, scatter {sigma_e * 1000:.0f} meV"
            print(f"  {label:<34} {r['frr']:>6.2%} {r['far']:>6.2%} "
                  f"| {r['partial']:>14.2%} {r['coarse']:>10.2%} {r['fine']:>9.2%}", flush=True)
        print()
