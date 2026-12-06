"""
Adds an electrical channel to the 64-layer resonance-map fingerprint (builds on cnt_resonance_map_test.py).

Electrical model (assumption, textbook-style): each layer is a conductor in parallel.
  metallic layer       : constant conductance g_i
  semiconducting layer : g_i * (0.02 + 0.98 * sigmoid((Vg - Vth_i) / 0.15 V))
  g_i ~ lognormal (random contact quality), Vth_i ~ N(0, 0.8 V), both INDEPENDENT of the optical
  parameters; only the metallic/semiconducting type is shared with the optical channel.
The reader measures total conductance at challenge gate voltages. Read noise is multiplicative,
and a global gate-voltage shift stands in for charge-trapping/hysteresis drift.
Challenge: K random gate voltages in [-1.5, 1.5] V, together with the K random laser energies.

Run with the same settings as the earlier resonance-map test, e.g.
    K=8 E_LO=1.0 E_HI=2.0 N_IMP=1000 N_REP=200 python3 cnt_electrical_test.py high

Fusion weights and the threshold (5th percentile of training genuine scores) are fitted on a training
population; everything is scored on a separate test population. Replay attackers record both channels
in one session (partial: K random points, coarse: 12 points, fine: 60 points) and answer a fresh
challenge with the nearest recorded point in each channel.
"""
import os
import sys
import numpy as np
import cnt_lattice_sim as sim
import cnt_resonance_map_test as rm
from cnt_fusion_test import fit as lda_fit, L

rng = sim.rng
V_GRID = np.arange(-2.0, 2.0001, 0.02)
V_LO, V_HI = -1.5, 1.5
ELEC = {"med": (0.01, 0.02), "high": (0.03, 0.05), "vhigh": (0.06, 0.10)}   # (read noise, Vg drift in V)


def make_dev(sigma_e):
    d = np.clip(rng.normal(1.4, 0.25, L), 0.8, 2.4)
    met = rng.random(L) < 1 / 3
    E = np.where(met, 2.46, 1.64) / d + rng.normal(0, sigma_e, L)
    return 248.0 / d, E, met, rng.normal(0, 0.8, L), rng.lognormal(0, 0.3, L)


def curve(dev, V):
    _, _, met, vth, g = dev
    s = 0.02 + 0.98 / (1 + np.exp(-(V[None, :] - vth[:, None]) / 0.15))
    s[met] = 1.0
    return (g[:, None] * s).sum(0)


def elec_read(dev, V, level):
    sn, sv = ELEC[level]
    return curve(dev, V + rng.normal(0, sv)) * (1 + rng.normal(0, sn, V.size))


def elec_enrol(dev, level):
    sn, _ = ELEC[level]
    return curve(dev, V_GRID) * (1 + rng.normal(0, sn, V_GRID.size))


def elec_score(enr, Vc, m):
    best = 1e9
    for s in np.linspace(-0.1, 0.1, 21):             # verifier corrects a global voltage shift
        e = np.interp(Vc + s, V_GRID, enr)
        best = min(best, np.abs(m - e).mean() / e.mean())
    return -best


def feats(enr_o, enr_e, e_c, specs, V_c, m):
    return rm.feats(enr_o, e_c, specs) + [elec_score(enr_e, V_c, m)]


def nearest(rec_x, rec_y, xs):
    rec_x = np.asarray(rec_x)
    return np.array([rec_y[np.abs(rec_x - x).argmin()] for x in xs])


def collect(level, sigma_e, n_dev=60, reads=4, n_imp=rm.N_IMP, n_rep=0):
    _, jit, noise = sim.NOISE[level]
    devs = [make_dev(sigma_e) for _ in range(n_dev)]
    eo = [np.array([rm.spec(d[:2], e, 0, 0, jit, noise) for e in rm.E_GRID]) for d in devs]
    ee = [elec_enrol(d, level) for d in devs]
    chal = lambda: (rng.uniform(rm.E_LO, rm.E_HI, rm.K), rng.uniform(V_LO, V_HI, rm.K))
    gen, imp = [], []
    for i, d in enumerate(devs):
        for _ in range(reads):
            e_c, V_c = chal()
            gen.append(feats(eo[i], ee[i], e_c, rm.session(d[:2], e_c, level), V_c, elec_read(d, V_c, level)))
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        e_c, V_c = chal()
        imp.append(feats(eo[a], ee[a], e_c, rm.session(devs[b][:2], e_c, level), V_c, elec_read(devs[b], V_c, level)))
    rep = {"partial": [], "coarse": [], "fine": []}
    for _ in range(n_rep):
        k = rng.integers(n_dev)
        e_c, V_c = chal()
        for name, n_rec in (("partial", rm.K), ("coarse", 12), ("fine", 60)):
            if name == "partial":
                e_rec, V_rec = rng.uniform(rm.E_LO, rm.E_HI, n_rec), rng.uniform(V_LO, V_HI, n_rec)
            else:
                e_rec, V_rec = np.linspace(rm.E_LO, rm.E_HI, n_rec), np.linspace(V_LO, V_HI, n_rec)
            s_rec = rm.session(devs[k][:2], e_rec, level)
            m_rec = elec_read(devs[k], V_rec, level)
            rep[name].append(feats(eo[k], ee[k], e_c, rm.nearest_answer(e_rec, s_rec, e_c),
                                   V_c, nearest(V_rec, m_rec, V_c)))
    return np.array(gen), np.array(imp), {k: np.array(v) for k, v in rep.items()}


def fit(gen, imp):
    if gen.shape[1] == 1:
        return imp.mean(0), imp.std(0), np.array([1.0])
    return lda_fit(gen, imp)


def evaluate(tr, te, cols, replay_trained=False):
    neg = np.vstack([tr[1], tr[2]["partial"]]) if replay_trained else tr[1]
    mu, sd, w = fit(tr[0][:, cols], neg[:, cols])
    f = lambda x: ((x[:, cols] - mu) / sd) @ w
    thr = np.quantile(f(tr[0]), 0.05)
    return ((f(te[0]) < thr).mean(), (f(te[1]) >= thr).mean(),
            [(f(te[2][k]) >= thr).mean() for k in ("partial", "coarse", "fine")])


if __name__ == "__main__":
    levels = sys.argv[1:] or ["high"]
    print(f"64 layers; {rm.K} laser energies + {rm.K} gate voltages per challenge; "
          f"threshold = 5th percentile of training genuine scores\n")
    for level in levels:
        print(f"noise = {level}")
        for sigma_e in [float(x) for x in os.environ.get('SIGMAS', '0.0,0.03').split(',')]:
            tr, te = collect(level, sigma_e, n_rep=rm.N_REP), collect(level, sigma_e, n_rep=rm.N_REP)
            print(f"  optical scatter {sigma_e * 1000:.0f} meV")
            print(f"    {'channels':<30} {'FRR':>6} {'FAR':>6} | {'replay partial':>14} {'coarse':>7} {'fine':>7}")
            rows = [("optical only", [0, 1], False), ("electrical only", [2], False),
                    ("optical + electrical", [0, 1, 2], False),
                    ("optical + electrical, replay-trained", [0, 1, 2], True)]
            for name, cols, rt in rows:
                frr, far, rp = evaluate(tr, te, cols, rt)
                print(f"    {name:<38} {frr:>6.2%} {far:>6.2%} | {rp[0]:>14.2%} {rp[1]:>7.2%} {rp[2]:>7.2%}", flush=True)
        print()
