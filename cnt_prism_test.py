"""
64-layer CNT fingerprint with an oscillating redirection prism (builds on the earlier scripts).

Prism model (assumption): the prism steers the probe to a polarisation/incidence angle theta.
Each layer has a random orientation phi, and responds with 'antenna effect' amplitude
    amp = floor + (1-floor) * (0.5 + 0.5*cos(2(theta-phi)) * sinc(2A)),
where A is the oscillation half-range (averaging over the swing blurs contrast slightly)
and the angle also jitters from shot to shot. Peak POSITIONS don't change with angle, only
which layers light up, so the challenge changes the amplitude pattern, not the frequencies.

Schemes:
  fixed : one fixed angle every time (no prism)
  prism : each verification picks 3 random angles from a pool of 8 (22.5 deg steps)

Reports, on a held-out device population, with the fusion weights and threshold fitted on a
separate training population:
  EER, and FRR at a security operating point (threshold set for ~0.1% false accepts),
  plus how often a replay of a recorded genuine session is accepted.
"""
import numpy as np
import cnt_lattice_sim as sim
from cnt_fusion_test import fit, L   # also registers the 'vhigh' noise level

rng = sim.rng
POOL = np.deg2rad(np.arange(8) * 22.5)
FLOOR, A, JIT = 0.1, np.deg2rad(10), np.deg2rad(1.5)
SINC = np.sin(2 * A) / (2 * A)


def amp_at(phi, theta):
    th = theta + rng.normal(0, JIT)
    return FLOOR + (1 - FLOOR) * (0.5 + 0.5 * np.cos(2 * (th - phi)) * SINC)


def read_pass(pos, phi, theta, grid, sig, dv, jit, noise):
    p = pos * (1 + dv) * (1 + rng.normal(0, jit, pos.size))
    amp = amp_at(phi, theta) * np.clip(1 + rng.normal(0, 0.2, pos.size), 0.2, None)
    s = (amp * np.exp(-0.5 * ((grid[:, None] - p[None, :]) / sig) ** 2)).sum(1)
    return s + rng.normal(0, noise * s.max(), grid.size)


def make_dev():
    h, l = sim.make_device(L)
    return h, l, rng.uniform(0, np.pi, L)


def enrol(dev, jit, noise):
    h, l, phi = dev
    return [(read_pass(h, phi, t, sim.GRID_H, sim.SIG_H, 0, jit, noise),
             read_pass(l, phi, t, sim.GRID_L, sim.SIG_L, 0, jit, noise)) for t in POOL]


def session(dev, idxs, drift, jit, noise):
    h, l, phi = dev
    dh, dl = rng.normal(0, drift), rng.normal(0, drift)
    return {i: (read_pass(h, phi, POOL[i], sim.GRID_H, sim.SIG_H, dh, jit, noise),
                read_pass(l, phi, POOL[i], sim.GRID_L, sim.SIG_L, dl, jit, noise)) for i in idxs}


def challenge(scheme):
    return [0] if scheme == "fixed" else sorted(rng.choice(8, 3, replace=False).tolist())


def feats(enr, resp, idxs):
    ch = np.mean([sim.score(enr[i][0], resp[i][0], sim.GRID_H) for i in idxs])
    cl = np.mean([sim.score(enr[i][1], resp[i][1], sim.GRID_L) for i in idxs])
    return ch, cl


def collect(level, scheme, n_dev=50, reads=3, n_imp=1000, n_rep=400):
    drift, jit, noise = sim.NOISE[level]
    devs = [make_dev() for _ in range(n_dev)]
    enr = [enrol(d, jit, noise) for d in devs]
    gen, imp, rep = [], [], []
    for d, e in zip(devs, enr):
        for _ in range(reads):
            c = challenge(scheme)
            gen.append(feats(e, session(d, c, drift, jit, noise), c))
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        c = challenge(scheme)
        imp.append(feats(enr[a], session(devs[b], c, drift, jit, noise), c))
    for _ in range(n_rep):                      # attacker replays a recorded genuine session
        k = rng.integers(n_dev)
        c_old = challenge(scheme)
        rec = session(devs[k], c_old, drift, jit, noise)
        c_new = challenge(scheme)               # verifier issues a fresh challenge
        resp = {i: rec[i] if i in rec else rec[c_old[rng.integers(len(c_old))]] for i in c_new}
        rep.append(feats(enr[k], resp, c_new))
    return np.array(gen), np.array(imp), np.array(rep)


if __name__ == "__main__":
    print(f"64 layers; threshold set on a training population for ~0.1% false accepts\n")
    print(f"{'noise':>6} {'scheme':>7} | {'EER':>6} {'FAR':>6} {'FRR':>6} | {'replay accepted':>15}")
    print("-" * 62)
    for level in ("high", "vhigh"):
        for scheme in ("fixed", "prism"):
            tg, ti, _ = collect(level, scheme)
            mu, sd, w = fit(tg, ti)
            f = lambda x: ((x - mu) / sd) @ w
            thr = np.quantile(f(ti), 0.999)
            eg, ei, er = collect(level, scheme)
            fg, fi, fr = f(eg), f(ei), f(er)
            print(f"{level:>6} {scheme:>7} | {sim.eer(fg, fi):>6.2%} {(fi >= thr).mean():>6.2%} "
                  f"{(fg < thr).mean():>6.2%} | {(fr >= thr).mean():>15.2%}")
