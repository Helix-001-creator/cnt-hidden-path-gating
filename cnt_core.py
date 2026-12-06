"""
cnt_core.py - LOCKED simulation structure for controlled design comparisons.   VERSION 1.1

Why this file exists: earlier scripts each used their own random streams, sample sizes and noise handling, so
results from different runs could not be compared cleanly. This module fixes all of that. Every design is
evaluated on the SAME seeded device populations, the SAME noise levels, the SAME verification protocol and the
SAME attacker menu. Results carry a config fingerprint; two results are comparable only if fingerprints match.

To test a new design: add a class with the same five methods as Fixed / Switched below
(draw, session, features, record, attack) and run it through evaluate(). Do NOT edit CONFIG without bumping
VERSION; changing CONFIG changes the fingerprint and invalidates comparisons with older results.

Physics (assumptions, textbook-level scalings, invented noise):
  Device   : 64 nanotube layers. Harmonics = radial breathing mode w = 248/d (cm^-1). Light = optical transition
             energy e = (0.82 semiconducting | 2.46 metallic)/d (eV), optional scatter. Plus 6 passive crystal
             nodes, each a smooth random filter log T_j(w).
  Harmonics read : peak sum -> chain of 6 nodes (each used or bypassed by the path bits; 3% leakage; each node
             saturates with tanh) -> gain stage normalises to max -> detector noise. Global frequency drift per session.
  Light read     : peak sum on the energy grid, same drift/jitter/noise model (noise relative to the peak).
  Fixed probe    : harmonics path 0 (all nodes bypassed) + light, same challenge every time (the old two-pass).
  Switched chain : harmonics through K random paths of the 63 non-trivial ones (RNG-driven switch) + the same light pass.
Verification: correlation with the noise-free enrolled spectrum (best over a +-3% global frequency rescale),
  fused by LDA fitted on a training population; threshold = 5th percentile of training genuine scores;
  everything scored on a separate test population.
Attackers (all given the same chance to record from the TARGET device, then answer the verifier's fresh challenge):
  fixed probe    : replays one recorded genuine session (the best attack on a fixed challenge)
  switched chain : with n_q recorded paths from one session: n_q < 8 -> replay the nearest recorded path;
                   8 <= n_q < 40 -> linear model fit (log spectrum ~ intercept + path bits);
                   40 <= n_q < 63 -> pairwise-interaction model fit; n_q = 63 -> full table lookup.
                   Fits use ridge regularisation so few observations don't blow up the noise.
                   The light pass is always replayed from the recording.
Changelog: 1.1 - attacker menu fixed after the first run: v1.0 switched to the 22-parameter pairwise model at
                  24 observations with plain least squares, which overfit and made the attacker curve
                  non-monotonic (an attacker menu flaw, not a device property). Now: pairwise only from 40,
                  ridge-regularised fits. Fixed-probe results are unaffected.
"""
import hashlib
import json
import os
import sys
import numpy as np
import cnt_lattice_sim as sim
from cnt_fusion_test import fit, L        # LDA fusion; also registers the 'vhigh' noise level

VERSION = "1.1"
CONFIG = dict(layers=L, nodes=6, k_paths=4, n_dev=60, reads_per_dev=4, n_impostor=1000, n_attack_trials=100,
              eps_leak=0.03, node_logT_std=0.9, node_corr_len=12.0, light_scatter_ev=0.0,
              threshold_frr=0.05, attacker_ridge=0.5, nq_grid=[4, 8, 12, 24, 40, 63],
              seeds=dict(train_pop=101, test_pop=202, train_draw=303, test_draw=404))
FINGERPRINT = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]

G, GL = sim.GRID_H, sim.GRID_L
EPS, K = CONFIG["eps_leak"], CONFIG["k_paths"]
PATHS = np.array([[(p >> j) & 1 for j in range(6)] for p in range(64)], float)
PAIRS = [(i, j) for i in range(6) for j in range(i + 1, 6)]
_half = int(5 * CONFIG["node_corr_len"])
KERNEL = np.exp(-0.5 * (np.arange(-_half, _half + 1) / CONFIG["node_corr_len"]) ** 2)
KERNEL /= np.linalg.norm(KERNEL)


# ---------------------------------------------------------------- devices
def smooth_field(rng):
    f = np.convolve(rng.normal(0, 1, G.size + 200), KERNEL, mode="same")[100:100 + G.size]
    return CONFIG["node_logT_std"] * (f - f.mean()) / f.std()


def make_device(rng):
    d = np.clip(rng.normal(1.4, 0.25, L), 0.8, 2.4)
    metallic = rng.random(L) < 1 / 3
    e = np.where(metallic, 2.46, 0.82) / d + rng.normal(0, CONFIG["light_scatter_ev"], L)
    return dict(w=248.0 / d, e=e, logT=np.array([smooth_field(rng) for _ in range(6)]))


def population(seed, n):
    rng = np.random.default_rng(seed)
    return [make_device(rng) for _ in range(n)]


# ---------------------------------------------------------------- readouts
def _peaks(pos, grid, sig, dv, level, rng, noisy):
    _, jit, _ = sim.NOISE[level]
    p = pos * (1 + dv) * ((1 + rng.normal(0, jit, pos.size)) if noisy else 1.0)
    amp = np.clip(1 + rng.normal(0, 0.2, pos.size), 0.2, None) if noisy else np.ones(pos.size)
    return (amp * np.exp(-0.5 * ((grid[:, None] - p[None, :]) / sig) ** 2)).sum(1)


def read_harm(dev, bits, level, dv, rng, noisy=True):
    s = _peaks(dev["w"], G, sim.SIG_H, dv, level, rng, noisy)
    s = s / s.max()
    for j in range(6):
        node = 1.5 * np.tanh(s * np.exp(dev["logT"][j]) / 1.5)
        s = ((1 - EPS) * node + EPS * s) if bits[j] else ((1 - EPS) * s + EPS * node)
    s = s / s.max()
    return s + rng.normal(0, sim.NOISE[level][2], s.size) if noisy else s


def read_light(dev, level, dv, rng, noisy=True):
    s = _peaks(dev["e"], GL, sim.SIG_L, dv, level, rng, noisy)
    return s + rng.normal(0, sim.NOISE[level][2] * s.max(), s.size) if noisy else s


def enrol(dev, level):
    return dict(h=np.array([read_harm(dev, PATHS[i], level, 0.0, None, noisy=False) for i in range(64)]),
                l=read_light(dev, level, 0.0, None, noisy=False))


def design_row(bits, pairwise):
    cols = [1.0, *bits]
    if pairwise:
        cols += [bits[i] * bits[j] for i, j in PAIRS]
    return np.array(cols)


# ---------------------------------------------------------------- designs
class Fixed:
    name = "fixed_probe"

    def draw(self, rng):
        return [0]

    def session(self, dev, chal, level, rng):
        drift = sim.NOISE[level][0]
        dh, dl = rng.normal(0, drift), rng.normal(0, drift)
        return dict(h={i: read_harm(dev, PATHS[i], level, dh, rng) for i in chal}, l=read_light(dev, level, dl, rng))

    def features(self, enr, chal, resp):
        return [sim.score(enr["h"][0], resp["h"][0], G), sim.score(enr["l"], resp["l"], GL)]

    def record(self, dev, level, rng):
        return self.session(dev, [0], level, rng)

    def attack(self, rec, chal, n_q, rng):
        return rec


class Switched(Fixed):
    name = "switched_chain"

    def draw(self, rng):
        return sorted(rng.choice(np.arange(1, 64), K, replace=False).tolist())

    def features(self, enr, chal, resp):
        cs = [sim.score(enr["h"][i], resp["h"][i], G) for i in chal]
        return [float(np.mean(cs)), float(np.min(cs)), sim.score(enr["l"], resp["l"], GL)]

    def record(self, dev, level, rng):
        rec = self.session(dev, list(range(1, 64)), level, rng)
        rec["order"] = rng.permutation(np.arange(1, 64))
        return rec

    def attack(self, rec, chal, n_q, rng):
        obs = rec["order"][:n_q]
        if n_q >= 63:
            return dict(h={i: rec["h"][i] for i in chal}, l=rec["l"])
        if n_q < 8:
            near = lambda i: min(obs, key=lambda o: (PATHS[o] != PATHS[i]).sum() + rng.random() * 0.1)
            return dict(h={i: rec["h"][near(i)] for i in chal}, l=rec["l"])
        pw = n_q >= 40
        Y = np.log(np.maximum(np.array([rec["h"][i] for i in obs]), 0.05))
        Y -= Y.mean(1, keepdims=True)
        X = np.array([design_row(PATHS[i], pw) for i in obs])
        ridge = CONFIG["attacker_ridge"] * np.eye(X.shape[1])
        ridge[0, 0] = 0.0                                  # intercept is not penalised
        coef = np.linalg.solve(X.T @ X + ridge, X.T @ Y)
        return dict(h={i: np.exp(design_row(PATHS[i], pw) @ coef) for i in chal}, l=rec["l"])


# ---------------------------------------------------------------- evaluation
def collect(design, level, pop_seed, draw_seed, n_attack):
    rng = np.random.default_rng(draw_seed)
    devs = population(pop_seed, CONFIG["n_dev"])
    enr = [enrol(d, level) for d in devs]
    gen, imp = [], []
    for d, e in zip(devs, enr):
        for _ in range(CONFIG["reads_per_dev"]):
            c = design.draw(rng)
            gen.append(design.features(e, c, design.session(d, c, level, rng)))
    for _ in range(CONFIG["n_impostor"]):
        a, b = rng.choice(len(devs), 2, replace=False)
        c = design.draw(rng)
        imp.append(design.features(enr[a], c, design.session(devs[b], c, level, rng)))
    atk = {n: [] for n in CONFIG["nq_grid"]}
    for _ in range(n_attack):
        k = int(rng.integers(len(devs)))
        c = design.draw(rng)
        rec = design.record(devs[k], level, rng)
        for n in CONFIG["nq_grid"]:
            atk[n].append(design.features(enr[k], c, design.attack(rec, c, n, rng)))
    return np.array(gen), np.array(imp), {n: np.array(v) for n, v in atk.items()}


def evaluate(design, level):
    s = CONFIG["seeds"]
    tg, ti, _ = collect(design, level, s["train_pop"], s["train_draw"], 0)
    eg, ei, ea = collect(design, level, s["test_pop"], s["test_draw"], CONFIG["n_attack_trials"])
    mu, sd, w = fit(tg, ti)
    f = lambda x: ((x - mu) / sd) @ w
    thr = np.quantile(f(tg), CONFIG["threshold_frr"])
    return dict(frr=float((f(eg) < thr).mean()), far=float((f(ei) >= thr).mean()),
                attack={str(n): float((f(v) >= thr).mean()) for n, v in ea.items()})


def save_results(path, level, name, res):
    data = json.load(open(path)) if os.path.exists(path) else {}
    if data.get("fingerprint", FINGERPRINT) != FINGERPRINT:
        raise RuntimeError("Existing results use a different CONFIG fingerprint; not comparable.")
    data.update(version=VERSION, fingerprint=FINGERPRINT, config=CONFIG)
    data.setdefault("results", {}).setdefault(level, {})[name] = res
    json.dump(data, open(path, "w"), indent=1)
