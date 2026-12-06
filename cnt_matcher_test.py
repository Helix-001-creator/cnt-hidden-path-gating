"""
Challenge-aware matchers for the 64-layer prism scheme (builds on cnt_prism_test.py).

Features per verification (each averaged over the challenged angles/pairs):
  ch, cl : plain correlation with the enrolled spectrum at the requested angle (harmonics/light)
  mh, ml : angle margin = corr(requested angle) - best corr over the OTHER pool angles.
           A replay recorded at a different angle matches that other angle best -> negative margin.
  dh, dl : difference-spectrum match. The difference between responses at two requested angles
           cancels the static peak positions and keeps only the angle-dependent amplitude pattern;
           compare it with the enrolled difference for the same two angles.

Matchers = different feature subsets, fused by LDA fitted on a training population, then scored
on a separate test population. Threshold is set for ~0.1% false accepts on the training impostors.

Replay attacks:
  partial : attacker recorded one genuine session (3 angles); verifier then asks a fresh challenge
  full    : attacker recorded ALL 8 pool angles and answers each challenge correctly (the limit case)
"""
import itertools
import numpy as np
import cnt_lattice_sim as sim
import cnt_prism_test as pt
from cnt_fusion_test import fit

rng = sim.rng
SCALES = np.linspace(0.97, 1.03, 25)
NAMES = ["ch", "cl", "mh", "ml", "dh", "dl"]
MATCHERS = {"baseline corr (ch,cl)": [0, 1],
            "+ angle margin": [0, 1, 2, 3],
            "difference only": [4, 5],
            "all six": [0, 1, 2, 3, 4, 5]}


def prep(spectra):
    E = np.array(spectra)
    En = E - E.mean(1, keepdims=True)
    En /= np.linalg.norm(En, axis=1, keepdims=True)
    return E / E.max(1, keepdims=True), En


def enrol(dev, jit, noise):
    raw = pt.enrol(dev, jit, noise)
    return [prep([r[p] for r in raw]) for p in (0, 1)]       # per pass: (Em, En)


def one_pass(resp, grid, Em, En, idxs):
    """Per requested angle: correlation, margin, and max-normalised drift-corrected response."""
    cs, ms, ts = {}, {}, {}
    for i in idxs:
        best, bt = -2, None
        for s in SCALES:
            t = np.interp(grid * s, grid, resp[i])
            tn = t - t.mean()
            c = En[i] @ (tn / np.linalg.norm(tn))
            if c > best:
                best, bt, btn = c, t, tn / np.linalg.norm(tn)
        corrs = En @ btn
        cs[i], ms[i], ts[i] = corrs[i], corrs[i] - np.delete(corrs, i).max(), bt / bt.max()
    pairs = list(itertools.combinations(idxs, 2))
    dd = np.mean([safe_corr(ts[i] - ts[j], Em[i] - Em[j]) for i, j in pairs])
    return np.mean(list(cs.values())), np.mean(list(ms.values())), dd


def safe_corr(a, b):
    """Pearson correlation; a flat (zero-variance) difference, e.g. the same recorded spectrum
    supplied for two different angles, scores 0 instead of NaN."""
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return np.corrcoef(a, b)[0, 1]


def feats(enr, resp, idxs):
    rh = {i: resp[i][0] for i in idxs}
    rl = {i: resp[i][1] for i in idxs}
    ch, mh, dh = one_pass(rh, sim.GRID_H, *enr[0], idxs)
    cl, ml, dl = one_pass(rl, sim.GRID_L, *enr[1], idxs)
    return [ch, cl, mh, ml, dh, dl]


def collect(level, n_dev=60, reads=4, n_imp=2000, n_rep=400):
    drift, jit, noise = sim.NOISE[level]
    devs = [pt.make_dev() for _ in range(n_dev)]
    enr = [enrol(d, jit, noise) for d in devs]
    gen, imp, rp, rf = [], [], [], []
    for d, e in zip(devs, enr):
        for _ in range(reads):
            c = pt.challenge("prism")
            gen.append(feats(e, pt.session(d, c, drift, jit, noise), c))
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        c = pt.challenge("prism")
        imp.append(feats(enr[a], pt.session(devs[b], c, drift, jit, noise), c))
    for _ in range(n_rep):
        k = rng.integers(n_dev)
        c_old, c_new = pt.challenge("prism"), pt.challenge("prism")
        rec = pt.session(devs[k], c_old, drift, jit, noise)
        resp = {i: rec[i] if i in rec else rec[c_old[rng.integers(len(c_old))]] for i in c_new}
        rp.append(feats(enr[k], resp, c_new))
        full = pt.session(devs[k], range(8), drift, jit, noise)
        rf.append(feats(enr[k], full, c_new))
    return [np.array(x) for x in (gen, imp, rp, rf)]


if __name__ == "__main__":
    print("64 layers, prism (3 of 8 angles per verification); threshold set for ~0.1% false accepts\n")
    for level in ("high", "vhigh"):
        tr, te = collect(level), collect(level)
        print(f"noise = {level}")
        print(f"  {'matcher':<22} {'EER':>6} {'FAR':>6} {'FRR':>6} | {'replay partial':>14} {'replay full':>11}")
        for name, cols in MATCHERS.items():
            mu, sd, w = fit(tr[0][:, cols], tr[1][:, cols])
            f = lambda x: ((x[:, cols] - mu) / sd) @ w
            thr = np.quantile(f(tr[1]), 0.999)
            fg, fi, fp, ff = (f(x) for x in te)
            print(f"  {name:<22} {sim.eer(fg, fi):>6.2%} {(fi >= thr).mean():>6.2%} {(fg < thr).mean():>6.2%} "
                  f"| {(fp >= thr).mean():>14.2%} {(ff >= thr).mean():>11.2%}")
        print("  same, at a fixed operating point (threshold = 5th percentile of training genuine scores)")
        print(f"  {'matcher':<26} {'FRR':>6} {'FAR':>6} | {'replay partial':>14} {'replay full':>11}")
        c6 = MATCHERS["all six"]
        rows = [("baseline corr", [0, 1], False), ("difference only", [4, 5], False),
                ("all six", c6, False), ("all six, replay-trained", c6, True)]
        for name, cols, replay_trained in rows:
            neg = np.vstack([tr[1], tr[2]]) if replay_trained else tr[1]
            mu, sd, w = fit(tr[0][:, cols], neg[:, cols])
            f = lambda x: ((x[:, cols] - mu) / sd) @ w
            thr = np.quantile(f(tr[0]), 0.05)
            fg, fi, fp, ff = (f(x) for x in te)
            print(f"  {name:<26} {(fg < thr).mean():>6.2%} {(fi >= thr).mean():>6.2%} "
                  f"| {(fp >= thr).mean():>14.2%} {(ff >= thr).mean():>11.2%}")
        print()
