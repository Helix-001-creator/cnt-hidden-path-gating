"""
Fluctuation check for oscillating crystal nodes (builds on cnt_coupled_nodes_test.py).

Idea: each node flips between two lattice states under its own RNG, so repeated reads of the SAME path fluctuate.
The size and shape of that fluctuation over Raman shift depends on the device's own node filters (the difference
between each node's L and R state), so it is a second fingerprint that a recording of the average spectrum lacks.

Verifier (R = 3 reads per challenged path, taken in one session):
  mean features : correlation of the AVERAGE of the reads with the enrolled mean spectrum (mean and min over paths)
  fluct features: correlation of the observed spread across the R reads (smoothed over Raman shift) with the
                  enrolled fluctuation profile for that path (mean and min over paths)
  Enrolment: noise-free mean spectrum and a fluctuation profile estimated from 16 oscillation draws per path.
Verifier rows compared on the SAME collected data: mean features only, mean + fluctuation, fluctuation only.
Variant A (no oscillation) is run with the mean-features verifier as a reference.

Attackers (test population), all answering a fresh challenge of K paths with R reads per path:
  partial   : replays the recorded reads of the nearest path from one genuine session
  full      : recorded R reads of all 63 paths (limit case: reads carry genuine fluctuation)
  lin/pair  : regression model of the mean spectrum from 12 / 40 recorded paths, then fake reads:
      flat = prediction + detector noise only
      prop = prediction with a smooth random multiplicative wobble of the correct overall size but the wrong
             pattern over Raman shift (an attacker who knows fluctuations exist and their typical size)
The relative wobble check divides the spread by the mean spectrum before comparing, so it no longer just
tracks the spectral peaks; "pair learned" is an attacker who also learns the wobble pattern from 40 recorded paths.
Run:  K=3 N_IMP=500 N_REP=80 python3 cnt_fluct_test.py high C      (variant A or C)
"""
import sys
import numpy as np
import cnt_lattice_sim as sim
import cnt_gate_nodes_test as gn
import cnt_coupled_nodes_test as ct
from cnt_fusion_test import fit

rng = sim.rng
G, PATHS, K = gn.G, gn.PATHS, gn.K
N_IMP, N_REP, R = gn.N_IMP, gn.N_REP, 3
smooth = lambda x: np.convolve(x, np.ones(7) / 7, mode="same")


def safe_corr(a, b):
    return 0.0 if (a.std() < 1e-12 or b.std() < 1e-12) else float(np.corrcoef(a, b)[0, 1])


def reads(dev, idxs, level, osc, n=R):
    dv = rng.normal(0, sim.NOISE[level][0])
    return {i: np.array([ct.respond(dev, PATHS[i], level, dv, False, osc) for _ in range(n)]) for i in idxs}


def feats(enr, prof, rd, idxs):
    cm, cf, cr = [], [], []
    for i in idxs:
        r = rd[i]
        m, sd = r.mean(0), smooth(r.std(0, ddof=1))
        cm.append(sim.score(enr[i], m, G))
        cf.append(safe_corr(sd, prof[i]))
        me = smooth(enr[i])
        mask = me > 0.3                                   # only where the spectrum is strong enough to judge
        if mask.sum() >= 10:                              # relative wobble: spread divided by the spectrum itself
            cr.append(safe_corr((sd / (smooth(m) + 0.05))[mask], (prof[i] / (me + 0.05))[mask]))
        else:
            cr.append(0.0)
    return [np.mean(cm), np.min(cm), np.mean(cf), np.min(cf), np.mean(cr), np.min(cr)]


def learned_attack(dev, level, osc, new_idxs, n_obs=40):
    """Attacker who also learns the wobble: records 40 paths x R reads, regresses the mean spectrum (pairwise
    model) and the relative wobble variance (linear in the 6 switch bits), then fakes reads with both."""
    noise = sim.NOISE[level][2]
    obs = rng.choice(np.arange(1, 64), n_obs, replace=False)
    dv = rng.normal(0, sim.NOISE[level][0])
    rr = {i: np.array([ct.respond(dev, PATHS[i], level, dv, False, osc) for _ in range(R)]) for i in obs}
    Y = np.log(np.maximum(np.array([rr[i].mean(0) for i in obs]), 0.05))
    Y -= Y.mean(1, keepdims=True)
    coef_m = np.linalg.lstsq(np.array([gn.design(PATHS[i], True) for i in obs]), Y, rcond=None)[0]
    W = np.array([smooth(rr[i].std(0, ddof=1)) ** 2 / (smooth(rr[i].mean(0)) ** 2 + 0.05) for i in obs])
    coef_w = np.linalg.lstsq(np.array([[1.0, *PATHS[i]] for i in obs]), W, rcond=None)[0]
    out = {}
    for i in new_idxs:
        pred = np.exp(gn.design(PATHS[i], True) @ coef_m)
        wv = np.sqrt(np.maximum(PATHS[i] @ coef_w[1:], 0))   # learned wobble size per Raman shift
        out[i] = np.array([pred * (1 + wv * gn.smooth_field() / 0.9) + rng.normal(0, noise, G.size)
                           for _ in range(R)])
    return out


def collect(level, osc, n_dev=40, n_reps=4, n_imp=N_IMP, n_rep=0):
    noise = sim.NOISE[level][2]
    devs = [ct.make_dev() for _ in range(n_dev)]
    enr = [np.array([ct.respond(d, PATHS[i], level, 0.0, False, osc, noisy=False) for i in range(64)]) for d in devs]
    if osc:
        prof = [np.array([smooth(np.std([ct.respond(d, PATHS[i], level, 0.0, False, True, noisy=False, alpha_rand=True)
                                         for _ in range(16)], axis=0, ddof=1)) for i in range(64)]) for d in devs]
    else:
        prof = [np.zeros((64, G.size)) for _ in devs]
    chal = lambda: rng.choice(np.arange(1, 64), K, replace=False)
    gen, imp = [], []
    for d, e, p in zip(devs, enr, prof):
        for _ in range(n_reps):
            c = chal()
            gen.append(feats(e, p, reads(d, c, level, osc), c))
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        c = chal()
        imp.append(feats(enr[a], prof[a], reads(devs[b], c, level, osc), c))
    atk = {k: [] for k in ("partial", "full", "lin flat", "pair flat", "lin prop", "pair prop", "pair learned")}
    if n_rep:
        ratios = []                                   # attacker's estimate of the typical relative wobble
        for _ in range(15):
            d, i = devs[rng.integers(n_dev)], rng.integers(1, 64)
            rr = reads(d, [i], level, osc, 6)[i]
            m = rr.mean(0)
            ratios.append(np.median(rr.std(0, ddof=1)[m > 0.4] / m[m > 0.4]) if (m > 0.4).any() else 0.0)
        cmod = float(np.median(ratios))
        for _ in range(n_rep):
            k = rng.integers(n_dev)
            c, old = chal(), chal()
            rec = reads(devs[k], old, level, osc)
            near = lambda i: min(old, key=lambda o: (PATHS[o] != PATHS[i]).sum() + rng.random() * 0.1)
            atk["partial"].append(feats(enr[k], prof[k], {i: rec[near(i)] for i in c}, c))
            atk["full"].append(feats(enr[k], prof[k], reads(devs[k], range(1, 64), level, osc), c))
            for tag, n_obs, pw in (("lin", 12, False), ("pair", 40, True)):
                pred = ct.model_attack(devs[k], level, (False, osc, False), n_obs, pw, c)
                flat = {i: np.array([pred[i] + rng.normal(0, noise, G.size) for _ in range(R)]) for i in c}
                prop = {i: np.array([pred[i] * np.exp(cmod * gn.smooth_field() / 0.9) + rng.normal(0, noise, G.size)
                                     for _ in range(R)]) for i in c}
                atk[f"{tag} flat"].append(feats(enr[k], prof[k], flat, c))
                atk[f"{tag} prop"].append(feats(enr[k], prof[k], prop, c))
            atk["pair learned"].append(feats(enr[k], prof[k], learned_attack(devs[k], level, osc, c), c))
    return np.array(gen), np.array(imp), {a: np.array(v) for a, v in atk.items()}


def evaluate(tr, te, cols):
    mu, sd, w = fit(tr[0][:, cols], tr[1][:, cols])
    f = lambda x: ((x[:, cols] - mu) / sd) @ w
    thr = np.quantile(f(tr[0]), 0.05)
    return (f(te[0]) < thr).mean(), (f(te[1]) >= thr).mean(), {a: (f(v) >= thr).mean() for a, v in te[2].items()}


if __name__ == "__main__":
    level = sys.argv[1] if len(sys.argv) > 1 else "high"
    variant = sys.argv[2] if len(sys.argv) > 2 else "C"
    osc = variant == "C"
    print(f"noise = {level}; {K} paths x {R} reads per verification; node oscillation spread OSC = {ct.OSC}; "
          f"threshold = 5th percentile of training genuine scores\n")
    tr, te = collect(level, osc), collect(level, osc, n_rep=N_REP)
    rows = [("A: no oscillation, mean features", [0, 1])] if not osc else \
           [("C: mean features only", [0, 1]), ("C: mean + envelope wobble check", [0, 1, 2, 3]),
            ("C: mean + relative wobble check", [0, 1, 4, 5]), ("C: relative wobble check only", [4, 5])]
    hdr = ("partial", "full", "lin flat", "pair flat", "lin prop", "pair prop", "pair learned")
    print(f"  {'verifier':<36} {'FRR':>6} {'FAR':>6} | " + " ".join(f"{h:>12}" if h == 'pair learned' else f"{h:>9}" for h in hdr))
    for name, cols in rows:
        frr, far, a = evaluate(tr, te, cols)
        print(f"  {name:<36} {frr:>6.2%} {far:>6.2%} | " + " ".join(f"{a[h]:>12.2%}" if h == "pair learned" else f"{a[h]:>9.2%}" for h in hdr), flush=True)
