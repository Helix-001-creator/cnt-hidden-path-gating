"""
Fusion-rule comparison at 64 layers (builds on cnt_lattice_sim.py).
Fusion rules are fitted on one device population and scored on a different one,
so the weights never see the data they are judged on.
"""
import numpy as np
import cnt_lattice_sim as sim

sim.NOISE["vhigh"] = (0.020, 0.008, 0.20)   # harsher level, so differences show up
L = 64


def collect(level, n_dev=100, reads=3, n_imp=3000):
    drift, jit, noise = sim.NOISE[level]
    devs = [sim.make_device(L) for _ in range(n_dev)]
    enrol = [(sim.read(h, sim.GRID_H, sim.SIG_H, 0, jit, noise),
              sim.read(l, sim.GRID_L, sim.SIG_L, 0, jit, noise)) for h, l in devs]
    gen, imp = [], []
    for (h, l), (eh, el) in zip(devs, enrol):
        for _ in range(reads):
            gen.append((sim.score(eh, sim.read(h, sim.GRID_H, sim.SIG_H, drift, jit, noise), sim.GRID_H),
                        sim.score(el, sim.read(l, sim.GRID_L, sim.SIG_L, drift, jit, noise), sim.GRID_L)))
    for _ in range(n_imp):
        a, b = sim.rng.choice(n_dev, 2, replace=False)
        h, l = devs[b]
        imp.append((sim.score(enrol[a][0], sim.read(h, sim.GRID_H, sim.SIG_H, drift, jit, noise), sim.GRID_H),
                    sim.score(enrol[a][1], sim.read(l, sim.GRID_L, sim.SIG_L, drift, jit, noise), sim.GRID_L)))
    return np.array(gen), np.array(imp)


def fit(gen, imp):
    mu_i, sd_i = imp.mean(0), imp.std(0)              # z-normalise vs impostors
    zg, zi = (gen - mu_i) / sd_i, (imp - mu_i) / sd_i
    cov = 0.5 * (np.cov(zg.T) + np.cov(zi.T))
    w = np.linalg.solve(cov, zg.mean(0) - zi.mean(0))  # Fisher / LDA weights
    return mu_i, sd_i, w / np.abs(w).sum()


def rules(x, mu_i, sd_i, w):
    z = (x - mu_i) / sd_i
    return {"harmonics only": x[:, 0],
            "light only": x[:, 1],
            "mean (naive)": x.mean(1),
            "both must pass (min of z)": z.min(1),
            "weighted (LDA)": z @ w}


if __name__ == "__main__":
    for level in ("med", "high", "vhigh"):
        tg, ti = collect(level)                 # training population
        mu_i, sd_i, w = fit(tg, ti)
        eg, ei = collect(level)                 # separate test population
        rg, ri = rules(eg, mu_i, sd_i, w), rules(ei, mu_i, sd_i, w)
        print(f"\n64 layers, noise={level}   (test: {len(eg)} genuine, {len(ei)} impostor; "
              f"LDA weights harm/light = {w[0]:.2f}/{w[1]:.2f}; "
              f"impostor corr(h,l) = {np.corrcoef(ei.T)[0, 1]:.2f})")
        for name in rg:
            print(f"  {name:<28} EER = {sim.eer(rg[name], ri[name]):6.2%}")
