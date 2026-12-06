"""
Toy model: layered carbon-nanotube fingerprint, read by two passes.
  harmonics pass: radial breathing mode (RBM) spectrum, w ~ 248 / d  (cm^-1)
  light pass:     optical transitions, E ~ 0.82/d (semi) or 2.46/d (metallic) (eV)
Textbook scalings only. Real devices will differ; this shows the shape of the
trade-offs (noise, drift, layer count), not real-world performance.
"""
import numpy as np
from math import lgamma, log

rng = np.random.default_rng(1)

GRID_H = np.arange(100, 320, 1.0)      # cm^-1
GRID_L = np.arange(0.3, 3.3, 0.005)    # eV
SIG_H, SIG_L = 1.3, 0.02               # peak widths (sigma)
NOISE = {"low": (0.002, 0.0005, 0.02),
         "med": (0.005, 0.002, 0.05),
         "high": (0.010, 0.004, 0.10)}  # (global drift, per-peak jitter, baseline noise)


def make_device(L):
    d = np.clip(rng.normal(1.4, 0.25, L), 0.8, 2.4)   # diameters, nm
    metallic = rng.random(L) < 1 / 3
    return 248.0 / d, np.where(metallic, 2.46, 0.82) / d


def read(pos, grid, sig, drift, jit, noise):
    p = pos * (1 + rng.normal(0, drift)) * (1 + rng.normal(0, jit, pos.size))
    amp = np.clip(1 + rng.normal(0, 0.2, pos.size), 0.2, None)
    s = (amp * np.exp(-0.5 * ((grid[:, None] - p[None, :]) / sig) ** 2)).sum(1)
    return s + rng.normal(0, noise * s.max(), grid.size)


def score(ref, test, grid):
    """Best correlation over a small global rescale (verifier corrects drift)."""
    best = -1.0
    for s in np.linspace(0.97, 1.03, 25):
        t = np.interp(grid * s, grid, test)
        best = max(best, np.corrcoef(ref, t)[0, 1])
    return best


def eer(gen, imp):
    ts = np.unique(np.concatenate([gen, imp]))
    far = np.array([(imp >= t).mean() for t in ts])
    frr = np.array([(gen < t).mean() for t in ts])
    i = np.argmin(np.abs(far - frr))
    return (far[i] + frr[i]) / 2


def bits_estimate(L):
    """Upper bound: distinguishable RBM positions (bin = FWHM), order-free."""
    w = 248.0 / np.clip(rng.normal(1.4, 0.25, 100000), 0.8, 2.4)
    span = np.percentile(w, 95) - np.percentile(w, 5)
    B = span / (2.355 * SIG_H)
    return (lgamma(B + L) - lgamma(L + 1) - lgamma(B)) / log(2)


def run(L, level, n_dev=80, reads=3, n_imp=1500):
    drift, jit, noise = NOISE[level]
    devs = [make_device(L) for _ in range(n_dev)]
    enrol = [(read(h, GRID_H, SIG_H, 0, jit, noise),
              read(l, GRID_L, SIG_L, 0, jit, noise)) for h, l in devs]
    gh, gl = [], []
    for (h, l), (eh, el) in zip(devs, enrol):
        for _ in range(reads):
            gh.append(score(eh, read(h, GRID_H, SIG_H, drift, jit, noise), GRID_H))
            gl.append(score(el, read(l, GRID_L, SIG_L, drift, jit, noise), GRID_L))
    ih, il = [], []
    for _ in range(n_imp):
        a, b = rng.choice(n_dev, 2, replace=False)
        h, l = devs[b]
        ih.append(score(enrol[a][0], read(h, GRID_H, SIG_H, drift, jit, noise), GRID_H))
        il.append(score(enrol[a][1], read(l, GRID_L, SIG_L, drift, jit, noise), GRID_L))
    gh, gl, ih, il = map(np.array, (gh, gl, ih, il))
    gf, imf = (gh + gl) / 2, (ih + il) / 2
    dprime = (gf.mean() - imf.mean()) / np.sqrt(0.5 * (gf.var() + imf.var()))
    return (eer(gh, ih), eer(gl, il), eer(gf, imf), dprime,
            np.corrcoef(ih, il)[0, 1])


if __name__ == "__main__":
    print(f"{'layers':>6} {'noise':>5} | {'EER harm':>9} {'EER light':>9} {'EER fused':>9} "
          f"| {'d-prime':>7} {'imp corr(h,l)':>13} | {'~bits (RBM, ideal)':>18}")
    print("-" * 94)
    for L in (24, 96, 192):
        bits = bits_estimate(L)
        for level in ("low", "med", "high"):
            e1, e2, ef, dp, c = run(L, level)
            print(f"{L:>6} {level:>5} | {e1:>9.2%} {e2:>9.2%} {ef:>9.2%} "
                  f"| {dp:>7.2f} {c:>13.2f} | {bits:>18.0f}")
