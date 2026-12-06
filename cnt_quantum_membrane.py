"""
cnt_quantum_membrane.py - quantum-state challenge on an elastic scattering membrane (design 3).   QVERSION 1.0

Sits beside the locked classical harness (cnt_core.py v1.1, fingerprint 0323824adbd8) WITHOUT editing it. It uses the
same protocol rules: separate seeded training and test draws, threshold = 5th percentile of training genuine scores,
the same noise level names (med / high / vhigh), a fresh random challenge for every attempt. Its physics differs, so
read its numbers as a separate design study, not as a direct row in the classical head-to-head table.

Setup (toy model):
  * Verifier side (the twin / partner chain): a source that prepares a fresh random single-photon state in N spatial
    modes, applies the RNG-chosen path settings, and measures the returned photon by projecting it onto the state it
    expects, |phi> = U |psi>. It stores U (the enrolled transfer matrix of the membrane + device chain).
  * Prover: the membrane, an elastic scattering layer that applies the device-specific unitary U to the photon.
  * One verification = M independent rounds. Per round the verifier registers a "click" with probability
        p = eta * F + (1 - eta * F) * dark,     F = overlap between the returned state and |phi>,
    where eta is the end-to-end detection efficiency (loss) and dark is the false-click rate.
  * Accept if the number of clicks S >= T, with T = 5th percentile of training genuine counts.
Overlap F per round for each party (exact distributions, so no heavy vectors are needed):
  genuine           F = 1 - d_r      d_r = enrolment error + fluctuating drift (mean set by noise level)
  impostor / replay F ~ Beta(1, N-1)  the returned state is unrelated to |phi> (different membrane, or an old output)
  measure-and-resend F ~ Beta(2, N-1) attacker knows U perfectly but must measure the incoming photon once and
                      resend U|estimate>; measuring in a fixed basis gives the optimal single-copy estimate,
                      mean fidelity 2/(N+1)
  physical clone    F = F_c (minus the same fluctuation) an attacker who built hardware applying U to the incoming
                      photon with overall fidelity F_c. This is the limit case: they never need to know |psi>.
Not modelled: multi-photon rounds, correlated errors, the twin chain's RNG-synchronised handshake beyond setting the
path and measuring, photon-number-resolving detectors, side channels. All parameters are invented.

Run:  python3 cnt_quantum_membrane.py
"""
import hashlib
import os
import json
import numpy as np

QVERSION = "1.0"
QCONFIG = dict(eta=0.25, dark=0.02, enrol_err=0.02, drift=dict(med=0.03, high=0.06, vhigh=0.12),
               rounds=64, n_modes=[16, 256, 1024], clone_grid=[0.5, 0.7, 0.8, 0.9, 0.95],
               rounds_grid=[16, 32, 64, 128, 256], n_train=4000, n_test=4000, threshold_frr=0.05,
               seeds=dict(train=505, test=606))
QFINGERPRINT = hashlib.sha256(json.dumps(QCONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "quantum_membrane_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
def drift_draw(rng, n, M, level):
    d = QCONFIG["drift"][level]
    return np.clip(d * rng.exponential(1.0, (n, M)) + QCONFIG["enrol_err"], 0, 1), d + QCONFIG["enrol_err"]


def clicks(F, rng):
    p = QCONFIG["eta"] * F + (1 - QCONFIG["eta"] * F) * QCONFIG["dark"]
    return (rng.random(F.shape) < p).sum(axis=1)


def counts(kind, rng, n, M, level, N=256, Fc=0.9):
    if kind == "genuine":
        d, _ = drift_draw(rng, n, M, level)
        F = 1 - d
    elif kind == "impostor":
        F = rng.beta(1, N - 1, (n, M))
    elif kind == "resend":
        F = rng.beta(2, N - 1, (n, M))
    else:                                   # physical clone with overall fidelity Fc, same fluctuation as genuine
        d, dm = drift_draw(rng, n, M, level)
        F = np.clip(Fc - (d - dm), 0, 1)
    return clicks(F, rng)


def threshold(level, M):
    rng = np.random.default_rng(QCONFIG["seeds"]["train"] + M)
    s = counts("genuine", rng, QCONFIG["n_train"], M, level)
    return np.quantile(s, QCONFIG["threshold_frr"], method="lower")


def accept_rate(kind, level, M, **kw):
    rng = np.random.default_rng(QCONFIG["seeds"]["test"] + M)
    return float((counts(kind, rng, QCONFIG["n_test"], M, level, **kw) >= threshold(level, M)).mean())


def clone_needed(level, M, target=0.5):
    """Smallest overall clone fidelity F_c that gets accepted at least `target` of the time (bisection)."""
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if accept_rate("clone", level, M, Fc=mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


if __name__ == "__main__":
    M0 = QCONFIG["rounds"]
    print(f"quantum membrane v{QVERSION}, config fingerprint {QFINGERPRINT}; eta={QCONFIG['eta']}, dark={QCONFIG['dark']}; "
          f"{QCONFIG['n_test']} test attempts per cell; threshold = 5th percentile of training genuine counts\n")
    out = {}
    for level in ("med", "high", "vhigh"):
        print(f"noise = {level} (mean genuine overlap {1 - QCONFIG['drift'][level] - QCONFIG['enrol_err']:.2f}), {M0} rounds per verification")
        print(f"  {'modes N':>8} {'FRR':>6} | {'impostor':>9} {'replay':>7} {'measure+resend':>15} | challenge bits per round (rough)")
        res = out.setdefault(level, {})
        frr = 1 - accept_rate("genuine", level, M0)
        for N in QCONFIG["n_modes"]:
            a = {k: accept_rate(k, level, M0, N=N) for k in ("impostor", "resend")}
            bits = 2 * (N - 1) * np.log2(1 / 0.3)
            print(f"  {N:>8} {frr:>6.2%} | {a['impostor']:>9.3%} {a['impostor']:>7.3%} {a['resend']:>15.3%} | ~{bits:,.0f}")
            res[f"N={N}"] = dict(frr=frr, impostor=a["impostor"], resend=a["resend"])
        grid = QCONFIG["clone_grid"]
        print("  physical clone, acceptance by overall fidelity: " + "  ".join(
            f"F={f:.2f}: {accept_rate('clone', level, M0, Fc=f):.1%}" for f in grid))
        need = {M: clone_needed(level, M) for M in QCONFIG["rounds_grid"]}
        print("  clone fidelity needed for 50% acceptance, by rounds: " + "  ".join(f"{M}: {f:.2f}" for M, f in need.items()))
        res["clone"] = {str(f): accept_rate("clone", level, M0, Fc=f) for f in grid}
        res["clone_needed_for_50pct"] = {str(M): f for M, f in need.items()}
        print()
    json.dump(dict(qversion=QVERSION, fingerprint=QFINGERPRINT, config=QCONFIG, results=out), open(RESULTS, "w"), indent=1)
