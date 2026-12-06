"""
cnt_quantum_attack.py - chosen-challenge quantum emulation attacker for the membrane design.   QAVERSION 1.0

Closes the gap flagged in the literature check: an attacker who can QUERY the device with probes of their own choosing
(the prover is a physical object, so whoever holds it can send it photons) can learn its transformation, then build an
emulator that applies the learned transformation to any incoming challenge photon without ever knowing the challenge.

Model (toy, invented parameters; independent of the locked classical harness cnt_core v1.1):
  Device   : Haar-random N x N unitary U on N spatial modes (the elastic membrane + node chain at one fixed setting).
  Verifier : sends a fresh random single-photon wavefront psi each round and records where the photon lands. It
             knows U, so it expects intensities P = |U psi|^2 (a speckle pattern). Each round: with probability eta a
             photon is detected at a port k drawn from the response; otherwise a dark count (probability `dark`) fires
             at a random port. Round score = log(N * P_k + rho) (a speckle likelihood score, phase-insensitive);
             undetected rounds score 0. A verification = M rounds; accept if the total score >= T, T = 5th percentile
             of training genuine totals (same rule as the locked protocol).
  Attackers (what returns the photon, i.e. where it lands):
    impostor        : a different device
    measure+resend  : knows U perfectly, measures the incoming photon in the mode basis once, resends U|estimate>
    learned clone   : chosen-challenge tomography with q single-photon queries -> estimate U_hat, then applies U_hat to
                      the incoming photon (a perfect emulator: worst case for the defender, hardware limits ignored)
  Tomography (chosen probes, one photon = one query): s shots for each of the N mode-basis states, plus for R = 4
             reference modes r and every other mode j the two superpositions (e_j + e_r)/sqrt2 and (e_j + i e_r)/sqrt2.
             Intensities give |U_kj|^2 and U_kj * conj(U_kr); per output row the best-seen reference fixes the gauge.
             Total queries q = s * (N + 2R(N-1)). Row phases are unobservable from intensities and irrelevant to an
             intensity verifier, so U_hat is only learned up to a per-row phase.
  Clone quality B = mean over random psi of (sum_k sqrt(P_k Q_k))^2, P = true output intensities, Q = clone's
             (1 = perfect; ~0.62 for an unrelated device).

Run:  python3 cnt_quantum_attack.py
"""
import hashlib
import os
import json
import numpy as np

QAVERSION = "1.0"
QACONFIG = dict(eta=0.25, dark=0.02, drift=0.06, rho=0.1, rounds=64, refs=4, n_att=800,
                tomo_n_grid=[8, 16, 32], tomo_s_grid=[25, 100, 400, 1600, 6400], tomo_devices=4,
                verify_n=[16, 32], verify_devices=2, rounds_alt=256, threshold_frr=0.05, seed=20261201)
QAFINGERPRINT = hashlib.sha256(json.dumps(QACONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "quantum_attack_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
def haar_unitary(N, rng):
    z = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def rand_states(B, N, rng):
    v = rng.normal(size=(B, N)) + 1j * rng.normal(size=(B, N))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def tomography(U, s, rng, refs=QACONFIG["refs"]):
    N = U.shape[0]
    R = min(refs, N)
    I = np.eye(N, dtype=complex)

    def freq(psi_in):
        P = np.abs(U @ psi_in) ** 2
        return rng.multinomial(s, P / P.sum()) / s

    A = np.array([freq(I[:, j]) for j in range(N)]).T                     # A[k, j] ~ |U_kj|^2
    Z = np.zeros((R, N, N), complex)                                       # Z[r][k, j] ~ U_kj conj(U_kr)
    for r in range(R):
        for j in range(N):
            if j == r:
                continue
            p0 = freq((I[:, j] + I[:, r]) / np.sqrt(2))
            p1 = freq((I[:, j] + 1j * I[:, r]) / np.sqrt(2))
            base = (A[:, j] + A[:, r]) / 2
            Z[r][:, j] = (p0 - base) + 1j * (p1 - base)
    rstar = A[:, :R].argmax(axis=1)
    Uh = np.zeros((N, N), complex)
    for k in range(N):
        r = rstar[k]
        ur = np.sqrt(max(A[k, r], 1e-12))
        Uh[k, :] = Z[r][k, :] / ur
        Uh[k, r] = ur
    return Uh, s * (N + 2 * R * (N - 1))


def quality(U, Uh, rng, n=400):
    psi = rand_states(n, U.shape[0], rng)
    P = np.abs(psi @ U.T) ** 2
    Q = np.abs(psi @ Uh.T) ** 2
    Q = Q / Q.sum(1, keepdims=True)
    return float(np.mean(np.sqrt(P * Q).sum(1) ** 2))


def sample_ports(P, rng):
    c = P.cumsum(1)
    return np.minimum((rng.random((P.shape[0], 1)) > c).sum(1), P.shape[1] - 1)


def totals(kind, U, M, n_att, rng, Uh=None):
    c = QACONFIG
    N = U.shape[0]
    B = n_att * M
    psi = rand_states(B, N, rng)
    Pexp = np.abs(psi @ U.T) ** 2
    if kind == "genuine":
        d = np.clip(c["drift"] * rng.exponential(1.0, (B, 1)), 0, 1)
        Pact = np.abs(np.sqrt(1 - d) * (psi @ U.T) + np.sqrt(d) * rand_states(B, N, rng)) ** 2
    elif kind == "impostor":
        Pact = np.abs(psi @ haar_unitary(N, rng).T) ** 2
    elif kind == "resend":
        k0 = sample_ports(np.abs(psi) ** 2, rng)
        Pact = np.abs(U[:, k0].T) ** 2
    else:
        Pact = np.abs(psi @ Uh.T) ** 2
    Pact = Pact / Pact.sum(1, keepdims=True)
    detect = rng.random(B) < c["eta"]
    dark = (~detect) & (rng.random(B) < c["dark"])
    k = np.where(dark, rng.integers(0, N, B), sample_ports(Pact, rng))
    score = np.log(N * Pexp[np.arange(B), k] + c["rho"])
    return np.where(detect | dark, score, 0.0).reshape(n_att, M).sum(1)


def threshold(U, M, rng):
    return np.quantile(totals("genuine", U, M, 2 * QACONFIG["n_att"], rng), QACONFIG["threshold_frr"])


def run():
    c = QACONFIG
    rng = np.random.default_rng(c["seed"])
    out = {}

    print(f"cnt_quantum_attack v{QAVERSION}, fingerprint {QAFINGERPRINT}; eta={c['eta']}, dark={c['dark']}, drift={c['drift']}, "
          f"{c['rounds']} rounds, {c['n_att']} attempts per cell\n")
    print("A) How many chosen single-photon queries does it take to learn the device? (clone quality B, 1 = perfect)")
    print(f"  {'N modes':>7} | " + "  ".join(f"q={'' if True else ''}{c['tomo_s_grid'][i]:>5}/state" for i in range(len(c['tomo_s_grid']))))
    q_need = {}
    for N in c["tomo_n_grid"]:
        rows = []
        for s in c["tomo_s_grid"]:
            qs, bs = [], []
            for _ in range(c["tomo_devices"]):
                U = haar_unitary(N, rng)
                Uh, q = tomography(U, s, rng)
                bs.append(quality(U, Uh, rng))
            rows.append((q, float(np.mean(bs))))
        out[f"tomo_N{N}"] = rows
        print(f"  {N:>7} | " + "  ".join(f"{b:>5.2f}(q={q:>8,})" for q, b in rows))
        qs, bs = np.array([r[0] for r in rows], float), np.array([r[1] for r in rows])
        q_need[N] = float(np.exp(np.interp(0.9, bs, np.log(qs)))) if bs.max() >= 0.9 else None
    ns = [n for n in q_need if q_need[n]]
    alpha = np.polyfit(np.log(ns), np.log([q_need[n] for n in ns]), 1)[0] if len(ns) >= 2 else float("nan")
    print(f"\n  queries to reach clone quality 0.9: " + ", ".join(f"N={n}: {q_need[n]:,.0f}" for n in ns)
          + f"   (fitted growth ~ N^{alpha:.2f})")
    for N in (256, 1024):
        est = q_need[ns[-1]] * (N / ns[-1]) ** alpha
        print(f"  extrapolated, N={N}: ~{est:,.2e} queries   (information-theory floor ~ 4*N^2/log2(N) = {4 * N * N / np.log2(N):,.2e})")
    out["queries_for_B0.9"] = {str(k): v for k, v in q_need.items()}
    out["growth_exponent"] = float(alpha)

    print("\nB) Does the learned clone pass the verifier?  (accept rates, threshold = 5th percentile of genuine totals)")
    for N in c["verify_n"]:
        for M in (c["rounds"], c["rounds_alt"]):
            acc = {"impostor": [], "resend": []}
            gens = []
            clone = {s: [] for s in c["tomo_s_grid"]}
            qmap = {}
            for _ in range(c["verify_devices"]):
                U = haar_unitary(N, rng)
                T = threshold(U, M, rng)
                gens.append(float((totals("genuine", U, M, c["n_att"], rng) >= T).mean()))
                for kind in acc:
                    acc[kind].append(float((totals(kind, U, M, c["n_att"], rng) >= T).mean()))
                for s in c["tomo_s_grid"]:
                    Uh, q = tomography(U, s, rng)
                    qmap[s] = q
                    clone[s].append(float((totals("clone", U, M, c["n_att"], rng, Uh) >= T).mean()))
            line = "  ".join(f"q={qmap[s]:>8,}: {np.mean(clone[s]):>5.0%}" for s in c["tomo_s_grid"])
            print(f"  N={N:>2}, {M:>3} rounds | genuine pass {np.mean(gens):.1%} | impostor {np.mean(acc['impostor']):.2%}, "
                  f"measure+resend {np.mean(acc['resend']):.2%} | learned clone -> {line}")
            out[f"verify_N{N}_M{M}"] = dict(genuine=float(np.mean(gens)), impostor=float(np.mean(acc["impostor"])), resend=float(np.mean(acc["resend"])),
                                            clone={str(qmap[s]): float(np.mean(clone[s])) for s in clone})
    json.dump(dict(version=QAVERSION, fingerprint=QAFINGERPRINT, config=QACONFIG, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
