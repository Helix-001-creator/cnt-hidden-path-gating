"""
cnt_quantum_gating.py - twin-partner gating for the quantum membrane design.   QGVERSION 1.0

Builds on cnt_quantum_attack.py (same speckle verifier, same tomography attacker, same invented parameters).

Device model: the membrane plus the 6-node switched chain gives a path-dependent unitary
        U(b) = A_5^{b5} ... A_0^{b0} M          b = 6 switch bits (one of 63 non-trivial paths per round),
with M and the six node unitaries A_j independent Haar-random N x N matrices. The verifier checks the returned photon
against |U(b) psi|^2 for the path b used in that round (a fresh random path each round).

Two access regimes for an outsider who holds the device or can talk to it:
  OPEN  : the path bits are sent to the device as a classical challenge, so anyone probing or imitating it sees b.
  GATED : the path is chosen inside the device by an RNG that is synchronised only with the matched verifier-side twin
          chain (a shared secret sequence); b is never transmitted. The twin knows b; an outsider does not.

Attackers (all learn from chosen single-photon probes, as in cnt_quantum_attack.py):
  learned clone : tomography of U(0)=M and of the six single-node settings A_j M (7 settings, s shots per probe state),
                  then composes U_hat(b) for any path. Worst case for the defender: the row-phase gauge of each setting
                  is aligned to the truth for free, and each estimate is projected to the nearest unitary.
  perfect clone : knows every U(b) exactly (the limit of any amount of probing).
  revealed vs hidden: in OPEN the clone is told b each round; in GATED it must guess b (uniform over the 63 paths).
A learner who probes a GATED device would only see photons routed through unknown random paths, so it can learn no more
than the perfect clone already knows: the perfect clone with a hidden path bounds every GATED attacker.

Run:  python3 cnt_quantum_gating.py
"""
import hashlib
import os
import json
import numpy as np
import cnt_quantum_attack as qa

QGVERSION = "1.0"
QGCONFIG = dict(n_modes=16, rounds=256, n_att=600, devices=2, s_grid=[100, 400, 1600, 6400],
                probe_caps=[100_000, 1_000_000], seed=20261202, base=qa.QAFINGERPRINT)
QGFINGERPRINT = hashlib.sha256(json.dumps(QGCONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "quantum_gating_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
PATHS = [[(p >> j) & 1 for j in range(6)] for p in range(64)]


def U_of(M, A, bits):
    U = M
    for j in range(6):
        if bits[j]:
            U = A[j] @ U
    return U


def all_paths(M, A):
    return np.array([U_of(M, A, PATHS[i]) for i in range(64)])


def learn_structure(M, A, s, rng):
    def est(U):
        Uh, q = qa.tomography(U, s, rng)
        Uh = Uh * np.exp(-1j * np.angle((np.conj(U) * Uh).sum(1)))[:, None]      # free gauge alignment (worst case)
        u, _, vh = np.linalg.svd(Uh)
        return u @ vh, q
    Uh0, q_tot = est(M)
    Ahat = []
    for j in range(6):
        Uj, q = est(A[j] @ M)
        q_tot += q
        Ahat.append(Uj @ Uh0.conj().T)
    return all_paths(Uh0, Ahat), q_tot


def quality(Us, Uh, rng, n_paths=8, n=300):
    out = []
    for i in rng.choice(np.arange(1, 64), n_paths, replace=False):
        psi = qa.rand_states(n, Us.shape[1], rng)
        P = np.abs(psi @ Us[i].T) ** 2
        Q = np.abs(psi @ Uh[i].T) ** 2
        Q = Q / Q.sum(1, keepdims=True)
        out.append(np.mean(np.sqrt(P * Q).sum(1) ** 2))
    return float(np.mean(out))


def apply_paths(Us, psi, b):
    amp = np.zeros_like(psi)
    for p in np.unique(b):
        m = b == p
        amp[m] = psi[m] @ Us[p].T
    return amp


def totals(kind, Us, M_rounds, n_att, rng, Uh=None):
    c = qa.QACONFIG
    N = Us.shape[1]
    B = n_att * M_rounds
    b = rng.integers(1, 64, B)
    psi = qa.rand_states(B, N, rng)
    amp = apply_paths(Us, psi, b)
    Pexp = np.abs(amp) ** 2
    if kind == "genuine":
        d = np.clip(c["drift"] * rng.exponential(1.0, (B, 1)), 0, 1)
        Pact = np.abs(np.sqrt(1 - d) * amp + np.sqrt(d) * qa.rand_states(B, N, rng)) ** 2
    elif kind == "clone_open":                      # path revealed to the clone
        Pact = np.abs(apply_paths(Uh, psi, b)) ** 2
    else:                                           # clone_gated: the clone must guess the hidden path
        Pact = np.abs(apply_paths(Uh, psi, rng.integers(1, 64, B))) ** 2
    Pact = Pact / Pact.sum(1, keepdims=True)
    detect = rng.random(B) < c["eta"]
    dark = (~detect) & (rng.random(B) < c["dark"])
    k = np.where(dark, rng.integers(0, N, B), qa.sample_ports(Pact, rng))
    score = np.log(N * Pexp[np.arange(B), k] + c["rho"])
    return np.where(detect | dark, score, 0.0).reshape(n_att, M_rounds).sum(1)


def run():
    c = QGCONFIG
    N, M = c["n_modes"], c["rounds"]
    rng = np.random.default_rng(c["seed"])
    print(f"cnt_quantum_gating v{QGVERSION}, fingerprint {QGFINGERPRINT}; N={N} modes, {M} rounds per verification, "
          f"{c['n_att']} attempts per cell, {c['devices']} devices; eta={qa.QACONFIG['eta']}, drift={qa.QACONFIG['drift']}\n")
    rows = {s: dict(q=[], B=[], open=[], gated=[]) for s in c["s_grid"]}
    ref = dict(genuine=[], oracle_open=[], oracle_gated=[])
    for _ in range(c["devices"]):
        Mm = qa.haar_unitary(N, rng)
        A = [qa.haar_unitary(N, rng) for _ in range(6)]
        Us = all_paths(Mm, A)
        T = np.quantile(totals("genuine", Us, M, 2 * c["n_att"], rng), qa.QACONFIG["threshold_frr"])
        ref["genuine"].append(float((totals("genuine", Us, M, c["n_att"], rng) >= T).mean()))
        ref["oracle_open"].append(float((totals("clone_open", Us, M, c["n_att"], rng, Us) >= T).mean()))
        ref["oracle_gated"].append(float((totals("clone_gated", Us, M, c["n_att"], rng, Us) >= T).mean()))
        for s in c["s_grid"]:
            Uh, q = learn_structure(Mm, A, s, rng)
            rows[s]["q"].append(q)
            rows[s]["B"].append(quality(Us, Uh, rng))
            rows[s]["open"].append(float((totals("clone_open", Us, M, c["n_att"], rng, Uh) >= T).mean()))
            rows[s]["gated"].append(float((totals("clone_gated", Us, M, c["n_att"], rng, Uh) >= T).mean()))
    print(f"genuine users pass {np.mean(ref['genuine']):.1%} (threshold = 5th percentile of genuine totals)")
    print(f"perfect-knowledge clone (all 63 paths known exactly): path revealed -> {np.mean(ref['oracle_open']):.1%} accepted, "
          f"path hidden -> {np.mean(ref['oracle_gated']):.2%} accepted\n")
    print(f"  {'probes used':>12} | {'clone quality':>13} | {'OPEN (path revealed)':>21} | {'GATED (path hidden)':>20}")
    out = {}
    for s in c["s_grid"]:
        r = rows[s]
        print(f"  {int(np.mean(r['q'])):>12,} | {np.mean(r['B']):>13.2f} | {np.mean(r['open']):>21.1%} | {np.mean(r['gated']):>20.2%}")
        out[str(int(np.mean(r['q'])))] = dict(quality=float(np.mean(r["B"])), open=float(np.mean(r["open"])),
                                              gated=float(np.mean(r["gated"])))
    qs = np.array([np.mean(rows[s]["q"]) for s in c["s_grid"]])
    acc = np.array([np.mean(rows[s]["open"]) for s in c["s_grid"]])
    need = float(np.exp(np.interp(0.5, acc, np.log(qs)))) if acc.max() >= 0.5 else None
    print(f"\n  OPEN device: ~{need:,.0f} chosen probes for a learned clone to be accepted half the time"
          if need else "\n  OPEN device: 50% acceptance not reached within the probe grid")
    for cap in c["probe_caps"]:
        a = float(np.interp(np.log(cap), np.log(qs), acc, left=acc[0], right=acc[-1]))
        print(f"  with a device-side probe cap of {cap:,}: OPEN learned clone accepted ~{a:.0%} (interpolated)")
    json.dump(dict(version=QGVERSION, fingerprint=QGFINGERPRINT, config=c, genuine=float(np.mean(ref["genuine"])),
                   oracle_open=float(np.mean(ref["oracle_open"])), oracle_gated=float(np.mean(ref["oracle_gated"])),
                   learned=out, open_probes_for_50pct=need), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
