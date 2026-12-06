"""
cnt_node_correlation.py - does the hidden-path gate survive nodes that scramble only weakly?   NCVERSION 1.0

The gating study (cnt_quantum_gating.py) used Haar-random node unitaries, so a wrong path guess produced an unrelated
response. Real node filters scramble less, so paths that differ by one node may give similar outputs and a clone that
cannot see the path could still pass. This script makes node strength a dial.

Node model: A_j = exp(i * kappa * H_j) with H_j a random Hermitian matrix scaled to unit spectral radius.
  kappa small -> the node barely changes a photon (weak scrambler); kappa >= ~4 -> strong mixing; "Haar" = the old model.
Device: U(b) = A_5^{b5} ... A_0^{b0} M, with M a Haar-random membrane, path b = one of 63 non-trivial settings.

Clone attackers that know EVERY U(b) exactly but cannot see the hidden path (the limit of any amount of probing):
  uniform guess : apply U(b') for a freshly guessed path b' each round (the gating study's attacker)
  best fixed    : always apply the single path most similar, on average, to all the others
  centroid      : apply the unitary nearest to the average of all 63 path unitaries (the best single linear stand-in)
Verifier, rounds, efficiency, drift and threshold rule are those of cnt_quantum_attack.py / cnt_quantum_gating.py.
Path similarity uses the exact Haar-state formula  E|<psi|V|psi>|^2 = (|tr V|^2 + N) / (N (N + 1))  for unitary V.

Run:  python3 cnt_node_correlation.py
"""
import hashlib
import os
import json
import numpy as np
import cnt_quantum_attack as qa
import cnt_quantum_gating as qg

NCVERSION = "1.0"
NCCONFIG = dict(n_modes=16, rounds=256, n_att=600, devices=2, kappas=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0, "haar"],
                seed=20261204, base=qa.QAFINGERPRINT)
NCFINGERPRINT = hashlib.sha256(json.dumps(NCCONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "node_correlation_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
HAMMING = np.array([[bin(p ^ q).count("1") for q in range(64)] for p in range(64)])


def node(N, kappa, rng):
    if kappa == "haar":
        return qa.haar_unitary(N, rng)
    G = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) / np.sqrt(2 * N)
    H = (G + G.conj().T) / np.sqrt(2) / 2.0
    w, V = np.linalg.eigh(H)
    return (V * np.exp(1j * kappa * w)) @ V.conj().T


def similarity(Us):
    """F[p, q] = E_psi |<U_p psi | U_q psi>|^2 for Haar-random psi (exact)."""
    N = Us.shape[1]
    T = np.einsum("pji,qjk->pqik", Us.conj(), Us)            # U_p^dagger U_q
    tr = np.trace(T, axis1=2, axis2=3)
    return (np.abs(tr) ** 2 + N) / (N * (N + 1))


def polar(W):
    u, _, vh = np.linalg.svd(W)
    return u @ vh


def run():
    c = NCCONFIG
    N, M = c["n_modes"], c["rounds"]
    rng = np.random.default_rng(c["seed"])
    print(f"cnt_node_correlation v{NCVERSION}, fingerprint {NCFINGERPRINT}; N={N} modes, {M} rounds, {c['n_att']} attempts per cell, "
          f"{c['devices']} devices; threshold = 5th percentile of genuine totals\n")
    print("Clone that knows every path exactly but cannot see the hidden one (accepted share; genuine users ~96%):")
    print(f"  {'node strength':>13} | {'one node leaves a photon unchanged':>34} | {'path similarity by Hamming distance 1..6':>42} "
          f"| {'uniform guess':>13} {'best fixed':>10} {'centroid':>9}")
    out = {}
    for kappa in c["kappas"]:
        fn, sim_d, acc = [], [], {"uniform": [], "fixed": [], "centroid": []}
        for _ in range(c["devices"]):
            Mm = qa.haar_unitary(N, rng)
            A = [node(N, kappa, rng) for _ in range(6)]
            Us = qg.all_paths(Mm, A)
            fn.append(float(np.mean([(np.abs(np.trace(a)) ** 2 + N) / (N * (N + 1)) for a in A])))
            F = similarity(Us)
            sim_d.append([float(F[1:, 1:][HAMMING[1:, 1:] == d].mean()) for d in range(1, 7)])
            T = np.quantile(qg.totals("genuine", Us, M, 2 * c["n_att"], rng), qa.QACONFIG["threshold_frr"])
            best = int(np.argmax(F[1:, 1:].mean(1))) + 1
            W = polar(Us[1:].mean(0))
            acc["uniform"].append(float((qg.totals("clone_gated", Us, M, c["n_att"], rng, Us) >= T).mean()))
            acc["fixed"].append(float((qg.totals("clone_open", Us, M, c["n_att"], rng, np.repeat(Us[best][None], 64, 0)) >= T).mean()))
            acc["centroid"].append(float((qg.totals("clone_open", Us, M, c["n_att"], rng, np.repeat(W[None], 64, 0)) >= T).mean()))
        label = "Haar (old model)" if kappa == "haar" else f"kappa = {kappa}"
        sd = np.mean(sim_d, axis=0)
        print(f"  {label:>13} | {np.mean(fn):>34.2f} | " + " ".join(f"{x:>6.2f}" for x in sd)
              + f" | {np.mean(acc['uniform']):>13.2%} {np.mean(acc['fixed']):>10.2%} {np.mean(acc['centroid']):>9.2%}")
        out[str(kappa)] = dict(node_unchanged=float(np.mean(fn)), similarity_by_distance=[float(x) for x in sd],
                               uniform=float(np.mean(acc["uniform"])), best_fixed=float(np.mean(acc["fixed"])),
                               centroid=float(np.mean(acc["centroid"])))
    safe = [k for k in c["kappas"] if k != "haar" and max(out[str(k)]["uniform"], out[str(k)]["best_fixed"], out[str(k)]["centroid"]) < 0.01]
    print("\n  weakest node strength where the best of the three clones stays under 1% accepted: "
          + (f"kappa = {safe[0]}" if safe else "none in the tested range"))
    json.dump(dict(version=NCVERSION, fingerprint=NCFINGERPRINT, config=c, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
