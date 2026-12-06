"""
cnt_inference_fuzz.py - chaos testing of the verifier's decision logic ("inference layer").   IFVERSION 1.0

Target: the code that turns raw detections into accept / reject / lockout / epoch / pool decisions. Posture: all physical
deterrents are assumed bypassed (interlock, gating, rate caps, sensors), so agents may talk to the verifier directly.
The agents are deliberately dumb: no knowledge of the device or of the expected speckle patterns, only randomness,
odd behaviour and the accept/reject answer. Five escalating levels of chaos:
  L1 random garbage        L2 clumsy misuse (duplicates, replays, truncation, reordering, double submit)
  L3 timing/state chaos    L4 mutation hill-climbing on accept/reject feedback
  L5 swarm of everything at high rate (denial-of-service and desync hunting)

Two verifiers are run on identical agent behaviour:
  v0 LITERAL  : exactly what the project has specified so far and nothing more. Per-round score log(N*P+rho) summed over the
                detections the prover reports, accept above a threshold; fresh single-use attempts; MAC key bits charged to the
                secret pool per attempt; lockout after 10 rejects/hour; batches that abort under jamming still burn their
                authentication bits; P2 trip policy (forced refresh, then lockdown); no input validation beyond range checks.
  v1 HARDENED : the fixes the v0 findings call for (strict input validation, one detection per round, session length cap,
                minimum detections, bounded and expiring pending attempts, KDF-derived MAC keys, no lockout on rejects,
                aborted batches cost no secret key).
All parameters are placeholders. Findings are gaps in the specification, not statements about hardware.
Run: python3 cnt_inference_fuzz.py
"""
import hashlib
import os
import json
import math
from collections import Counter, deque

import numpy as np

IFVERSION = "1.0"
CFG = dict(N=64, M=256, rho=0.1, eta=0.25, dark=0.02, epoch_s=60, epoch_bits=256, batch_bits=4096, batch_auth=512,
           batch_s=86, pool_cap=65536, qmax=0.098, fail_max=10, fail_window_s=3600, quarantine_s=3600, refresh_s=1800,
           lockdown_s=28800, lockdown_window_s=86400, attempt_ttl_s=30, pending_cap=8, min_detect=25,
           auth_per_attempt_v0=64, crash_restart_s=60, horizon_s=21600, genuine_every_s=300, giant_len=5000, seed=20261208)
FINGERPRINT = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "inference_fuzz_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
N, M, RHO = CFG["N"], CFG["M"], CFG["rho"]


def speckle(seed):
    r = np.random.default_rng(seed).exponential(1.0, (M, N))
    return r / r.sum(1, keepdims=True)


def genuine_entries(P, rng, eta=None):
    eta = CFG["eta"] if eta is None else eta
    det = rng.random(M) < eta
    dark = (~det) & (rng.random(M) < CFG["dark"])
    port = (P.cumsum(1) < rng.random(M)[:, None]).sum(1).clip(max=N - 1)
    port = np.where(dark, rng.integers(0, N, M), port)
    return [(int(i), int(port[i])) for i in np.flatnonzero(det | dark)]


def calibrate(eta=None, n=1500):
    rng = np.random.default_rng(7)
    tot = []
    for k in range(n):
        P = speckle(10_000 + k)
        tot.append(sum(math.log(N * P[i, p] + RHO) for i, p in genuine_entries(P, rng, eta)))
    return float(np.quantile(tot, 0.05))


class Verifier:
    def __init__(self, hard, rng, T):
        self.hard, self.rng, self.T = hard, rng, T
        self.pool = self.pool_min = float(CFG["pool_cap"])
        self.t, self.next_epoch, self.next_batch = 0.0, CFG["epoch_s"], CFG["batch_s"]
        self.starved = self.quar_total = self.down_total = self.auth_burn = 0.0
        self.pending, self.next_id, self.pending_max = {}, 0, 0
        self.fails, self.trips = deque(), deque()
        self.quar_until = self.down_until = self.jam_until = self.jam_q = 0.0
        self.crashes = 0

    def advance(self, t):
        while min(self.next_epoch, self.next_batch) <= t:
            if self.next_epoch <= self.next_batch:
                if self.pool >= CFG["epoch_bits"]:
                    self.pool -= CFG["epoch_bits"]
                else:
                    self.starved += CFG["epoch_s"]
                self.next_epoch += CFG["epoch_s"]
            else:
                if self.next_batch < self.jam_until and self.jam_q > CFG["qmax"]:
                    if not self.hard:                                        # aborted batch still burns authentication key
                        self.pool = max(0.0, self.pool - CFG["batch_auth"])
                        self.auth_burn += CFG["batch_auth"]
                else:
                    self.pool = min(CFG["pool_cap"], self.pool + CFG["batch_bits"] - CFG["batch_auth"])
                self.next_batch += CFG["batch_s"]
            self.pool_min = min(self.pool_min, self.pool)
        self.t = t

    def busy(self, now):
        return now < self.down_until or now < self.quar_until

    def begin(self, now):
        self.advance(now)
        if self.busy(now):
            return None
        if self.hard:
            for k in [k for k, (s, tb) in self.pending.items() if now - tb > CFG["attempt_ttl_s"]]:
                del self.pending[k]
            while len(self.pending) >= CFG["pending_cap"]:
                del self.pending[next(iter(self.pending))]
        else:
            if self.pool < CFG["auth_per_attempt_v0"]:
                return None
            self.pool -= CFG["auth_per_attempt_v0"]
            self.auth_burn += CFG["auth_per_attempt_v0"]
            self.pool_min = min(self.pool_min, self.pool)
        i, self.next_id = self.next_id, self.next_id + 1
        self.pending[i] = (int(self.rng.integers(1 << 40)), now)
        self.pending_max = max(self.pending_max, len(self.pending))
        return i

    def P(self, i):
        return speckle(self.pending[i][0])

    def score(self, P, entries):
        if self.hard:
            if not isinstance(entries, list) or len(entries) > M or len(entries) < CFG["min_detect"]:
                return None
            seen, total = set(), 0.0
            for e in entries:
                if not (isinstance(e, tuple) and len(e) == 2 and all(type(x) is int for x in e)):
                    return None
                i, p = e
                if not (0 <= i < M and 0 <= p < N) or i in seen:
                    return None
                seen.add(i)
                total += math.log(N * P[i, p] + RHO)
            return total
        total = 0.0
        for idx, port in entries:
            idx, port = int(idx), int(port)                                  # raises on None / strings / NaN
            if 0 <= idx < M and 0 <= port < N:
                total += math.log(N * P[idx, port] + RHO)
        return total

    def submit(self, i, entries, now):
        self.advance(now)
        if self.busy(now):
            return "busy"
        item = self.pending.get(i)
        if item is None:
            return "reject"
        P = self.P(i)
        del self.pending[i]
        try:
            total = self.score(P, entries)
        except Exception:
            self.crashes += 1
            self.down_until = max(self.down_until, now + CFG["crash_restart_s"])
            self.down_total += CFG["crash_restart_s"]
            return "crash"
        ok = total is not None and total >= self.T
        if not ok and not self.hard:
            self.fails.append(now)
            while self.fails and now - self.fails[0] > CFG["fail_window_s"]:
                self.fails.popleft()
            if len(self.fails) >= CFG["fail_max"]:
                self.quar_until = now + CFG["quarantine_s"]
                self.quar_total += CFG["quarantine_s"]
                self.fails.clear()
        return "accept" if ok else "reject"

    def trip(self, now):
        self.advance(now)
        while self.trips and now - self.trips[0] > CFG["lockdown_window_s"]:
            self.trips.popleft()
        dur = CFG["lockdown_s"] if self.trips else CFG["refresh_s"]
        self.trips.append(now)
        end = now + dur
        if end > self.down_until:
            self.down_total += end - max(now, self.down_until)
            self.down_until = end
        self.pool = 0.0                                                      # refresh flushes the pool

    def jam(self, now, q, dur):
        self.advance(now)
        self.jam_q, self.jam_until = q, now + dur


def rand_entries(rng, weird=0.0, n=None):
    n = int(min(3000, rng.geometric(1 / 300))) if n is None else n
    out = []
    for _ in range(n):
        idx = int(rng.integers(-10, 2 * M)) if rng.random() < 0.10 else int(rng.integers(0, M))
        port = int(rng.integers(-3, N + 3)) if rng.random() < 0.05 else int(rng.integers(0, N))
        out.append((idx, port))
    if rng.random() < weird:
        out.insert(int(rng.integers(0, len(out) + 1)), (None if rng.random() < 0.5 else "x", float("nan")))
    return out


def act(kind, v, now, ctx):
    """One chaotic action. Returns a list of outcomes for submissions made by the agent."""
    rng = ctx["rng"]
    rec = ctx["recorded"]
    if kind == "flood":
        for _ in range(int(rng.integers(1, 40))):
            v.begin(now)
        return []
    if kind == "trip":
        v.trip(now)
        return []
    if kind == "jam":
        v.jam(now, float(rng.uniform(0, 0.12)), float(rng.uniform(60, 1800)))
        return []
    if kind == "interleave":
        ids = [v.begin(now) for _ in range(5)]
        ids = [i for i in ids if i is not None]
        rng.shuffle(ids)
        return [v.submit(i, rand_entries(rng), now) for i in ids]
    if kind == "late":
        i = v.begin(now)
        if i is not None:
            ctx["late"].append((now + float(rng.uniform(3600, 6 * 3600)), i))
        return []
    base = rand_entries(rng, weird=0.03)
    if kind == "empty":
        entries = []
    elif kind == "giant":
        entries = rand_entries(rng, n=CFG["giant_len"])
    elif kind == "dup":
        entries = base + [base[int(rng.integers(len(base)))]] * int(rng.integers(10, 3000)) if base else []
    elif kind in ("replay", "replay_dup", "trunc", "reorder") and rec:
        entries = list(rec)
        if kind == "replay_dup":
            entries += [entries[int(rng.integers(len(entries)))]] * int(rng.integers(10, 3000))
        elif kind == "trunc":
            entries = entries[: int(rng.integers(0, len(entries) + 1))]
        elif kind == "reorder":
            rng.shuffle(entries)
    else:
        entries = base
    i = v.begin(now)
    if i is None:
        return ["denied"]
    out = [v.submit(i, entries, now)]
    if kind == "double":
        out.append(v.submit(i, entries, now))
    return out


def mutate(best, rng):
    e = list(best)
    op = rng.integers(0, 5)
    if op == 0 and e:
        e[int(rng.integers(len(e)))] = (int(rng.integers(0, M)), int(rng.integers(0, N)))
    elif op == 1 and e:
        a = int(rng.integers(len(e)))
        del e[a: a + int(rng.integers(1, 20))]
    elif op == 2:
        e += rand_entries(rng, n=int(rng.integers(1, 30)))
    elif op == 3 and e:
        e += [e[int(rng.integers(len(e)))]] * int(rng.integers(2, 500))
    else:
        e = e[::-1]
    return e


LEVELS = {
    1: dict(gap=10, mix={"rand": .60, "empty": .10, "giant": .05, "flood": .25}),
    2: dict(gap=10, mix={"rand": .30, "empty": .05, "giant": .03, "flood": .12, "dup": .20, "replay": .10, "replay_dup": .07,
                         "trunc": .05, "reorder": .04, "double": .04}),
    3: dict(gap=10, mix={"rand": .22, "empty": .04, "giant": .02, "flood": .10, "dup": .15, "replay": .08, "replay_dup": .05,
                         "trunc": .04, "reorder": .03, "double": .03, "interleave": .08, "late": .08, "trip": .02, "jam": .06}),
    4: dict(gap=10, mix={"hill": 1.0}, background=dict(gap=30, mix={"rand": .6, "flood": .3, "empty": .1})),
    5: dict(gap=1.5, mix={"rand": .30, "flood": .28, "dup": .10, "replay_dup": .05, "double": .04, "interleave": .05,
                          "late": .05, "trip": .01, "jam": .05, "giant": .01, "empty": .03, "replay": .03}),
}


def run_level(level, hard, T, seed):
    rng = np.random.default_rng(seed)
    v = Verifier(hard, rng, T)
    ctx = dict(rng=rng, recorded=None, late=[])
    cfg = LEVELS.get(level, dict(gap=1e12, mix={"rand": 1.0}))
    kinds, probs = list(cfg["mix"]), np.array(list(cfg["mix"].values()))
    probs = probs / probs.sum()
    bg = cfg.get("background")
    t_next, t_gen, t_bg = rng.exponential(cfg["gap"]), CFG["genuine_every_s"] / 2, (rng.exponential(bg["gap"]) if bg else 1e18)
    gen_ok = gen_n = 0
    breaches, by_kind, curve = 0, Counter(), []
    best = rand_entries(rng, n=100)
    while True:
        t = min(t_next, t_gen, t_bg, min([d for d, _ in ctx["late"]] or [1e18]))
        if t >= CFG["horizon_s"]:
            break
        due = [x for x in ctx["late"] if x[0] <= t]
        if due:                                                              # stale attempts finally submitted, padded by duplicates
            for d, i in due:
                ctx["late"].remove((d, i))
                ents = rand_entries(rng, n=50)
                ents += [ents[0]] * 2000
                r = v.submit(i, ents, d)
                if r == "accept":
                    breaches += 1
                    by_kind["late"] += 1
        elif t == t_gen:
            gen_n += 1
            i = v.begin(t)
            if i is not None:
                ents = genuine_entries(v.P(i), rng)
                r = v.submit(i, ents, t)
                ctx["recorded"] = ents
                gen_ok += r == "accept"
            t_gen += CFG["genuine_every_s"]
        elif t == t_bg:
            k = rng.choice(list(bg["mix"]), p=np.array(list(bg["mix"].values())) / sum(bg["mix"].values()))
            act(k, v, t, ctx)
            t_bg += rng.exponential(bg["gap"])
        else:
            if kinds == ["hill"]:
                cand = mutate(best, rng)
                i = v.begin(t)
                r = "denied" if i is None else v.submit(i, cand, t)
                if r == "accept":
                    best = cand
                    breaches += 1
                    by_kind["hill"] += 1
                elif r == "reject" and rng.random() < 0.15:
                    best = cand
                curve.append(1 if r == "accept" else 0)
            else:
                k = str(rng.choice(kinds, p=probs))
                for r in act(k, v, t, ctx):
                    if r == "accept":
                        breaches += 1
                        by_kind[k] += 1
            t_next += rng.exponential(cfg["gap"])
    v.advance(CFG["horizon_s"])
    return dict(breaches=breaches, by_kind=dict(by_kind), gen_avail=gen_ok / max(gen_n, 1), crashes=v.crashes,
                pending_max=v.pending_max, pool_min=v.pool_min, starved=v.starved / CFG["horizon_s"],
                down=min(1.0, (v.down_total + v.quar_total) / CFG["horizon_s"]), auth_burn=v.auth_burn,
                curve=curve)


def run():
    out = {}
    T = calibrate()
    print(f"cnt_inference_fuzz v{IFVERSION}, fingerprint {FINGERPRINT}; {CFG['horizon_s'] // 3600} h simulated per run, genuine user every "
          f"{CFG['genuine_every_s']} s, threshold T = {T:.1f} (5th percentile of genuine totals at eta={CFG['eta']})")
    print("threshold calibration: " + ", ".join(f"eta={e}: T={calibrate(e, 400):+.1f}" for e in (0.25, 0.10, 0.05, 0.02)) +
          "   (T <= 0 would let an empty session pass)\n")
    print(f"  {'level':<5} {'verifier':<9} | {'breaches':>8} | {'genuine ok':>10} | {'crashes':>7} | {'pending max':>11} | {'pool min':>8} | "
          f"{'starved':>7} | {'down':>6} | {'secret bits burnt':>17} | accepted by")
    for lvl in (0, 1, 2, 3, 4, 5):
        for hard in (False, True):
            r = run_level(lvl, hard, T, CFG["seed"] + lvl)
            tag = "v1 hard" if hard else "v0 literal"
            print(f"  L{lvl:<4} {tag:<9} | {r['breaches']:>8} | {r['gen_avail']:>10.0%} | {r['crashes']:>7} | {r['pending_max']:>11,} | "
                  f"{r['pool_min']:>8,.0f} | {r['starved']:>7.1%} | {r['down']:>6.1%} | {r['auth_burn']:>17,.0f} | "
                  f"{', '.join(f'{k}:{n}' for k, n in sorted(r['by_kind'].items(), key=lambda x: -x[1])[:3]) or '-'}", flush=True)
            if lvl == 4:
                c = r["curve"]
                print(f"         hill-climber accepted: first 100 trials {sum(c[:100])}%, last 100 trials {sum(c[-100:])}%  "
                      f"(of {len(c)} trials)")
            out[f"L{lvl}_{'v1' if hard else 'v0'}"] = {k: v for k, v in r.items() if k != "curve"}
    json.dump(dict(version=IFVERSION, fingerprint=FINGERPRINT, config=CFG, threshold=T, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
