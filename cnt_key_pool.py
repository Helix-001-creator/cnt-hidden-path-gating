"""
cnt_key_pool.py - the secret-key pool in the interlocked ring.   KPVERSION 1.0

Connects cnt_entangled_ratchet.py (how fast entanglement yields secret bits) to cnt_tamper_interlock.py (the ring that stores
secrets). The ratchet generates key in large batches (the finite-size penalty makes small blocks wasteful) and stores it as a
pool of classical secret bits inside the ring; every epoch the generator is re-keyed with 256 bits taken from the pool.

Model (placeholders):
  * Batch production: a 4,096-bit batch needs n_sift sifted bits (finite-key bound from the ratchet model); its generation time follows
    from the tier's pair rate and efficiency. Authentication of the classical post-processing messages (Wegman-Carter style) burns
    `auth_bits` of previously shared key per batch, so the net gain per batch is 4,096 - auth_bits. The very first authentication key
    must come from the manual enrolment/refresh step.
  * Drain: one 256-bit epoch seed every `epoch_s` seconds.
  * Outages: the key link alternates between up and down (noise excursions, jamming, maintenance), simulated event by event,
    with `rate` events per day and mean duration `hours`. While down nothing is produced.
  * Pool capacity P_max bits (the ring's storage). Production beyond capacity is discarded.
  * Starvation = time the pool cannot supply an epoch seed; the device then keeps its old epoch key longer than the leak-tolerance
    rule allows (a security degradation, counted as unprotected time).
  * Stolen pool: a thief who extracts the pool at a random time holds (level / 256) future epoch seeds, i.e. level/256*epoch_s seconds
    of valid sequence, until the twin stops re-keying on an alarm (detection delay) or the manual refresh flushes the pool.
Run: python3 cnt_key_pool.py
"""
import hashlib
import os
import json
import numpy as np
import cnt_entangled_ratchet as er

KPVERSION = "1.0"
CONFIG = dict(batch_bits=4096, auth_bits=512, epoch_seed_bits=256, tiers=["moderate", "pessimistic"],
              epoch_s={"moderate": [60, 300], "pessimistic": [3600]}, pool_caps=[4096, 16384, 65536, 262144, 1048576],
              outages={"frequent short": dict(rate_per_day=1.0, hours=1.0), "rare long": dict(rate_per_day=0.1, hours=6.0)},
              detect_hours={"owner (4 h)": 4.0, "dead-man (1 min)": 1 / 60}, days=365, runs=200,
              base=er.FINGERPRINT, seed=20261207)
FINGERPRINT = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:12]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "key_pool_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
def net_rate(tier):
    c, t = CONFIG, er.CONFIG["tiers"][tier]
    n_sift = er.sifted_needed(c["batch_bits"], t["q0"])
    batch_s = n_sift / (0.5 * t["eff"]) / t["pair_rate"]
    return (c["batch_bits"] - c["auth_bits"]) / batch_s, batch_s


def simulate(rate_bps, epoch_s, cap, outage, rng):
    """Event-driven (continuous) simulation: the link alternates up/down; while up the pool refills at (production - drain)
    up to capacity, while down it drains until empty. Returns (starved fraction of time, pool levels at random times, drain b/s)."""
    c = CONFIG
    horizon = c["days"] * 86400.0
    use = c["epoch_seed_bits"] / epoch_s
    up_mean = 86400.0 / outage["rate_per_day"]
    down_mean = outage["hours"] * 3600.0
    g = rate_bps - use
    starved, samples = 0.0, []
    for _ in range(c["runs"]):
        t, level = 0.0, float(cap)
        ts, ls = [0.0], [level]
        while t < horizon:
            U = rng.exponential(up_mean)                      # link up: refill
            if level < cap:
                tau = (cap - level) / g
                if U > tau:
                    ts += [t + tau, t + U]
                    ls += [float(cap), float(cap)]
                    level = float(cap)
                else:
                    level += g * U
                    ts.append(t + U)
                    ls.append(level)
            else:
                ts.append(t + U)
                ls.append(level)
            t += U
            D = rng.exponential(down_mean)                    # link down: drain
            if level > use * D:
                level -= use * D
                ts.append(t + D)
                ls.append(level)
            else:
                t_empty = level / use
                starved += (D - t_empty) if t + D < horizon else max(0.0, horizon - (t + t_empty))
                ts += [t + t_empty, t + D]
                ls += [0.0, 0.0]
                level = 0.0
            t += D
        pts = rng.uniform(0.2 * horizon, horizon, 400)
        samples.append(np.interp(pts, ts, ls))
    return starved / (c["runs"] * horizon), np.concatenate(samples), use


def run():
    c = CONFIG
    rng = np.random.default_rng(c["seed"])
    out = {}
    print(f"cnt_key_pool v{KPVERSION}, fingerprint {FINGERPRINT}; batch {c['batch_bits']} bits, authentication {c['auth_bits']} bits per batch, "
          f"epoch seed {c['epoch_seed_bits']} bits\n")

    print("A) Key budget per tier")
    print(f"   {'tier':<12} | {'batch time':>10} | {'net key rate':>12} | {'auth overhead':>13} | {'fastest sustainable epoch':>25} | {'raw leak tolerated there':>24}")
    rates = {}
    for tier in c["tiers"]:
        r, bt = net_rate(tier)
        rates[tier] = r
        ep = c["epoch_seed_bits"] / r
        tol = (c["epoch_seed_bits"] - er.CONFIG["preserved_security_bits"]) / ep
        bt_s = f"{bt:.0f} s" if bt < 7200 else f"{bt / 3600:.1f} h"
        ep_s = f"{ep:.1f} s" if ep < 600 else f"{ep / 60:.1f} min"
        print(f"   {tier:<12} | {bt_s:>10} | {r:>8.3f} b/s | {c['auth_bits'] / c['batch_bits']:>13.1%} | {ep_s:>25} | {tol:>19.3f} b/s")
        out[f"budget_{tier}"] = dict(net_rate=r, batch_s=bt, fastest_epoch_s=ep, tolerated_leak=tol)

    print("\nB) Starvation (% of time the pool cannot supply an epoch seed) and the median pool level, by pool capacity")
    for tier in c["tiers"]:
        for ep in c["epoch_s"][tier]:
            use = c["epoch_seed_bits"] / ep
            print(f"\n   {tier} tier, epoch every {ep} s (drain {use:.2f} b/s of {rates[tier]:.2f} b/s produced)")
            print(f"   {'outages':<16} | {'pool bits':>9} | {'ride-through':>12} | {'starved':>8} | {'median pool':>11} | {'p5 pool':>8}")
            for oname, o in c["outages"].items():
                for cap in c["pool_caps"]:
                    f, lv, cons_rate = simulate(rates[tier], ep, cap, o, rng)
                    rt = cap / use
                    rt_s = f"{rt / 60:.0f} min" if rt < 7200 else f"{rt / 3600:.1f} h"
                    print(f"   {oname:<16} | {cap:>9,} | {rt_s:>12} | {f:>8.2%} | {np.median(lv):>11,.0f} | {np.percentile(lv, 5):>8,.0f}")
                    out[f"{tier}_ep{ep}_{oname}_cap{cap}"] = dict(starved=f, median=float(np.median(lv)), p5=float(np.percentile(lv, 5)))

    print("\nC) Stolen pool: how many hours of future sequence a thief holds, by pool capacity (moderate tier, epoch 60 s)")
    print("   pool bits | pool covers | thief's usable window if caught after ... ")
    use = c["epoch_seed_bits"] / 60.0
    for cap in c["pool_caps"]:
        cover_h = cap / use / 3600
        row = []
        for dname, d in c["detect_hours"].items():
            rng_w = rng.exponential(d, 100_000)
            row.append(float(np.minimum(rng_w, cover_h).mean()))
        print(f"   {cap:>9,} | {cover_h:>8.1f} h | " + " | ".join(
            f"{dname}: mean window {w * 60:.1f} min" for (dname, _), w in zip(c["detect_hours"].items(), row)))
        out[f"stolen_cap{cap}"] = dict(covers_h=cover_h, mean_window_h=dict(zip(c["detect_hours"], row)))
    json.dump(dict(version=KPVERSION, fingerprint=FINGERPRINT, config=c, results=out), open(RESULTS, "w"), indent=1)


if __name__ == "__main__":
    run()
