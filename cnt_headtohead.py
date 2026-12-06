import os
"""
Head-to-head: fixed probe vs switched node chain, under the locked structure in cnt_core.py.
Same seeded device populations, same noise, same verification protocol, same attackers.
Results are appended to headtohead_results.json together with the config fingerprint.

Run:  python3 cnt_headtohead.py high          (levels: med, high, vhigh)
"""
import sys
import cnt_core as core

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "headtohead_results.json")
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
if __name__ == "__main__":
    levels = sys.argv[1:] or ["high"]
    print(f"cnt_core v{core.VERSION}, config fingerprint {core.FINGERPRINT}")
    print(f"{core.CONFIG['n_dev']} devices x {core.CONFIG['reads_per_dev']} reads, {core.CONFIG['n_impostor']} impostor trials, "
          f"{core.CONFIG['n_attack_trials']} attack trials per cell, K = {core.K} paths, "
          f"threshold = 5th percentile of training genuine scores\n")
    grid = core.CONFIG["nq_grid"]
    for level in levels:
        print(f"noise = {level}")
        print(f"  {'design':<16} {'FRR':>6} {'FAR':>6} | attacker acceptance by recorded queries: "
              + " ".join(f"{n:>6}" for n in grid))
        for design in (core.Fixed(), core.Switched()):
            res = core.evaluate(design, level)
            core.save_results(RESULTS, level, design.name, res)
            print(f"  {design.name:<16} {res['frr']:>6.2%} {res['far']:>6.2%} | "
                  + " " * 40 + " ".join(f"{res['attack'][str(n)]:>6.0%}" for n in grid), flush=True)
        print()
