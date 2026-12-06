# cnt_project_bundle

Everything produced in the design study of a physical-layer authentication and key-establishment system (built 28 Nov to 4 Dec 2026 in a chat with Claude).

Start here:
1. `docs/HANDOFF.md` - the full handoff note (read sections 0 to 3 first).
2. `docs/MANIFEST.md` - every file, its purpose, imports and result fingerprints (auto-generated).
3. The `.py` files and `*_results.json` files in this folder are the code and stored outputs.

Keep all `.py` files in one folder (they import each other). Python 3 and numpy are all you need.
Each script writes its results to a `results/` folder next to the scripts (the stored outputs are already there). Run, for example, `python3 cnt_headtohead.py high`.
All numbers come from toy simulations with invented parameters. Nothing here has been built, measured or independently reviewed.
