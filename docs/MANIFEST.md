# MANIFEST (auto-generated from the files themselves)

All code is Python 3 with numpy as the only third-party dependency. Scripts import each other, so keep them in one folder.
Result files are written to the results/ folder next to the scripts.

## Python modules

### cnt_common_mode.py  (version 1.0)
- Purpose: cnt_common_mode.py - common-mode resistance of the tamper sensor suite.   CMVERSION 1.0
- Imports project modules: none
- Writes: common_mode_results.json
- Run: python3 cnt_common_mode.py

### cnt_core.py
- Purpose: cnt_core.py - LOCKED simulation structure for controlled design comparisons.   VERSION 1.1
- Imports project modules: cnt_fusion_test.py, cnt_lattice_sim.py
- Writes: nothing


### cnt_coupled_nodes_test.py
- Purpose: Coupled and oscillating crystal nodes (builds on cnt_gate_nodes_test.py).
- Imports project modules: cnt_fusion_test.py, cnt_gate_nodes_test.py, cnt_lattice_sim.py
- Writes: nothing
- Run:  python3 cnt_coupled_nodes_test.py high AB     (arg 1: noise level, arg 2: variant letters)

### cnt_electrical_test.py
- Purpose: Adds an electrical channel to the 64-layer resonance-map fingerprint (builds on cnt_resonance_map_test.py).
- Imports project modules: cnt_fusion_test.py, cnt_lattice_sim.py, cnt_resonance_map_test.py
- Writes: nothing
- Run with the same settings as the earlier resonance-map test, e.g.

### cnt_entangled_ratchet.py  (version 1.0)
- Purpose: cnt_entangled_ratchet.py - quantum-memory version of the hidden path sequence.   ERVERSION 1.0
- Imports project modules: none
- Writes: entangled_ratchet_results.json
- Run: python3 cnt_entangled_ratchet.py

### cnt_fluct_test.py
- Purpose: Fluctuation check for oscillating crystal nodes (builds on cnt_coupled_nodes_test.py).
- Imports project modules: cnt_coupled_nodes_test.py, cnt_fusion_test.py, cnt_gate_nodes_test.py, cnt_lattice_sim.py
- Writes: nothing
- Run:  K=3 N_IMP=500 N_REP=80 python3 cnt_fluct_test.py high C      (variant A or C)

### cnt_fusion_test.py
- Purpose: Fusion-rule comparison at 64 layers (builds on cnt_lattice_sim.py). Fusion rules are fitted on one device population and scored on a different one,
- Imports project modules: cnt_lattice_sim.py
- Writes: nothing


### cnt_gate_nodes_test.py
- Purpose: Randomly switched chain of 6 crystalline nodes in the harmonics path (builds on cnt_lattice_sim.py).
- Imports project modules: cnt_fusion_test.py, cnt_lattice_sim.py
- Writes: nothing
- Run:  python3 cnt_gate_nodes_test.py high    (levels: med, high, vhigh)

### cnt_headtohead.py
- Purpose: Head-to-head: fixed probe vs switched node chain, under the locked structure in cnt_core.py. Same seeded device populations, same noise, same verification protocol, same attackers.
- Imports project modules: cnt_core.py
- Writes: headtohead_results.json
- Run:  python3 cnt_headtohead.py high          (levels: med, high, vhigh)

### cnt_inference_fuzz.py  (version 1.0)
- Purpose: cnt_inference_fuzz.py - chaos testing of the verifier's decision logic ("inference layer").   IFVERSION 1.0
- Imports project modules: none
- Writes: inference_fuzz_results.json
- Run: python3 cnt_inference_fuzz.py

### cnt_key_lifecycle.py  (version 1.0)
- Purpose: cnt_key_lifecycle.py - lifecycle model for the hidden path sequence (the twin-device secret).   KLVERSION 1.0
- Imports project modules: none
- Writes: key_lifecycle_results.json


### cnt_key_pool.py  (version 1.0)
- Purpose: cnt_key_pool.py - the secret-key pool in the interlocked ring.   KPVERSION 1.0
- Imports project modules: cnt_entangled_ratchet.py
- Writes: key_pool_results.json
- Run: python3 cnt_key_pool.py

### cnt_lattice_sim.py
- Purpose: Toy model: layered carbon-nanotube fingerprint, read by two passes.   harmonics pass: radial breathing mode (RBM) spectrum, w ~ 248 / d  (cm^-1)
- Imports project modules: none
- Writes: nothing


### cnt_matcher_test.py
- Purpose: Challenge-aware matchers for the 64-layer prism scheme (builds on cnt_prism_test.py).
- Imports project modules: cnt_fusion_test.py, cnt_lattice_sim.py, cnt_prism_test.py
- Writes: nothing


### cnt_node_correlation.py  (version 1.0)
- Purpose: cnt_node_correlation.py - does the hidden-path gate survive nodes that scramble only weakly?   NCVERSION 1.0
- Imports project modules: cnt_quantum_attack.py, cnt_quantum_gating.py
- Writes: node_correlation_results.json
- Run:  python3 cnt_node_correlation.py

### cnt_prism_test.py
- Purpose: 64-layer CNT fingerprint with an oscillating redirection prism (builds on the earlier scripts).
- Imports project modules: cnt_fusion_test.py, cnt_lattice_sim.py
- Writes: nothing


### cnt_quantum_attack.py  (version 1.0)
- Purpose: cnt_quantum_attack.py - chosen-challenge quantum emulation attacker for the membrane design.   QAVERSION 1.0
- Imports project modules: none
- Writes: quantum_attack_results.json
- Run:  python3 cnt_quantum_attack.py

### cnt_quantum_gating.py  (version 1.0)
- Purpose: cnt_quantum_gating.py - twin-partner gating for the quantum membrane design.   QGVERSION 1.0
- Imports project modules: cnt_quantum_attack.py
- Writes: quantum_gating_results.json
- Run:  python3 cnt_quantum_gating.py

### cnt_quantum_membrane.py
- Purpose: cnt_quantum_membrane.py - quantum-state challenge on an elastic scattering membrane (design 3).   QVERSION 1.0
- Imports project modules: none
- Writes: quantum_membrane_results.json
- Run:  python3 cnt_quantum_membrane.py

### cnt_resonance_map_test.py
- Purpose: 2D resonance-map fingerprint (excitation energy x Raman shift), 64 layers. Builds on cnt_lattice_sim.py / cnt_fusion_test.py.
- Imports project modules: cnt_fusion_test.py, cnt_lattice_sim.py
- Writes: nothing


### cnt_ring_sensor_interplay.py  (version 1.0)
- Purpose: cnt_ring_sensor_interplay.py - ring check + sensor vote, and the side-channel gap.   RSVERSION 1.0
- Imports project modules: cnt_common_mode.py
- Writes: ring_sensor_interplay_results.json


### cnt_tamper_interlock.py  (version 1.0)
- Purpose: cnt_tamper_interlock.py - tamper interlock, theft detection and denial-of-service model.   TIVERSION 1.0
- Imports project modules: none
- Writes: tamper_interlock_results.json
- Run: python3 cnt_tamper_interlock.py

## Result files (config fingerprint, version)

- common_mode_results.json: fingerprint `073bb9c10964`, version `1.0`
- entangled_ratchet_results.json: fingerprint `6b4f721f91eb`, version `1.0`
- headtohead_results.json: fingerprint `0323824adbd8`, version `1.1`
- inference_fuzz_results.json: fingerprint `979e8ff4fd0c`, version `1.0`
- key_lifecycle_results.json: fingerprint `e002b26a9885`, version `1.0`
- key_pool_results.json: fingerprint `709ba7481098`, version `1.0`
- node_correlation_results.json: fingerprint `bc77cbf60913`, version `1.0`
- quantum_attack_results.json: fingerprint `0dd2935a6e6c`, version `1.0`
- quantum_gating_results.json: fingerprint `379320a79113`, version `1.0`
- quantum_membrane_results.json: fingerprint `bef9f2aa0145`, version `1.0`
- ring_sensor_interplay_results.json: fingerprint `805a197050ec`, version `1.0`
- tamper_interlock_results.json: fingerprint `34dac9eb3fb5`, version `1.0`
