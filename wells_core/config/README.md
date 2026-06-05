<!-- SPDX-License-Identifier: Apache-2.0 -->
# config

**What it does**  
Single source of truth for all the "physical laws" and cosmological constants of the substrate.

- `physics_tuning.py`: `PHYSICS_TUNING` (the live, mutable dict), `DEFAULT_PHYSICS_TUNING`, `validate_physics_tuning`, `update_physics_tuning`, `PhysicsTuning` dataclass, and the big block of comments explaining every knob (h_attn_scale, disk_phi_scale, scatter_*, restoring, adaptive controls, nucleus_p_base, repetition_physics_scale, etc.).
- Also defines the immutable geometry: `EMBED_DIM`, `VOCAB_SIZE`, `GOLDEN_RATIO`, `PAULI_ORBIT_RADIUS`, `G_CONST`, `C_SPEED`, flags for the accretion disk SoA, HNSW parameters, etc.
- Runtime hardware detection (`DEVICE`, `ACCELERATOR`).

**Why it exists**  
Physics is the architecture. All the tunable scales, safety clamps, and resonance widths must live in one place so that sweeps, live updates (`engine.update_physics_tuning(...)`), Mother + session sharing, and validation are consistent. No more magic numbers scattered through the engine.

**How it fits into the whole**  
- Imported by *everything*: metric (for h_attn / disk_phi), scattering (sigmas + strength), engine (clamps, restoring, adaptive), trainer (physics_weight interacts with these scales), etc.
- The trainer and sweeper (`utils/tuning.py`) read and mutate it.
- `validate_physics_tuning` is called on construction and on every live update so you can't accidentally put the system into a numerically insane regime.
- In Phase 2+ some of these (especially the new adaptive + sampling ones) can themselves become learned parameters rather than hand-tuned constants.

See the long comment block at the top of `physics_tuning.py`, how `update_physics_tuning` is wired in the engine and Mother, and the "PHYSICS_TUNING (Central, Validated, Live)" section in `docs/ARCHITECTURE.md`. Also used heavily by the calibration/sweep tools in `utils/`.