<!-- SPDX-License-Identifier: Apache-2.0 -->
# memory

**What it does**  
Long-term and working memory implemented as real physics objects.

- `accretion_disk.py`: `AccretionDisk` class (SoA buffer of up to 32k particles). Manages spawn / background evolution (Newton + Kerr frame-dragging + mass-dependent drag + redshift + horizon crossing) and provides the live context that sources `h_disk` curvature in the metric. Also holds per-engine state (black-hole mass/spin, quantum amplitude, etc.).
- `singularity_index.py`: `SingularityIndex` (HNSW cosine index + metadata). Particles that cross the event horizon are `absorb`ed here. Retrieval (`radiate`) is "Hawking radiation" — semantic nearest-neighbor lookup. There is one global `GLOBAL_SINGULARITY` plus per-engine local ones.
- `consolidation.py`: `consolidate_local_singularities` (DBSCAN). Periodically clusters local episodic memories and promotes centroids (with provenance) into the global singularity. This is the "cosmological consolidation" step.

**Why it exists**  
Context is not a KV cache. It is *massive particles whose gravity literally curves the metric the current geodesic feels*. Long-term memory is what fell into the black hole and can radiate back when conditions are right. Consolidation is how the model builds stable, shared long-term structure instead of keeping every token forever.

**How it fits into the whole**  
- The disk is the "working memory" for one generation: prompt + generated tokens + radiated memories are spawned as particles. Their positions and masses are read on every metric evaluation.
- Background `step_physics` (thread or async worker) evolves the disk independently of the geodesic flights.
- When a particle's radius drops below the Schwarzschild radius it is absorbed into the local (and potentially global) singularity.
- Hawking events in `generate` pull memories from the singularities and re-inject them as high-velocity particles.
- In Phase 3 the consolidation and importance scoring will become more sophisticated (multi-user merging, recency/mass-based selection, etc.).
- The engine owns an `AccretionDisk` instance and two `SingularityIndex`es (local + reference to global). The trainer uses the disk for teacher-forced context during training.

See the individual .py files, the data-flow section in `docs/ARCHITECTURE.md`, and how `spawn_particle` / disk stats are used from the engine and serving layer. The accretion disk is deliberately *separate* from the geodesic flight (one is background Newtonian simulation; the other is the GR flight of the current token).