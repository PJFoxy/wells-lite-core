<!-- SPDX-License-Identifier: Apache-2.0 -->
# terrain

**What it does**  
Owns the static (for now) 4D vocabulary manifold. Every token gets a position in 4D spacetime via:
- PCA on its embedding vector (semantic "galaxy" location, with variance restored)
- Pauli Exclusion Principle micro-orbit on a 3-sphere using a deterministic golden-ratio Fibonacci lattice
- `V_bridge` (768×4): the coordinate transformation between 4D terrain and the 768D semantic space
- `token_masses`, `token_charges`, and a `spectral_wave` for launch conditions and acoustic jitter

**Why it exists**  
Generation is not "pick the next embedding." It is *launching a test particle from a token's location in 4D spacetime and flying it as a timelike geodesic*. The terrain ensures no two tokens (even semantically identical ones) can occupy exactly the same point, preventing infinite-density wells and giving every token a unique physical starting condition.

**How it fits into the whole**  
- Component 0 / the "map".
- `forward(token_idx)` starts by reading `self.token_positions[token_idx]`.
- `V_bridge` is handed to `SpacetimeMetricField.get_metric_tensor(...)` (to "query" the field in semantic space) and to the final collapse (`z' = V_bridge @ pos`).
- In Phase 2+ the terrain (or at least `V_bridge` and parts of the lattice) can become learnable while the dynamic field (metric + scattering) is trained.
- Lives in `wells_core/terrain/`. The `SpacetimeTerrain` class is the main owner; the engine and ingest use it to bootstrap or rebuild.

See also: `spacetime_terrain.py`, the architecture diagram in `docs/ARCHITECTURE.md`, and how `V_bridge` is used in `metric/` and the engine's collapse step.