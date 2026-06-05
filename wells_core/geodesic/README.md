<!-- SPDX-License-Identifier: Apache-2.0 -->
# geodesic

**What it does**  
The "physics MLP" + the actual integrator that turns the metric into motion.

- `scattering.py`: `SpectralScatteringField` — 36,864 continuous 4D nodes (harvested from GPT-2 FFN in Phase 0, trainable Parameters in Phase 2). At each point along a geodesic it computes a GELU-modulated deflection force from nearby nodes, gated by the same τ-chirp as the metric. Returns both the total acceleration and rich per-layer/potential diagnostics.
- `integrator.py`: `compute_christoffel_symbols`, `compute_geodesic_derivatives`, and `rk4_geodesic_step`. Classic 4th-order Runge-Kutta integration of the timelike geodesic equation (curvature term from the metric + additive scattering "force").

**Why it exists**  
Non-linear reasoning and "thinking" happen *during the flight*, not in a separate feed-forward stack. The scattering nodes are the continuous, position- and velocity-dependent non-linearity. The integrator is what actually solves the physics.

**How it fits into the whole**  
- Called on every micro-step inside the engine's `forward(token_idx)` flight loop.
- The engine owns its own `compute_*` / `rk4_*` methods (exact port for fidelity) that delegate to the metric and scattering.
- In Phase 2 the node positions, deflection directions, and biases become first-class trainable parameters.
- Live per-step scatter forces + potentials are captured into `FlightTrace` / `last_live_*` and fed into the physics residual loss (ODE consistency, work done by scattering, etc.).
- Distinct from the background Newtonian/Kerr simulation of the accretion *disk* (see `memory/accretion_disk.py`).

See: `scattering.py` (especially the detailed return), `integrator.py`, how the engine wires them in the flight, and the loss terms in `training/losses.py` that use the live intermediates. Also the package docstring and the "physics MLP" section in `docs/ARCHITECTURE.md`.