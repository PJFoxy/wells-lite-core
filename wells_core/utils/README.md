<!-- SPDX-License-Identifier: Apache-2.0 -->
# utils

**What it does**  
Research and observability helpers that sit outside the core physics simulation.

- `diagnostics.py`: `PhysicsState`, `FlightStep`, `FlightTrace` dataclasses + `summarize_metric`, `compute_disk_stats`. These are the rich, serializable snapshots of everything that happened during a geodesic flight (per-step positions/velocities/g00/scatter/potential, effective layer curve, metric summaries, etc.).
- `tuning.py`: `TuningSweeper` (grid + random search over `PHYSICS_TUNING`) and `auto_calibrate`. They run short rollouts, score them on stability + chirp health + diversity + "aliveness", and can automatically apply the best setting.

**Why it exists**  
You cannot debug or do research on a physics-native model if the only thing you can see is the final text. You need to look *inside* the flights (the actual 4D trajectories, the forces the scattering nodes applied, the curvature the metric produced at each τ). The sweeper/calibration tools let you treat the physics scales as a proper hyperparameter space instead of magic constants.

**How it fits into the whole**  
- After any `forward` or `generate(..., return_physics_trace=True)` the engine populates `last_flight_trace`, `last_live_positions`, `physics_trace`, `last_metric_summary`, etc. `get_physics_diagnostics()` packages them into a `PhysicsState`.
- The interactive demo (`demos/run_physics_demo.py`) exposes `/diag`, `/trace`, etc. that use these objects.
- `PhysicsTrainer` and the physics loss in `training/losses.py` consume the live versions of the same data for the ODE residual and signature terms.
- The sweeper is the tool you reach for when you want to explore the effect of `scatter_strength`, `restoring_k`, `nucleus_p_base`, etc. without hand-tuning.
- In Phase 3+ these will grow into proper interpretability tooling (KAN-style extraction on the scattering field, symbolic regression on trajectories, etc.).

See the dataclass definitions, how the engine populates the `last_live_*` and `FlightTrace` objects during the flight loop, and the usage in the demo and trainer. These are deliberately *not* part of the core simulation loop — they are the "instrumentation" layer.