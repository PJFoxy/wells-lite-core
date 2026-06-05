<!-- SPDX-License-Identifier: Apache-2.0 -->
# engine

**What it does**  
The orchestrator that ties everything together into a usable model.

- `wells_lite_core.py`: `WellsLiteCore` (the main class, also exported as `EventHorizonEngine` for backward compat) and `MotherSingularity`.
  - Owns the embedding, the `SpacetimeMetricField` (or a reference to the Mother's), the `SpectralScatteringField`, the `AccretionDisk`, local + global `SingularityIndex`, tokenizer, etc.
  - Implements the GWP `forward(token_idx)` — the full differentiable geodesic flight (launch from terrain → RK4 through metric + scattering → collapse via `V_bridge`).
  - `generate(...)` — the autoregressive loop that spawns tokens into the disk, handles Hawking radiation, physics-driven sampling (nucleus + repetition), and rich per-token `physics_trace`.
  - Live `update_physics_tuning`, `make_physics_trainable`, `get_physics_diagnostics`, `calibrate`, `get_physics_parameters`, etc.
- `ingest.py`: the GPT-2 weight transplant bootstrap (`ingest_gpt2_weights`). Collapses the 12-layer attention + FFN into the unified metric field + scattering nodes and builds the initial terrain. Phase 0 only.

**Why it exists**  
You don't want callers to manually wire terrain → metric → scattering → disk → singularities → integrator. The engine gives you a clean `model = WellsLiteCore(...)`; `model.generate(...)` or `model(token)` interface while still exposing all the internal physics state for research.

**How it fits into the whole**  
- The only thing most users (demos, serving, trainer) talk to directly.
- In "Mother" mode it shares the heavy neural weights (embedding + field + scattering) across many per-session engines; each session still has its own disk, local singularity, black-hole mass, etc.
- The trainer calls the same `forward` / `spawn_particle` paths that inference uses, just with live tensors and the extra physics loss.
- All the Phase 1 diagnostics (`FlightTrace`, `last_live_*`, etc.) and Phase 2 training hooks (`make_physics_trainable`, live intermediates for ODE residuals) live here or are exposed through here.
- `serving/` creates one `EventHorizonEngine` per WebSocket session, bound to a single `MotherSingularity`.

See the class docstrings, the big `forward` and `generate` methods, `make_physics_trainable` + the physics loss integration in `training/`, and the Mother vs. standalone paths. The old monolithic `event_horizon.py` is now just a thin re-export shim.