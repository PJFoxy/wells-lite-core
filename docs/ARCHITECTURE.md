<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wells Lite Core — Architecture Document (Phase 0)

**Vision**  
Wells Lite Core is a *physics-first* foundation model.  
Generation = geodesic trajectories through a learnable, data-dependent spacetime metric.  
Non-linear reasoning = continuous 4D scattering nodes (physics-native "MLP").  
Abstraction progression = spectral chirp across proper time (syntax → semantics).  
Long-term structure = Pauli Exclusion + PCA terrain + cosmological consolidation (deep sleep).

> **Core Philosophy**: Physics is not a loss term. Physics is the architecture.

## Top-Level Architecture

![Wells Lite Core Top-Level Architecture](images/architecture.png)

**Mermaid source (preferred for editing):**

```mermaid
flowchart TD
    subgraph TokenToLogits["Token → Logits (Geodesic Flight)"]
        direction LR
        Tok1[Token ID] --> Terrain[Spacetime Terrain<br/>4D Position + V_bridge]
        Terrain --> Metric1[Spacetime Metric Field<br/>g(τ) = η + h_attn(τ) + h_disk]
        Metric1 --> Geo[Geodesic<br/>RK4 + Scattering Nodes]
        Geo --> Logits[Logits via V_bridge collapse]
    end

    subgraph MemoryPhysics["Memory as Physics"]
        direction LR
        Tok2[Token] --> Part1[Particle]
        Part1 --> Disk1[Accretion Disk]
        Disk1 --> Metric1

        Part2[Particle] --> Sing[SingularityIndex<br/>HNSW 'black hole']
        Sing --> Hawk[Hawking Radiation<br/>semantic retrieval]
        Hawk --> Disk1
    end

    classDef box fill:#f0f8ff,stroke:#333,stroke-width:1px;
    class Tok1,Terrain,Metric1,Geo,Logits,Tok2,Part1,Disk1,Part2,Sing,Hawk box;
```

**Two fundamental flows:**

**Inference path (one forward pass):**
token → terrain (4D launch position) → metric (τ-dependent spacetime curvature) → geodesic (RK4 + scattering nodes) → logits

**Physical memory & context:**
token → particle (in accretion disk) → disk masses source metric curvature  
particle → singularity (HNSW absorption) → Hawking radiation (retrieval) → re-inject particle into disk

(The disk is the live gravitational "context" felt by every generating geodesic. The singularity is long-term memory.)

**ASCII version:**

```
Token → Logits
token ──▶ terrain ──▶ metric ──▶ geodesic ──▶ logits

Memory Flow
token ──▶ particle ──▶ disk ──▶ metric
particle ──▶ singularity ──▶ Hawking ──▶ disk
```

## High-Level Components (Current — Phase 0)

Everything is designed for scientific discovery, physical consistency, interpretability, and geometric/causal coherence — not just next-token prediction.

## High-Level Components (Current — Phase 0)

```
┌─────────────────────────────────────────────────────────────────┐
│                        WELLS LITE CORE                          │
├─────────────────────────────────────────────────────────────────┤
│  wells_core/                                                    │
│  ├── config/          # PHYSICS_TUNING + cosmological constants │
│  │   └── physics_tuning.py  (validated, live-updatable)         │
│  ├── terrain/         # 4D vocabulary manifold                   │
│  │   └── spacetime_terrain.py  (PCA + Golden Fibonacci + Pauli) │
│  ├── metric/          # The unified field (attention replacement)│
│  │   └── spacetime_metric.py  (SpacetimeMetricField + chirp)    │
│  ├── geodesic/        # The "physics MLP" + integrator           │
│  │   ├── scattering.py (36,864 SpectralScatteringField nodes)   │
│  │   └── integrator.py (RK4 + Christoffel + geodesic derivs)    │
│  ├── memory/          # Accretion disk + singularities           │
│  │   ├── singularity_index.py (HNSW "black holes")              │
│  │   ├── accretion_disk.py (live particle SoA + Newtonian+Kerr) │
│  │   └── consolidation.py (DBSCAN deep-sleep → GLOBAL)          │
│  ├── engine/          # The orchestrator                         │
│  │   ├── wells_lite_core.py (WellsLiteCore + MotherSingularity) │
│  │   └── ingest.py (GPT-2 bootstrap transplant — Phase 0 only)  │
│  └── serving/         # FastAPI + WebSocket (per-session engines)│
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow (One Generation Step)

1. Prompt tokens → `spawn_particle` into per-session **AccretionDisk**.
2. For next token:
   - `forward(token_idx)` launches a test particle at the token's **4D terrain position**.
   - Over `flight_steps` RK4 sub-steps the particle travels proper time τ ∈ [0,1].
   - At each micro-step the **SpacetimeMetricField** is evaluated:
     - Spectral chirp (Grand Unified Equation) selects "which structural layer" (syntax→semantics).
     - Disk gravity from active particles adds curvature.
   - **SpectralScatteringField** adds non-linear GELU deflections (the real "thinking").
   - Soft manifold restoring + clamps keep the geodesic interior to the terrain volume.
3. At τ≈1 the final 4-position is collapsed via `V_bridge @ pos → z'` → LayerNorm → tied embedding → logits.
4. Sampled token is spawned back into the disk (its mass now curves future geodesics).
5. Background thread continuously evolves the disk (gravity to singularity, frame-dragging, drag, redshift, horizon crossing → absorption into local + global SingularityIndex).
6. Hawking radiation events pull semantically related memories from local/global singularities and re-inject them as high-velocity particles.

### Key Invariants (Enforced in Phase 0)

- Zero attention, zero transformers.
- Fully differentiable where it matters (metric, scattering, terrain bridge).
- Every forward pass is a real 4D timelike geodesic.
- Observable physics state at every step (`last_*` attrs, verbose flight diags).
- Shared Mother Singularity for memory-efficient multi-session serving.

## Module Responsibilities (Clean Separation)

| Package     | Owns                                      | Will become trainable in... |
|-------------|-------------------------------------------|-----------------------------|
| `terrain`   | token_positions, V_bridge, masses, Pauli lattice | Phase 2+ (terrain learning) |
| `metric`    | W_Q/W_K (144-head unified), chirp envelope, get_metric_tensor | Phase 2 (main learning target) |
| `geodesic`  | Scattering nodes + RK4 + Christoffel      | Phase 2 (node positions/deflections) |
| `memory`    | Disk state machine + HNSW singularities + consolidation | Phase 3 (importance, merging) |
| `engine`    | Orchestration, generate loop, tuning API, Mother binding | — (thin) |
| `config`    | Single source of truth for all "physical laws" | Phase 2 (some as parameters) |

## PHYSICS_TUNING (Central, Validated, Live)

See `wells_core/config/physics_tuning.py`.  
All important scales live here:
- `h_attn_scale`, `disk_phi_scale` — balance spectral steering vs memory gravity.
- `scatter_*` — strength and resonance of the non-linear nodes.
- Clamps + restoring constants — keep geodesics on the interesting part of the manifold.

Call `engine.update_physics_tuning(scatter_strength=3.5, ...)` at runtime. Changes are immediately visible to Mother-bound sessions and affect the next geodesic flight.

## Current State (End of Phase 0)

- Full modular package under `wells_core/`.
- Original `event_horizon.py` is a deprecation shim (all old demos/scripts still run).
- `WellsLiteCore` (aliased as `EventHorizonEngine`) + `MotherSingularity` boot, bind, generate, and expose all previous diagnostics.
- `run_physics_demo.py`, FastAPI server, and validate scripts updated or shimmed.
- Basic validation: import, standalone boot, Mother+multi-session, `forward()`, `generate()`, live tuning all functional.
- Removed most legacy KerrLensingAttention paths from the active GWP code path (kept only as comments in old shim for archaeology).
- Duplication (double spectral constants, repeated terrain code) eliminated.
- Docstrings + type hints on all new modules.
- `PHYSICS_TUNING` now has `validate_physics_tuning`, `PhysicsTuning` dataclass, and safe update.

## Next (Phase 1 Focus)

- Adaptive step-size or symplectic integrators in `geodesic/integrator.py`.
- Richer diagnostics endpoint (expose full metric tensor, per-step scatter forces, trajectory, effective layer curve).
- Automated calibration / sweep harness.
- Proper logging of physics quantities during generation.
- More rigorous numerical hardening without magic numbers everywhere.
- Unit tests for each module (terrain construction, metric chirp, scattering force, geodesic step, disk evolution, singularity round-trip).

## Diagrams (Mermaid)

```mermaid
flowchart TD
    A[Prompt] -->|spawn| B[Accretion Disk<br/>live context]
    C[Next token idx] --> D[WellsLiteCore.forward]
    D --> E[Launch at terrain pos]
    E --> F[RK4 geodesic flight τ=0→1]
    F -->|metric at τ| G[SpacetimeMetricField<br/>chirp + disk gravity]
    F -->|scatter| H[SpectralScatteringField<br/>36k nodes]
    G & H --> F
    F --> I[Final pos @ τ=1]
    I --> J[V_bridge collapse → z']
    J --> K[LayerNorm + tied head → logits]
    K -->|sample| L[New token]
    L -->|spawn| B
    B -->|gravity| G
    M[Background Thread] -->|step_physics| B
    B -->|cross horizon| N[SingularityIndex<br/>HNSW absorb]
    N -->|Hawking radiate| B
```

See also the high-level package diagram at the top of this document.

## Success Metrics (Defined for All Phases)

See top-level README.md (or the plan in the initial project query).

**Phase 0 Success (this milestone)**:  
The repository runs the existing interactive physics demo and the FastAPI server cleanly using the new modular layout, with no loss of observable behavior, and the old monolithic file reduced to a thin shim. Architecture document written. Basic tests/CI skeleton present.

**Phase 1 (completed in this iteration)**:
- Adaptive geodesic integration (sub-step refinement based on local curvature/scatter; trace shows >4 micro-steps when field is active).
- Strengthened scattering (detailed per-layer + approx_potential work proxy returned for diagnostics; more interpretable as distributed force field).
- Full diagnostics API: `engine.get_physics_diagnostics()` returns `PhysicsState` with `FlightTrace` (per-substep pos/vel/g00/scatter/potential/eff_layer).
- `last_flight_trace`, `last_trajectory`, `physics_trace` (per-token during generate).
- Refined PHYSICS_TUNING (added adaptive + nucleus/repetition keys with validation).
- `TuningSweeper` + `engine.calibrate()` / `auto_calibrate` for automated sweeps.
- Physics-driven nucleus (top-p) + soft repetition control (modulated by quantum_amp + stagnation from scatter/pos).
- Rich per-token physics logging in generate (when verbose or via return_physics_trace).
- Dramatically improved interactive demo (`/diag`, `/trace`, `/tune k=v`, `/calibrate`, `/sweep`).

Deliverable achieved: stable + highly observable engine + much better demo for tuning/research.

---

*This document will evolve with each phase.

A more formal and complete treatment (including expanded mathematical appendices) lives in the `docs/` directory:

- Markdown version (with figures): `Wells_Lite_Core_Whitepaper.md`
- LaTeX stub (for formal PDF): `Wells_Lite_Core_Whitepaper.tex`*
