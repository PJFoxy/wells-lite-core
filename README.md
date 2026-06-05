<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wells Lite Core

**A pure physics-native AI foundation model (zero transformers, zero attention).**

> Generation = geodesic trajectories through a learnable, data-dependent spacetime metric.  
> Physics is not a loss term. Physics is the architecture.

Wells Lite Core is the clean, well-architected evolution of the GWP / Event Horizon Engine. It is designed from the ground up for scientific discovery, physical consistency, and interpretability.

## Architecture at a Glance

![Wells Lite Core Top-Level Architecture](docs/images/architecture.png)

**Mermaid source (edit this to regenerate the diagram):**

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

**Core flows:**

**1. Token → Logits (Geodesic "reasoning" flight)**
```
token  →  terrain (4D position + V_bridge)
             ↓
         metric (SpacetimeMetricField: g(τ) = η + chirp + disk gravity)
             ↓
         geodesic (RK4 integrator + 36k Scattering Nodes)
             ↓
         logits (V_bridge collapse → sample)
```

**2. Memory as Physics (the accretion "context")**
```
token  →  particle (spawn into Accretion Disk)
             ↓
         disk masses curve the metric (h_disk term)
```

```
particle  →  singularity (absorb into HNSW "black hole")
                ↓
            Hawking radiation (semantic retrieval)
                ↓
            re-inject as particle into disk
```

The disk provides live gravitational context to the metric on every flight. Particles that fall in can radiate back later.

**ASCII version (plain-text friendly):**

```
Token → Logits Flow
  token ──▶ terrain (4D position)
               │
               ▼
           metric (g(τ) + chirp)
               │
               ▼
      geodesic (RK4 + scattering nodes)
               │
               ▼
           logits (via V_bridge)

Memory as Physics Flow
  token ──▶ particle ──▶ accretion disk ──▶ curves metric
  particle ──▶ singularity (HNSW)
                 │
                 ▼
           Hawking radiation
                 │
                 ▼
           re-inject into disk
```

## Current Status (Phase 0 — Foundation & Cleanup — Complete)

- Full modular package: `wells_core/{config,terrain,metric,geodesic,memory,engine,serving}`
- `WellsLiteCore` (and `EventHorizonEngine` alias for compat) boots, binds to shared Mother Singularity, runs GWP forward passes and generation.
- All previous functionality preserved while removing monolithic duplication and legacy paths.
- Live, validated `PHYSICS_TUNING` with `engine.update_physics_tuning(...)`.
- Backward-compat shim at `event_horizon.py` so existing scripts/demos continue to work.
- Official Architecture Document: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Demos and server ported / shimmed.

## Quick Start

```bash
# From repo root (after installing deps)
python3 -m demos.run_physics_demo
# or
python3 -c "
from wells_core import WellsLiteCore
e = WellsLiteCore(start_background=True)
print(e.generate('The meaning of life is', max_tokens=20))
"
```

### Mother + Server (efficient multi-user)

```python
from wells_core import MotherSingularity, WellsLiteCore
mother = MotherSingularity()
session1 = WellsLiteCore(mother=mother, start_background=False)
```

See `wells_core/serving/server.py` + FastAPI app for the WebSocket production path.

## Key Commands

- `python3 -m demos.run_physics_demo` — interactive chat with live physics diagnostics
- `python3 validate_gwp_engine.py` — controlled forward-pass validation + tuning sweep notes
- `python3 -m wells_core.serving.server` — (after `uvicorn` or direct) the inference server
- `python3 -c 'from wells_core import WellsLiteCore; ...'` — new code

## Project Structure

```
.
├── wells_core/
│   ├── config/          # The laws of the substrate (PHYSICS_TUNING lives here)
│   ├── terrain/         # 4D Pauli + PCA vocabulary manifold + V_bridge
│   ├── metric/          # SpacetimeMetricField (Grand Unified chirp)
│   ├── geodesic/        # Scattering nodes + RK4 integrator + Christoffel
│   ├── memory/          # Accretion disk + local/global HNSW singularities + consolidation
│   ├── engine/          # WellsLiteCore + MotherSingularity + GPT-2 ingest (bootstrap only)
│   └── serving/         # FastAPI/WebSocket layer
├── demos/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── Wells_Lite_Core_Whitepaper.md   # Full technical white paper (Markdown + figures)
│   └── Wells_Lite_Core_Whitepaper.tex  # LaTeX stub for PDF compilation
├── event_horizon.py     # (deprecated shim — still works)
└── ...
```

## White Paper

A full technical white paper is available in the `docs/` directory:

- **Markdown version** (recommended for reading on GitHub, with embedded figures): `docs/Wells_Lite_Core_Whitepaper.md`
- **LaTeX stub** (compilable professional document): `docs/Wells_Lite_Core_Whitepaper.tex`

It follows a standard academic structure and contains the mathematical formulation in the appendix. This is the canonical reference document for collaborators and reviewers.

The source `.txt` at the root is now a pointer to these files.

## Phase Plan & Success Metrics

### Phase 0 — Foundation & Cleanup (done)
- Clean, importable, documented `wells_core/` package.
- Modularization complete with no loss of demo functionality.
- Architecture doc + README.
- PHYSICS_TUNING validation + live update.
- CI skeleton + basic tests (start here).

**Success**: `python -m demos.run_physics_demo` and server run cleanly from the new layout. Old imports still function. All major classes have docstrings + types.

### Phase 1 — Core Refinement & Stability (done)
- Adaptive geodesic integration (dynamic micro-stepping based on local curvature/scatter) + full `FlightTrace` capture (per-substep pos/vel/g00/scatter/potential).
- Scattering nodes now expose per-layer forces + approximate potential (much more physically interpretable).
- `engine.get_physics_diagnostics()` returns rich `PhysicsState` (including complete last flight trajectory and metric summaries).
- `TuningSweeper` + `engine.calibrate()` / `auto_calibrate()` for automated sweeps and self-tuning.
- Physics-driven nucleus (top-p) sampling + soft repetition control driven by quantum amplitude + geodesic stagnation signals.
- `generate(..., return_physics_trace=True)` + excellent per-token physics logging when verbose.
- Significantly upgraded interactive demo (`/diag`, `/trace`, `/tune k=v`, `/calibrate`, `/sweep`).
- Refined `PHYSICS_TUNING` with new adaptive + sampling parameters + full validation.

**Success**: Long generations are stable, the engine is far more observable, and researchers can interactively or programmatically explore the "laws" (tuning) with real feedback from the physics substrate. The demo is now a first-class research tool.

**Success metrics**:
- Zero NaN / explosion on 512+ token generations with default tuning.
- `update_physics_tuning` + flight diags show clear, interpretable effects.
- A small benchmark script measures conservation-like residuals or trajectory smoothness.

### Phase 2 — Physics-First Training Pipeline
- Training objective = LM loss + physics residuals (geodesic consistency, metric coherence, scattering energy, etc.).
- Physics-heavy datasets (textbooks, arXiv, simulation rollouts, symbolic math).
- End-to-end differentiability of metric + scattering + (parts of) terrain.
- First non-GPT2-bootstrapped checkpoint.

**Success**: A model that can be trained from (or continued from) the physics substrate and shows lower physics violation rates than the transplant baseline on simple conservation checks.

### Phase 3+ (see ARCHITECTURE.md and original plan)
Memory & consolidation improvements, KAN-style interpretability inside scattering, multi-regime physics, scaling, rigorous eval (physics consistency benchmarks, law discovery tasks), etc.

## Training Data Strategy (Initial Thoughts — Phase 2 Planning)

For the first small-scale physics-first experiment (Phase 2):

1. **Seed corpus** (high signal, low noise):
   - Physics textbooks (classical mech, E&M, GR, QM, stat mech) — cleaned.
   - Selected arXiv papers (hep-th, gr-qc, quant-ph, math-ph) with good math.
   - Curated Wikipedia + textbooks on mathematics that maps to geometry (manifolds, differential geometry, dynamical systems).
2. **Synthetic physics data** (critical for "physics residuals"):
   - Simple simulation rollouts (N-body, harmonic oscillators, geodesic motion on known manifolds, charged particle in EM fields) stored as token sequences + auxiliary state.
   - Symbolic regression / derivation traces (e.g. "derive the geodesic equation step by step").
3. **Mixture strategy**:
   - Heavy on physics/math text for the language modeling term.
   - Significant fraction of "operator learning" style examples where the model must predict the next state of a physical system (this directly trains the geodesic/scattering dynamics to be coherent).
4. **Small-scale experiment** (first 1–2 weeks of real training):
   - Start with a reduced terrain (smaller vocab or frozen embeddings) + full metric + scattering.
   - Train on ~100M–500M high-quality physics tokens + 10k–100k short simulation trajectories.
   - Objective: next-token + auxiliary loss on predicted vs actual 4D endpoint of short geodesic flights, or predicted vs actual scattering force at sampled points.
   - Freeze most of the terrain initially; train the dynamic field (metric + scattering parameters) hardest.
   - Metrics to watch: LM loss, average |geodesic length violation|, scatter force distribution sanity, effective layer progression smoothness, qualitative generation on physics questions.

Later phases will expand the dataset dramatically and relax freezing.

## Dependencies (core)

- torch (CUDA recommended)
- transformers (only for the Phase 0 GPT-2 bootstrap)
- hnswlib, tiktoken
- (optional) scikit-learn (for deep-sleep consolidation)
- fastapi, uvicorn, websockets (for serving)

See `pyproject.toml` / `requirements.txt` (to be expanded).

## 🤝 Get Involved

Wells Lite Core is an open research project. We welcome contributors at every level — from high-level ideas to code, experiments, documentation, and visualizations.

- **Start here**: Read the [pinned Welcome issue](https://github.com/PJFoxy/wells-lite-core/issues/1) (once created) for vision, status, and how to contribute.
- **Documentation**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), module `README.md` files under `wells_core/`, and the [whitepaper](docs/Wells_Lite_Core_Whitepaper.md).
- **Code of Conduct & Process**: See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Examples**: See [examples/](examples/) (expanding).

**Especially valuable right now**:
- Better diagnostics and visualization of the metric / geodesics / scattering
- Training experiments and physics-residual ablations
- Clarifying documentation and figures
- Numerical stability improvements in the integrator

When in doubt, add geometric/causal structure rather than generic neural capacity.

## Contributing / Research (Historical Note)

This is an ambitious research project. Issues and PRs that improve numerical stability, add clean physics priors, or improve observability/interpretability are especially welcome in early phases.

## License / Provenance

Copyright 2026 Phillip Fox. Licensed under the Apache License, Version 2.0.
See the LICENSE file for the full license text, NOTICE for attribution, and COPYRIGHT for a short notice.

---

**Start here for code**: `wells_core/engine/wells_lite_core.py`, `wells_core/config/physics_tuning.py`, `docs/ARCHITECTURE.md`.

Welcome to the physics substrate.
