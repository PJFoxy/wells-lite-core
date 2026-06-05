<!-- SPDX-License-Identifier: Apache-2.0 -->
# metric

**What it does**  
Implements the *unified spacetime metric field* that replaces all transformer attention layers. 

Given a 4D position and a proper time τ (0 = syntax, 1 = deep semantics), it returns a 4×4 effective metric tensor `g_eff = η + h_attn(τ) + h_disk(context)`:

- `h_attn` comes from the spectral chirp (Grand Unified Equation): 144 "heads" (12 layers × 12 heads) are modulated by a continuous Gaussian resonance envelope + harmonic wave so the geodesic "listens" to different structural layers as τ advances.
- `h_disk` adds curvature sourced by the live accretion disk (context mass).
- The field is queried in semantic space using `V_bridge`, then reduced back to 4D via a learnable `head_proj`.

**Why it exists**  
All "attention" is geometric lensing + frame-dragging in a data-dependent, τ-dependent spacetime. There are no softmaxes, no separate Q/K/V per layer, and no discrete layer stack. The metric is the single source of the syntax→semantics progression.

**How it fits into the whole**  
- Core of every micro-step inside `rk4_geodesic_step`.
- `compute_christoffel_symbols` and `compute_geodesic_derivatives` call `unified_field.get_metric_tensor(...)` (with `create_graph=True` for the connection).
- The resulting curvature produces the "pull" term in the geodesic equation; scattering adds the non-linear "force".
- In Phase 2 the `W_Q` / `W_K` (and `head_proj`) are the primary trainable parameters of the metric.
- Also stores `last_h_attn` / `last_h_disk` for diagnostics and physics residuals.

See: `spacetime_metric.py`, the chirp math in the docstring, how it is used from the engine and integrator, and the "Grand Unified Equation" description in `docs/ARCHITECTURE.md`. Also note the learnable projection fix in Phase 2.