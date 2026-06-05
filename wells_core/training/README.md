<!-- SPDX-License-Identifier: Apache-2.0 -->
# training

**What it does**  
The machinery for *physics-first* continued pretraining (or from-scratch training) of the dynamic field.

- `trainer.py`: `PhysicsTrainer` — runs teacher-forced sequences. For each token it does a full differentiable GWP `forward`, computes a combined loss (next-token LM cross-entropy + physics residuals), backprops into the metric + scattering parameters, then spawns the *ground-truth* next token into the accretion disk (so future flights feel the correct physical context).
- `losses.py`: `combined_physics_loss` (and helpers) — LM term + structural physics residuals (metric signature / Lorentz invariance, geodesic ODE consistency along the realized path using live intermediates, manifold centering, scatter aliveness, chirp progression, etc.).

**Why it exists**  
We are no longer just transplanting weights and hoping the geometry works. We want to *train the spacetime metric and the scattering nodes* so that the trajectories they produce are both good for language modeling *and* obey (or at least are softly consistent with) geometric and conservation-like principles.

**How it fits into the whole**  
- After `model.make_physics_trainable(freeze_terrain=True, freeze_embeddings=True)` you get a small set of trainable parameters (mainly `unified_field` + `scattering_field`).
- The trainer re-uses the exact same `forward` / disk / metric / scattering / rk4 machinery that inference uses — the only differences are (a) we keep live tensors instead of detaching everything, (b) we force fixed-step / non-adaptive flights for clean gradients, and (c) we add the auxiliary physics loss.
- The accretion disk acts as the physical "KV cache" during training exactly as it does at inference time.
- The rich live flight state (`last_live_positions`, `last_live_velocities`, captured disk, etc.) is what makes the ODE residual and signature terms possible.
- This is the Phase 2 deliverable: the first version that can be trained end-to-end on physics-oriented data (textbooks + simulation traces + symbolic derivations).

See `trainer.py` (the `train_step` / `train_on_texts` loop), `losses.py` (especially the ODE residual and signature terms), the engine's `make_physics_trainable` + `get_physics_parameters`, and the Phase 2 section of the original project plan + `docs/ARCHITECTURE.md`. The `demos/train_physics_toy.py` is the canonical runnable example.