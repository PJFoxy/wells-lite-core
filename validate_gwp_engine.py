# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Phillip Fox
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
validate_gwp_engine.py

Stress-tests the fully unified Geodesic Wavefront Propagation engine.
GWP stands for Geodesic Wavefront Propagation.
Includes the continuous Gaussian "chirp" resonance envelope in the metric
for smooth layer handoff (no hard cuts, C-inf for stable RK4/Christoffel).
Validates the internal autograd loops for the Christoffel symbols
and benchmarks generation speeds before launching the FastAPI server.
"""

import time
import torch
from wells_core import WellsLiteCore as EventHorizonEngine
from wells_core.config import DEVICE

print(f"🔬 Booting GWP Validation Sequence on {DEVICE}...")

# Boot in standalone mode (no MotherSingularity) and disable the background 
# physics thread so we can isolate the forward() pass performance.
engine = EventHorizonEngine(start_background=False)  # already placed on DEVICE inside

engine.verbose = True  # enables per-forward flight diags (avg_scatter, pos_norm, etc.)
engine.eval()  # Ensure standard dropout/batchnorm are locked

# === CONTROLLED SWEEP EXAMPLE (edit PHYSICS_TUNING at top of event_horizon.py OR use the method) ===
# One or two knobs at a time. Re-run this validate (or server + prompts) and watch:
#   - the [GWP Flight Diag] lines here (avg_scatter_force, final_pos_norm should show *variation*
#     below the clamp edge instead of pinning at 5.50; scatter not always maxed)
#   - the per-token prints in server: scatter: and posnorm:  (lower frequency of exact 5.50 + 6.000)
#   - generation quality: with disk weakened + restoring giving interior room + tuned scatter,
#     the non-linear nodes should shape actual syntax/meaning (prompt context used, fewer pure noun lists).
#
# Current defaults (this sweep): h_attn=3.0, disk=0.012, scatter=2.5/0.55/0.18, max_scatter=6.0,
# restoring_k=0.25, radial_damping=0.7 . Edit PHYSICS_TUNING or call:
# engine.update_physics_tuning(disk_phi_scale=0.01, scatter_strength=2.0, restoring_k=0.3)
# engine.update_physics_tuning(scatter_sigma_tau=0.20, max_scatter_force=5.5)
# (Restart uvicorn after dict edit for clean server runs; update() works live on a bound engine.)


print("\n✅ Engine Initialized. Commencing Autograd & Speed Validation...")

def run_validation_loop(iterations=50):
    # Use varying token indices so different starting terrain positions + the tau-chirp
    # (different active layer masks during each flight) produce visibly different
    # trajectories, final g00, and logit distributions. This demonstrates the spectral
    # decomposition doing real work.
    base_token = 1245
    start_time = time.time()
    
    # We do NOT use torch.no_grad() here because the RK4 integrator natively 
    # relies on autograd to compute the metric spatial derivatives (Jacobian).
    # We are testing if the graph cleanly releases memory after each step.
    for i in range(iterations):
        t0 = time.perf_counter()
        
        # Cycle through a range of tokens to get different starting 4D positions.
        test_token_idx = (base_token + i * 17) % 5000   # spread across vocab terrain
        
        # Execute the GWP flight path (spectral chirp over tau). Using 4 steps for full syntax-to-semantics sweep.
        logits = engine.forward(token_idx=test_token_idx, flight_steps=4)
        
        t1 = time.perf_counter()
        step_time = (t1 - t0) * 1000  # ms
        
        # Check VRAM allocation to ensure the autograd graph isn't leaking
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0
        
        g00 = getattr(engine, "last_g00", 0.0)
        g_range = getattr(engine, "last_g00_range", (g00, g00))
        g00_delta = g_range[1] - g_range[0] if g_range else 0.0
        eff_layer = getattr(engine, "last_effective_layer", 6.5)
        eff_layer_range = getattr(engine, "last_effective_layer_range", (eff_layer, eff_layer))
        eff_layer_delta = eff_layer_range[1] - eff_layer_range[0] if eff_layer_range else 0.0
        # eff_layer is the final (tau~1) semantic layer; sweep shows the full chirp range the particle experienced for that token's prediction
        h_attn_00 = 0.0
        h_disk_00 = 0.0
        if hasattr(engine, 'unified_field') and hasattr(engine.unified_field, 'last_h_attn'):
            h_attn_00 = engine.unified_field.last_h_attn[0, 0].item()
            h_disk_00 = engine.unified_field.last_h_disk[0, 0].item()
        print(f"Step {i+1:02d}/{iterations} | Time: {step_time:.2f} ms | VRAM: {vram_mb:.1f} MB | Logit Max: {logits.max().item():.2f} | g00: {g00:+.4f} (delta {g00_delta:+.4f}) | eff_layer: {eff_layer:.1f} (sweep {eff_layer_delta:.1f}) | h_attn00: {h_attn_00:+.4f} | h_disk00: {h_disk_00:+.4f} | tok: {test_token_idx}")

    total_time = time.time() - start_time
    tps = iterations / total_time
    
    print("-" * 50)
    print("🚀 VALIDATION COMPLETE")
    print(f"Total Tokens: {iterations}")
    print(f"Total Time:   {total_time:.2f} seconds")
    print(f"Throughput:   {tps:.2f} Tokens / Second (TPS)")
    print("-" * 50)
    
    if tps > 10.0:
        print("🟢 Speed is excellent for real-time WebSocket streaming.")
    elif tps > 2.0:
        print("🟡 Speed is acceptable, but consider optimizing the Jacobian autograd calls.")
    else:
        print("🔴 Speed is too slow. We may need to switch to a semi-implicit Euler integration.")

if __name__ == "__main__":
    run_validation_loop(50)
    
    # Graceful shutdown
    engine.shutdown(save_global=False)
