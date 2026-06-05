#!/usr/bin/env python3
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
run_physics_demo.py (root legacy entry point)

Interactive physics demo for the Event Horizon Engine.
GWP stands for Geodesic Wavefront Propagation.

Run this file to chat with a standalone EventHorizonEngine while seeing
real-time physics statistics (accretion, absorption, Hawking radiation, etc.).

Prefer `python -m demos.run_physics_demo` for the maintained version.
This root copy is kept for backward compatibility / direct runs from repo root.

You can control the radiation queue size by editing the `event_queue_size`
argument passed to EventHorizonEngine (higher = more flares can queue while
you are thinking; lower = more aggressive unobserved dissipation).
"""

import sys
import os

import torch

# Support running from repo root (legacy entry point; prefer `python -m demos.run_physics_demo`)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wells_core import (
    WellsLiteCore as EventHorizonEngine,  # alias for demo continuity
    GLOBAL_SINGULARITY,
)
from wells_core.config import G_CONST, C_SPEED, HAWKING_TEMP_BASE
from wells_core.engine import ingest_gpt2_weights

def print_physics_stats(model, prefix=""):
    """Print a nice summary of the current physics state."""
    active = model.active_counts.sum().item()
    bh_mass = model.bh_mass
    rs = getattr(model, "last_rs", 2.0 * G_CONST * bh_mass / (C_SPEED**2))
    absorbed = getattr(model, "last_absorbed_this_tick", 0)
    sing_size = len(model.singularity.metadata)

    q_amp = getattr(model, 'quantum_amplitude', 0.05)
    # Surface the Option 1 physics→temperature link (same as server logs)
    try:
        eff_temp = model.get_effective_temperature(HAWKING_TEMP_BASE)
    except Exception:
        eff_temp = HAWKING_TEMP_BASE
    print(f"{prefix}[Physics] Active: {active:3d} | BH: {bh_mass:6.1f} | rs: {rs:5.2f} | Amp: {q_amp:.2f} | EffTemp: {eff_temp:.2f} | Abs: {absorbed:2d} | Sing: {sing_size:4d}")


def print_header():
    print("=" * 60)
    print("   EVENT HORIZON — Interactive Physics Demo")
    print("=" * 60)
    print("Type messages to chat with the model.")
    print("Physics stats will be shown after each response.")
    print()
    print("Commands:")
    print("  /stats     — Show current physics state")
    print("  /quit      — Exit the demo")
    print("  /help      — Show this message again")
    print("=" * 60)
    print()


def main():
    print_header()

    print("🚀 Booting EventHorizonEngine with background physics thread...")
    model = EventHorizonEngine(start_background=True, event_queue_size=20)
    model.verbose = True
    # PHYSICS TUNING: edit the PHYSICS_TUNING dict at top of event_horizon.py,
    # or call this to sweep live (updates global scales + scattering field immediately):
    #   model.update_physics_tuning(scatter_strength=4.0, max_scatter_force=8.0, disk_phi_scale=0.01, h_attn_scale=3.5)
    # Watch the new [GWP Flight Diag] lines (avg_scatter_force, pos_norm) and the extended
    # [Server Physics] logs that now include | scatter: | posnorm: to see if scattering is steering.

    # Give the black hole a decent starting mass so accretion is visible
    model.bh_mass = 250.0
    model.last_rs = 2.0 * G_CONST * model.bh_mass / (C_SPEED**2)

    # === ACTIVE PHYSICS CALIBRATIONS (A / B / C + Dynamic Gamma) ===
    # These are defined in the EventHorizonEngine core and apply automatically:
    #   A. Logarithmic Temperature Scaling (get_effective_temperature)
    #      → Prevents plasma torch (temp no longer spikes to 2.2+ at high amplitude)
    #   B. Mass-Dependent Orbital Decay (spawn_particle)
    #      → Heavy tokens stay in orbit; light noise falls in faster
    #   C. Balanced Unified Field (gamma=2.0 in KerrLensingAttention)
    #      → Semantic strong force now matches gravitational pull
    #   D. Dynamic Gamma Scaling (forward pass)
    #      → gamma scales with sqrt(bh_mass) to prevent Semantic Erasure as the singularity grows
    print("✅ Physics Calibrations A/B/C + Dynamic Gamma active")

    print("⏳ Ingesting GPT-2 weights into the engine...")
    ingest_gpt2_weights(model)

    # Optional: try to compile (can be slow/unstable, but nice when it works)
    try:
        print("⚡ Attempting torch.compile (this may take a moment)...")
        model = torch.compile(model)
        print("✅ Model compiled successfully.")
    except Exception as e:
        print(f"⚠️  torch.compile skipped or failed: {e}")

    print("\n✅ Engine ready. Physics is running in the background.")
    print("   Blended memory retrieval (local + global singularity) is enabled via safe_radiate().\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                print("\nExiting...")
                break

            if not user_input:
                continue

            cmd = user_input.lower()

            if cmd in ("/quit", "/exit", "quit", "exit"):
                print("Collapsing the event horizon. Goodbye.")
                break

            if cmd == "/help":
                print_header()
                continue

            if cmd == "/stats":
                print_physics_stats(model, prefix="")
                continue

            # Generate response with live vibration intensity feedback (demo only)
            print("Wells: ", end="", flush=True)
            response = ""
            chunk_size = 10
            total_chunks = 6  # 60 tokens total

            for i in range(total_chunks):
                # Use accumulating context for continuation
                prompt_for_chunk = user_input if not response else user_input + " " + response

                chunk = model.generate(
                    prompt_for_chunk,
                    max_tokens=chunk_size,
                    # 1.2 is now treated as the *base* temperature.
                    # The logarithmic scaling (Calibration A) adds a small amount
                    # based on current quantum_amplitude so we stay in a sane range.
                    temperature=1.2,
                    step_physics_every=0,
                )
                response += chunk
                print(chunk, end="", flush=True)

                # Live vibration intensity print during generation (only in this demo)
                amp = getattr(model, 'quantum_amplitude', 0.05)
                print(f"[vib:{amp:.2f}]", end="", flush=True)

            print()  # final newline
            print_physics_stats(model)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")

    finally:
        print("\nShutting down engine...")
        model.shutdown()
        print("Done.")


if __name__ == "__main__":
    main()
