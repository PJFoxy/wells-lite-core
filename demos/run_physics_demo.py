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
run_physics_demo.py

Interactive physics demo for the Event Horizon Engine.
GWP stands for Geodesic Wavefront Propagation.

Run this file to chat with a standalone EventHorizonEngine while seeing
real-time physics statistics (accretion, absorption, Hawking radiation, etc.).

You can control the radiation queue size by editing the `event_queue_size`
argument passed to EventHorizonEngine (higher = more flares can queue while
you are thinking; lower = more aggressive unobserved dissipation).
"""

import sys
import os

import torch

# Support running from repo root or from inside demos/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wells_core import (
    WellsLiteCore as EventHorizonEngine,  # alias for demo continuity
    GLOBAL_SINGULARITY,
)
from wells_core.config import G_CONST, C_SPEED, HAWKING_TEMP_BASE
from wells_core.engine import ingest_gpt2_weights
from wells_core.utils import auto_calibrate, TuningSweeper  # Phase 1 tools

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
    print("=" * 64)
    print("   WELLS LITE CORE — Interactive Physics Demo (Phase 1)")
    print("   Robust • Tunable • Observable geodesic engine")
    print("=" * 64)
    print("Type messages to chat. Physics is the architecture.")
    print()
    print("Commands:")
    print("  /stats          — Basic disk / singularity stats")
    print("  /diag           — Full PhysicsState (rich diagnostics)")
    print("  /trace          — Last flight trace (per-substep pos/scatter/potential)")
    print("  /tune k=v [k2=v2 ...]  — Live update PHYSICS_TUNING (e.g. /tune scatter_strength=3.1)")
    print("  /calibrate      — Run small auto sweep and apply best params")
    print("  /sweep          — Quick random search demo (research)")
    print("  /quit           — Exit")
    print("  /help           — This help")
    print("=" * 64)
    print()


def main():
    print_header()

    print("🚀 Booting WellsLiteCore (EventHorizonEngine alias) with background physics thread...")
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
    print("✅ Physics Calibrations (log temp, adaptive integration, physics-driven nucleus + repetition, full trace diagnostics) active (Phase 1)")

    # Note: modern WellsLiteCore (and Mother) perform the GPT-2 transplant automatically on construction.
    # The old explicit ingest_gpt2_weights call is only needed for very old standalone paths.

    # Optional: torch.compile on the pure forward path can help, but the full
    # WellsLiteCore (disk state, HNSW, background physics, etc.) is not a pure
    # nn.Module graph. Only try this if you know what you're doing.
    # try:
    #     print("⚡ Attempting torch.compile on forward (experimental)...")
    #     model.forward = torch.compile(model.forward)
    #     print("✅ forward compiled.")
    # except Exception as e:
    #     print(f"⚠️  torch.compile skipped: {e}")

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

            if cmd == "/diag":
                try:
                    state = model.get_physics_diagnostics()
                    print("=== Phase 1 Full Physics Diagnostics ===")
                    print(f"  BH: {state.bh_mass:.1f}  Active: {state.active_particles}  DiskMass: {state.disk_total_mass:.2f}")
                    print(f"  EffLayer: {state.last_effective_layer:.2f} (range {state.last_effective_layer_range})")
                    print(f"  Scatter: {state.last_scatter_mag:.3f}  PosNorm: {state.last_pos_norm:.3f}")
                    print(f"  EffTemp: {state.effective_temperature:.2f}  NucleusP: {state.last_nucleus_p}")
                    if state.last_flight_trace:
                        fl = state.last_flight_trace
                        print(f"  FlightTrace: {len(fl.steps)} steps, avg_scatter={fl.avg_scatter:.3f}, final_pos={fl.final_pos_norm:.2f}")
                    print("========================================")
                except Exception as e:
                    print(f"diag error: {e}")
                continue

            if cmd == "/trace":
                fl = getattr(model, "last_flight_trace", None)
                if fl and fl.steps:
                    print("=== Last Geodesic Flight Trace (first 8 + last) ===")
                    for s in fl.steps[:8]:
                        print(f"  tau={s.tau:.3f} |pos|={sum(x*x for x in s.pos)**0.5:.2f} g00={s.g00:.3f} scat={s.scatter_mag:.2f} pot={s.scatter_potential}")
                    if len(fl.steps) > 8:
                        s = fl.steps[-1]
                        print(f"  ... (final) tau~{s.tau:.2f} g00={s.g00:.3f} scat={s.scatter_mag:.2f}")
                    print(f"  eff_layer: {fl.eff_layer_start:.1f} → {fl.eff_layer_end:.1f}")
                else:
                    print("No rich trace yet (generate with verbose or call forward first).")
                continue

            if cmd.startswith("/tune "):
                # /tune scatter_strength=3.1 h_attn_scale=2.8
                try:
                    parts = cmd[6:].strip().split()
                    updates = {}
                    for p in parts:
                        if "=" in p:
                            k, v = p.split("=", 1)
                            updates[k.strip()] = float(v.strip())
                    if updates:
                        model.update_physics_tuning(**updates)
                        print(f"[tune] Applied {updates}")
                    else:
                        print("Usage: /tune key=val [key2=val2 ...]")
                except Exception as e:
                    print(f"tune error: {e}")
                continue

            if cmd == "/calibrate":
                print("Running quick auto-calibrate (small grid on key params)...")
                try:
                    best = model.calibrate(quick=True, verbose=True)
                    print(f"[calibrate] Best params applied: {best}")
                except Exception as e:
                    print(f"calibrate failed: {e}")
                continue

            if cmd == "/sweep":
                print("Running tiny random search (research demo)...")
                try:
                    def factory():
                        # reuse the live model but reset some state
                        model.physics_trace = []
                        return model
                    sw = TuningSweeper(factory)
                    space = {
                        "scatter_strength": (1.5, 4.0),
                        "h_attn_scale": (2.0, 4.5),
                        "restoring_k": (0.1, 0.4),
                    }
                    res = sw.random_search(space, n_trials=5, max_tokens=5, verbose=True)
                    if res["best_params"]:
                        model.update_physics_tuning(**res["best_params"])
                        print(f"[sweep] Best from search applied (score {res['best_score']:.3f}): {res['best_params']}")
                except Exception as e:
                    print(f"sweep error: {e}")
                continue

            # === Normal generation (Phase 1: use full trace + rich logging) ===
            print("Wells: ", end="", flush=True)
            # Use return_physics_trace to get the rich per-token physics log
            try:
                out = model.generate(
                    user_input,
                    max_tokens=28,
                    temperature=1.15,
                    step_physics_every=1,
                    return_physics_trace=True,
                )
                if isinstance(out, tuple):
                    response, trace = out
                    print(response)
                    # Show compact physics trace for the last few tokens (demo observability win)
                    if trace:
                        last_few = trace[-min(4, len(trace)):]
                        phys_str = " | ".join(
                            f"{t['word'][:6]}:L{t['eff_layer']:.1f}s{t['scatter']:.1f}"
                            for t in last_few
                        )
                        print(f"   [phys trace] {phys_str}")
                else:
                    print(out)
            except Exception as e:
                print(f"\n[generate error] {e}")
                response = ""

            print()
            print_physics_stats(model)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")

    finally:
        print("\nShutting down engine...")
        model.shutdown()
        print("Done.")


if __name__ == "__main__":
    main()
