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
demos/train_physics_toy.py
Minimal end-to-end physics-first training demo (Phase 2 deliverable).

Trains the metric field + scattering nodes with a combined
next-token + physics residual loss on a tiny synthetic "physics textbook" corpus.

This demonstrates:
- make_physics_trainable(freeze_terrain=True)
- differentiable forward through full geodesic + scattering
- combined LM + physics loss
- continued pretraining starting from the GPT-2 transplant
- that after a few steps the internal physics quantities (scatter, pos_norm, eff_layer) respond to training

Run:
    python3 -m demos.train_physics_toy --steps 30 --lr 5e-5
"""

import argparse
import warnings

import torch

from wells_core import WellsLiteCore
from wells_core.training import PhysicsTrainer


def get_toy_physics_corpus():
    """Very small synthetic physics-oriented "textbook" sentences."""
    sentences = [
        "The geodesic equation describes the motion of test particles in curved spacetime.",
        "Scattering nodes in four dimensional manifold provide the nonlinear forces that implement reasoning.",
        "Proper time parametrizes the spectral chirp from syntax at low tau to semantics at high tau.",
        "The accretion disk stores context as massive particles whose gravity curves the effective metric.",
        "Pauli exclusion prevents token collapse in the semantic terrain via golden ratio micro orbits.",
        "Metric perturbations from the unified field replace discrete attention layers with continuous geometry.",
        "Conservation of the affine parameter along the geodesic is softly encouraged by the physics loss.",
        "Training the scattering parameters with physics residuals yields more interpretable dynamics than pure language modeling.",
    ]
    return sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate for AdamW on physics params")
    parser.add_argument("--physics_weight", type=float, default=0.12, help="Weight of the physics residual term")
    parser.add_argument("--max_seq", type=int, default=24, help="Max tokens per training sequence")
    parser.add_argument("--log_every", type=int, default=5)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=DeprecationWarning)

    print("🚀 Booting WellsLiteCore for Phase 2 physics-first training demo...")
    model = WellsLiteCore(start_background=False, event_queue_size=4)
    model.verbose = False

    # === Phase 2 setup ===
    model.make_physics_trainable(freeze_terrain=True, freeze_embeddings=True)

    # Use only the dynamic field for the optimizer (much smaller than full GPT-2 size)
    physics_params = model.get_physics_parameters()
    print(f"   Trainable physics parameters: {sum(p.numel() for p in physics_params):,}")

    trainer = PhysicsTrainer(
        model,
        lr=args.lr,
        physics_weight=args.physics_weight,
    )

    corpus = get_toy_physics_corpus()
    print(f"   Toy corpus: {len(corpus)} sentences")
    print(f"   Training for {args.steps} steps (batch=1, teacher-forced GWP flights)...\n")

    history = trainer.train_on_texts(
        corpus,
        tokenizer=model.tokenizer,
        steps=args.steps,
        max_seq_len=args.max_seq,
        log_every=args.log_every,
    )

    print("\n✅ Training complete.")
    if history:
        last = history[-1]
        print(f"   Final losses: total={last['total']:.4f}  lm={last['lm']:.4f}  physics={last['physics']:.4f}")

    # Quick qualitative check: generate after training and look at physics state
    print("\n🧪 Post-training generation sample (with physics diagnostics):")
    model.verbose = True
    sample = model.generate("The geodesic", max_tokens=6, temperature=0.9, step_physics_every=1)
    print(f"\n   Sample: {sample[:120]}...")

    state = model.get_physics_diagnostics()
    print(f"   Post-train state: eff_layer={state.last_effective_layer:.1f}, scatter={state.last_scatter_mag:.2f}, pos_norm={state.last_pos_norm:.2f}")

    print("\nPhase 2 toy training finished. The metric and scattering nodes received gradients from both language modeling and physics residuals.")


if __name__ == "__main__":
    main()
