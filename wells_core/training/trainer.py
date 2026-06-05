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
wells_core.training.trainer
Basic trainer for continued pretraining or from-scratch physics-native training.

For the first end-to-end trainable version (Phase 2 deliverable), we support
single-sequence (batch=1) teacher-forced training on text, where each token
prediction goes through the full differentiable GWP geodesic flight, the
accretion disk is updated with ground-truth tokens (acting as physical context),
and we backprop a combination of LM loss + physics residuals into the
metric field (W_Q/W_K) and scattering node parameters.

Usage example (toy / continued pretraining):

    model = WellsLiteCore(start_background=False)
    model.make_physics_trainable(freeze_terrain=True, freeze_embeddings=True)

    trainer = PhysicsTrainer(model, lr=3e-5, physics_weight=0.08)
    losses = trainer.train_on_texts(
        ["The geodesic equation governs free fall in curved spacetime.",
         "Scattering nodes provide the non-linear deflections that enable reasoning."],
        steps=50,
        max_seq_len=32,
    )
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.optim as optim

from wells_core.config import DEVICE
from wells_core.training.losses import combined_physics_loss


class PhysicsTrainer:
    """
    Minimal but functional trainer for Phase 2.

    - Works with the existing single-token GWP forward.
    - Uses the physical accretion disk as "context memory" (spawn ground-truth tokens).
    - Computes LM + physics residual loss after each token prediction.
    - Only optimizes the dynamic field by default (metric + scattering).
    """

    def __init__(
        self,
        model: Any,  # WellsLiteCore
        lr: float = 1e-4,
        physics_weight: float = 0.1,
        optimizer_cls=optim.AdamW,
        optimizer_kwargs: Optional[Dict] = None,
    ):
        self.model = model
        self.physics_weight = physics_weight
        self.device = DEVICE

        # Collect only the physics parameters we want to train (Phase 2 focus)
        trainable = self._get_physics_parameters()
        if not trainable:
            # Fallback: train everything that requires grad
            trainable = [p for p in model.parameters() if p.requires_grad]

        opt_kwargs = optimizer_kwargs or {"lr": lr, "weight_decay": 0.01}
        self.optimizer = optimizer_cls(trainable, **opt_kwargs)

        self.step = 0
        self.history: List[Dict[str, float]] = []

    def _get_physics_parameters(self) -> List[torch.nn.Parameter]:
        params = []
        if hasattr(self.model, 'unified_field') and self.model.unified_field is not None:
            params.extend([p for p in self.model.unified_field.parameters() if p.requires_grad])
        if hasattr(self.model, 'scattering_field') and self.model.scattering_field is not None:
            if isinstance(self.model.scattering_field, torch.nn.Module):
                params.extend([p for p in self.model.scattering_field.parameters() if p.requires_grad])
        return params

    def train_step(self, token_ids: List[int]) -> Dict[str, float]:
        """
        One training step on a single sequence (teacher forced).

        token_ids: list of integer token ids, length >= 2
        Returns dict of losses for logging.
        """
        if len(token_ids) < 2:
            return {"total": 0.0, "lm": 0.0, "physics": 0.0, "skipped": 1}

        self.model.train()
        self.optimizer.zero_grad()

        # Disable adaptive stepping during training for a fully tensorized differentiable path
        prev_adapt = self.model.physics_tuning.get("adaptive_enabled", 1.0)
        self.model.update_physics_tuning(adaptive_enabled=0.0)

        total_lm = torch.zeros(1, device=self.device)
        total_phys = torch.zeros(1, device=self.device)
        n_predictions = 0

        # Seed the first token into the physical context (accretion disk)
        # (similar to prompt spawning in generate)
        emb = getattr(self.model, 'embedding', None)
        if emb is None:
            # defensive: some wrapped or future bindings might expose differently
            emb = getattr(self.model, 'wte', None)
        if emb is None:
            raise AttributeError("Model has no accessible embedding layer for token vectors. "
                                 "Ensure WellsLiteCore sets self.embedding or equivalent.")
        tok0 = torch.tensor([token_ids[0]], device=self.device)
        first_vec = emb(tok0).detach().squeeze(0)
        self.model.spawn_particle(first_vec, token_ids[0])

        # Teacher-forced loop
        for i in range(len(token_ids) - 1):
            current_tok = token_ids[i]
            target_tok = token_ids[i + 1]

            # Full differentiable GWP forward (fixed steps for stability during training)
            logits = self.model(current_tok, flight_steps=4)  # differentiable path preferred

            # Physics residuals from the just-completed flight
            flight_trace = getattr(self.model, 'last_flight_trace', None)
            metric_sum = getattr(self.model, 'last_metric_summary', None)

            loss_dict = combined_physics_loss(
                logits,
                torch.tensor([target_tok], device=self.device),
                self.model,
                flight_trace=flight_trace,
                lm_weight=1.0,
                physics_weight=self.physics_weight,
            )

            total_lm = total_lm + loss_dict["lm"]
            total_phys = total_phys + loss_dict["physics"]
            n_predictions += 1

            # After computing loss for predicting target, "emit" it into the disk
            # so future geodesics feel the correct physical context (like generate does)
            tok_t = torch.tensor([target_tok], device=self.device)
            target_vec = emb(tok_t).detach().squeeze(0)
            self.model.spawn_particle(target_vec, target_tok)

        # always restore adaptive setting
        self.model.update_physics_tuning(adaptive_enabled=prev_adapt)

        if n_predictions == 0:
            return {"total": 0.0, "lm": 0.0, "physics": 0.0}

        avg_total = (total_lm + total_phys) / n_predictions
        avg_lm = total_lm / n_predictions
        avg_phys = total_phys / n_predictions

        avg_total.backward()
        self.optimizer.step()

        self.step += 1

        stats = {
            "total": float(avg_total.item()),
            "lm": float(avg_lm.item()),
            "physics": float(avg_phys.item()),
            "n_tokens": n_predictions,
            "step": self.step,
        }
        self.history.append(stats)
        return stats

    def train_on_texts(
        self,
        texts: List[str],
        tokenizer=None,
        steps: int = 100,
        max_seq_len: int = 48,
        log_every: int = 10,
    ) -> List[Dict[str, float]]:
        """
        Simple loop over a list of strings. Tokenizes on the fly using the model's tokenizer.
        Good for toy continued pretraining demos on physics text.
        """
        if tokenizer is None:
            tokenizer = getattr(self.model, 'tokenizer', None)
        if tokenizer is None:
            raise RuntimeError("No tokenizer available on model")

        all_losses = []
        step = 0
        text_idx = 0

        while step < steps:
            text = texts[text_idx % len(texts)]
            token_ids = tokenizer.encode(text)[:max_seq_len]
            if len(token_ids) < 3:
                text_idx += 1
                continue

            loss_stats = self.train_step(token_ids)
            all_losses.append(loss_stats)

            if step % log_every == 0 or step == steps - 1:
                print(f"[PhysicsTrainer] step {step:4d} | total={loss_stats['total']:.4f} "
                      f"lm={loss_stats['lm']:.4f} phys={loss_stats['physics']:.4f} "
                      f"(seq_len={loss_stats.get('n_tokens',0)})")

            step += 1
            text_idx += 1

        return all_losses

    def state_dict(self):
        return {
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "history": self.history,
        }

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state.get("step", 0)
        self.history = state.get("history", [])
