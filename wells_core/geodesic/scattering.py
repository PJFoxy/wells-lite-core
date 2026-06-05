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
wells_core.geodesic.scattering
SpectralScatteringField — 36,864 continuous non-linear deflectors.

These replace the discrete FFN/MLP layers of a transformer.
Each node lives at a 4D position on the manifold and exerts a GELU-modulated
deflection force when a geodesic passes nearby, modulated by the same
spectral tau-chirp as the metric field.

This is the primary source of non-linear reasoning capacity in the model.
"""

from __future__ import annotations

import math
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from wells_core.config import (
    PHYSICS_TUNING,
    GOLDEN_RATIO,
    DEVICE,
)


class SpectralScatteringField(nn.Module):
    """
    Continuous 4D scattering nodes harvested from GPT-2's 12×3072 FFN weights.

    Phase 0: transplanted (frozen).
    Phase 2: these positions and deflection directions are nn.Parameters and
    can be trained end-to-end with the combined LM + physics residual objective.
    The nodes can also be randomly initialized for true from-scratch physics models.
    """

    def __init__(
        self,
        gpt2_model,  # transformers.GPT2Model or None for random init
        V: torch.Tensor,  # (768, 4) bridge from terrain
        sigma_s: float = 0.55,
        sigma_tau: float = 0.18,
        strength: float = 2.5,
        init_random: bool = False,
    ):
        super().__init__()
        self.V = V.to(DEVICE)
        self.sigma_s = sigma_s
        self.sigma_tau = sigma_tau
        self.strength = strength
        self.init_random = init_random

        # Use stacked tensors for efficient Parameter storage and vectorized compute
        # shape: (12, 3072, 4) for pos and def
        positions = []
        deflections = []
        biases = []

        print("⏳ Preparing 36,864 Non-Linear Scattering Nodes (trainable in Phase 2)...")
        with torch.no_grad():
            if init_random or gpt2_model is None:
                for layer_idx in range(12):
                    # Random init on the manifold for true physics-native start
                    node_pos = torch.randn(3072, 4, device=DEVICE) * 0.5
                    node_def = F.normalize(torch.randn(3072, 4, device=DEVICE), dim=-1)
                    b_fc = torch.randn(3072, device=DEVICE) * 0.1
                    positions.append(node_pos)
                    deflections.append(node_def)
                    biases.append(b_fc)
                print("   (random initialization for from-scratch physics training)")
            else:
                for layer_idx in range(12):
                    W_fc = gpt2_model.h[layer_idx].mlp.c_fc.weight.detach().to(DEVICE)   # (768, 3072)
                    b_fc = gpt2_model.h[layer_idx].mlp.c_fc.bias.detach().to(DEVICE)
                    W_proj = gpt2_model.h[layer_idx].mlp.c_proj.weight.detach().to(DEVICE)  # (3072, 768)

                    node_pos = torch.matmul(W_fc.t(), self.V)     # (3072, 4)
                    node_def = torch.matmul(W_proj, self.V)       # (3072, 4)
                    node_def = F.normalize(node_def, dim=-1) * 1.0

                    positions.append(node_pos)
                    deflections.append(node_def)
                    biases.append(b_fc)
                print("   (transplanted from GPT-2 FFN for continued pretraining)")

        # Register as learnable parameters (Phase 2)
        self.layer_positions = nn.Parameter(torch.stack(positions))      # (12, 3072, 4)
        self.layer_deflections = nn.Parameter(torch.stack(deflections))  # (12, 3072, 4)
        self.layer_biases = nn.Parameter(torch.stack(biases))            # (12, 3072)

        print(f"✅ Deployed {12 * 3072} Scattering Nodes as trainable Parameters.")

    def forward(self, *args, **kwargs):
        # For nn.Module compatibility; actual compute is in the method below
        pass

    def compute_scattering_acceleration(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        tau: Union[float, torch.Tensor],
        physics_tuning: Optional[dict] = None,
        return_detailed: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """
        Vectorized sum of deflection forces from resonant nodes at current tau.
        Fully differentiable w.r.t. the node positions, deflections, and biases (Phase 2).
        """
        tuning = physics_tuning or PHYSICS_TUNING
        device = pos.device
        dtype = pos.dtype

        tau_t = torch.as_tensor(tau, device=device, dtype=dtype)
        sigma_tau_t = torch.as_tensor(self.sigma_tau, device=device, dtype=dtype)
        sigma_s_t = torch.as_tensor(self.sigma_s, device=device, dtype=dtype)

        scatter_acc = torch.zeros(4, device=device, dtype=dtype)
        per_layer_mags: List[float] = []
        active_layers = 0
        potential_proxy = torch.zeros(1, device=device, dtype=dtype)

        layer_positions = self.layer_positions  # (12, 3072, 4)
        layer_deflections = self.layer_deflections
        layer_biases = self.layer_biases

        for layer_idx in range(12):
            layer_center = layer_idx / 11.0
            tau_mask = torch.exp(-((tau_t - layer_center) ** 2) / (2.0 * (sigma_tau_t ** 2)))

            # Phase-synchronize with Grand Unified wave (same as metric)
            omega = (layer_idx + 1) * math.pi
            phase = (layer_idx + 1) * GOLDEN_RATIO * math.pi
            wave = torch.sin(omega * tau_t + phase)
            tau_mask = tau_mask * (0.5 + 0.5 * wave)

            # Always compute (tau_mask acts as soft gate; small values contribute ~0 but allow gradients)
            # For inference speed we could threshold, but for training we keep the graph.
            active_layers += 1 if (tau_mask > 1e-4).any() else 0  # rough count for diagnostics only

            node_pos = layer_positions[layer_idx]      # (3072, 4)
            node_def = layer_deflections[layer_idx]
            node_bias = layer_biases[layer_idx]

            delta_x = pos.unsqueeze(0) - node_pos
            dists_sq = torch.sum(delta_x ** 2, dim=-1)
            psi = torch.exp(-dists_sq / (2.0 * (sigma_s_t ** 2)))

            kinematic_input = torch.matmul(node_def, vel) + node_bias
            activated = F.gelu(kinematic_input)

            interaction_weight = psi * activated * tau_mask
            layer_contrib = torch.sum(interaction_weight.unsqueeze(-1) * node_def, dim=0)
            scatter_acc += layer_contrib

            per_layer_mags.append(float(layer_contrib.norm().item()))

            potential_proxy = potential_proxy + torch.dot(layer_contrib, vel)

        # Physical caps from tuning
        max_raw = tuning.get("max_raw_scatter", 9.0)
        raw = torch.clamp(scatter_acc, -max_raw, max_raw)
        scatter_acc = raw * self.strength

        max_scatter = tuning.get("max_scatter_force", 6.0)
        capped = torch.clamp(scatter_acc, -max_scatter, max_scatter)

        if not return_detailed:
            return capped

        details: Dict[str, Any] = {
            "total_raw": raw,
            "per_layer_mags": per_layer_mags,
            "approx_potential": float(potential_proxy.item()),
            "active_layers": active_layers,
            "total_force_pre_cap": scatter_acc,
        }
        return capped, details

    def update_from_tuning(self, tuning: dict) -> None:
        """Live update called by engine.update_physics_tuning (sigmas/strength are not params but hparams)."""
        if "scatter_sigma_s" in tuning:
            self.sigma_s = float(tuning["scatter_sigma_s"])
        if "scatter_sigma_tau" in tuning:
            self.sigma_tau = float(tuning["scatter_sigma_tau"])
        if "scatter_strength" in tuning:
            self.strength = float(tuning["scatter_strength"])

    def extra_repr(self):
        return f"nodes=36864, sigma_s={self.sigma_s}, sigma_tau={self.sigma_tau}, strength={self.strength}, random_init={self.init_random}"
