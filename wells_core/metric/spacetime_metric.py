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
wells_core.metric.spacetime_metric
SpacetimeMetricField — the core "attention replacement".

Implements the Grand Unified Equation:
    h = (wave(tau) * resonance_envelope(n, tau)) acting on transplanted Q/K
    g_eff = ETA + h_attn(h) + h_disk(context_mass)

Everything stays fully geometric and (where possible) differentiable.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
import torch.nn as nn

from wells_core.config import (
    EMBED_DIM,
    GOLDEN_RATIO,
    PHYSICS_TUNING,
    N_SPECTRAL_LAYERS,
)


class SpacetimeMetricField(nn.Module):
    """
    Unified 144-head (12 structural layers × 12 heads) spacetime metric.

    Replaces the 12 discrete transformer attention blocks with a single
    continuous, tau-chirped field whose effective "layer" the geodesic
    experiences depends on proper time tau during its flight.

    The field is initialized via weight transplant from GPT-2 (see ingest).
    In true physics-first training we will learn the W_Q / W_K (or a
    low-rank / symmetry-respecting parameterization of them).
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads_total: int = 144,
        head_dim: int = 64,
        sigma: float = 1.5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads_total = num_heads_total
        self.head_dim = head_dim
        self.sigma = sigma  # resonance bandwidth for chirp envelope

        # Transplanted parameters.
        # Phase 0: were frozen.
        # Phase 2+: trainable by default for physics-first training of the metric field.
        self.W_Q = nn.Parameter(
            torch.zeros(num_heads_total, head_dim, embed_dim), requires_grad=True
        )
        self.W_K = nn.Parameter(
            torch.zeros(num_heads_total, head_dim, embed_dim), requires_grad=True
        )

        # Learnable 64d -> 4D projection for reducing per-head Q/K features to the 4D manifold.
        # This replaces the brittle fixed V_bridge[:64, :] slice.
        # Initialized (in _init_head_proj) from the terrain bridge for bootstrap compatibility,
        # but becomes a fully trainable parameter so that as W_Q/W_K adapt during physics training,
        # the head-to-4D mapping can co-evolve with the full semantic structure.
        self.head_proj = nn.Parameter(torch.zeros(64, 4))
        nn.init.normal_(self.head_proj, mean=0.0, std=0.01)

        # Minkowski signature (mostly + with time-like -)
        self.register_buffer("ETA", torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0])))

        # --- Spectral Layer Decomposition (Grand Unified Equation) ---
        # Structural layer index for each of the 144 heads (1..12, 12 heads each)
        n_values = torch.arange(1, N_SPECTRAL_LAYERS + 1).repeat_interleave(12).unsqueeze(1).float()
        self.register_buffer("n_values", n_values)

        omega_0 = math.pi
        self.register_buffer("frequencies", n_values * omega_0)
        self.register_buffer("phases", n_values * GOLDEN_RATIO * math.pi)

        # Diagnostics (populated on every get_metric_tensor call)
        self.last_h_attn: Optional[torch.Tensor] = None
        self.last_h_disk: Optional[torch.Tensor] = None

    def _init_head_proj(self, V_bridge: torch.Tensor):
        """Initialize the learnable head->4D proj from the terrain bridge slice (for bootstrap).
        Called from ingest after V_bridge is available.
        """
        with torch.no_grad():
            init = V_bridge[:64, :].clone()
            if init.shape == (64, 4):
                self.head_proj.data.copy_(init)
            else:
                # fallback small random
                self.head_proj.data.normal_(0, 0.01)

    def get_metric_tensor(
        self,
        pos: torch.Tensor,
        V_bridge: torch.Tensor,
        tau: Union[float, torch.Tensor],
        disk_positions: Optional[torch.Tensor] = None,
        disk_masses: Optional[torch.Tensor] = None,
        physics_tuning: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Compute the effective 4x4 metric tensor at a 4D spacetime point for a given tau.

        Args:
            pos: (4,) current 4-position of the test geodesic
            V_bridge: (768, 4) PCA coordinate bridge
            tau: proper time in [0, 1] (0 = syntax, 1 = deep semantics)
            disk_positions: (N, 4) active accretion disk particle positions
            disk_masses: (N,) corresponding masses
            physics_tuning: optional override dict (falls back to module PHYSICS_TUNING)
        """
        device = pos.device
        dtype = pos.dtype
        tuning = physics_tuning or PHYSICS_TUNING

        tau_t = torch.as_tensor(tau, device=device, dtype=dtype)

        # Project position into semantic space to "query" the transplanted field
        z = torch.matmul(V_bridge, pos)  # (768,)
        f_Q = torch.matmul(self.W_Q, z)  # (144, 64)
        f_K = torch.matmul(self.W_K, z)

        # Reduce to 4D using the learnable head projection (Phase 2 architectural fix)
        f_Q_4d = torch.matmul(f_Q, self.head_proj)
        f_K_4d = torch.matmul(f_K, self.head_proj)

        # --- THE SPECTRAL CHIRP (Grand Unified Equation) ---
        # Map tau [0,1] → active structural layer n_active [1,12]
        n_active = torch.tensor(1.0, device=device, dtype=dtype) + 11.0 * tau_t

        # C^∞ Gaussian bandpass (smooth for autograd)
        resonance_envelope = torch.exp(
            -((self.n_values - n_active) ** 2) / (2.0 * (self.sigma ** 2))
        )

        # Harmonic wave part
        wave_mask = torch.sin(self.frequencies * tau_t + self.phases)
        active_mask = wave_mask * resonance_envelope

        f_Q_4d_masked = f_Q_4d * active_mask

        scale = 1.0 / math.sqrt(self.head_dim)
        h_Q_K = torch.einsum("hi,hj->ij", f_Q_4d_masked, f_K_4d)
        h_K_Q = torch.einsum("hi,hj->ij", f_K_4d, f_Q_4d_masked)
        h_attn = 0.5 * (h_Q_K + h_K_Q) * scale

        h_scale = tuning.get("h_attn_scale", 3.0)
        h_attn = torch.tanh(h_attn) * h_scale

        # --- Disk Gravity Context (accretion memory as curvature source) ---
        h_disk = torch.zeros((4, 4), device=device, dtype=dtype)
        if disk_positions is not None and disk_masses is not None and len(disk_positions) > 0:
            dist_vec = pos.unsqueeze(0) - disk_positions
            r = torch.sqrt((dist_vec ** 2).sum(dim=-1) + 1e-5)
            from wells_core.config import G_CONST as _G_CONST
            phi_scalar = (_G_CONST * disk_masses / r).sum()

            d_scale = tuning.get("disk_phi_scale", 0.012)
            phi_scalar = torch.tanh(phi_scalar) * d_scale

            h_disk[0, 0] = -2.0 * phi_scalar
            h_disk[1, 1] = 2.0 * phi_scalar
            h_disk[2, 2] = 2.0 * phi_scalar
            h_disk[3, 3] = 2.0 * phi_scalar

        # Store last values for diagnostics / observability
        self.last_h_attn = h_attn.detach().clone()
        self.last_h_disk = h_disk.detach().clone()

        return self.ETA + h_attn + h_disk

    def extra_repr(self) -> str:
        return f"heads={self.num_heads_total}, head_dim={self.head_dim}, sigma={self.sigma}"
