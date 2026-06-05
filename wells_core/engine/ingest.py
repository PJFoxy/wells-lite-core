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
wells_core.engine.ingest
GPT-2 weight transplant bootstrap (Phase 0 only).

This is the "warm start" that lets us stand up a working physics-native engine
immediately. The long-term goal (Phase 2) is to move to physics-first training
where the metric field, scattering nodes, and eventually the terrain itself
are learned from scratch or continued-pretrained without transformer ancestry.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from transformers import GPT2Model

from wells_core.config import (
    DEVICE,
    EMBED_DIM,
    VOCAB_SIZE,
    PHYSICS_TUNING,
    SEMANTIC_SPREAD,
    GOLDEN_RATIO,
    PAULI_ORBIT_RADIUS,
)
from wells_core.terrain import SpacetimeTerrain
from wells_core.geodesic import SpectralScatteringField


def ingest_gpt2_weights(target: Any) -> None:
    """
    Download GPT-2-small (124M) and transplant into a MotherSingularity or
    standalone WellsLiteCore instance.

    Side effects on target:
      - embedding.weight
      - spectral_wave (stored separately)
      - head.weight (tied)
      - norm (ln_f)
      - unified_field.W_Q / W_K  (144 heads collapsed from 12 layers)
      - token_positions / masses / charges / V_bridge via SpacetimeTerrain
      - scattering_field (36k nodes from FFN)

    The target must have:
      - embedding: nn.Embedding
      - unified_field: SpacetimeMetricField
      - norm, head (optional)
      - physics_tuning (dict)
    """
    print("⏳ Downloading GPT-2 (124M) weights for bootstrap...")
    gpt2 = GPT2Model.from_pretrained("gpt2").to(DEVICE)

    with torch.no_grad():
        # 1. Embeddings + tied head
        target.embedding.weight.copy_(gpt2.wte.weight)
        device = target.embedding.weight.device
        indices = torch.arange(VOCAB_SIZE, device=device).float()
        wave = torch.sin(indices * 0.1).unsqueeze(1) * 0.1
        target.spectral_wave = wave

        if hasattr(target, "head") and target.head is not None:
            target.head.weight.copy_(gpt2.wte.weight)

        # 2. Final norm
        if hasattr(target, "norm") and target.norm is not None:
            target.norm.weight.copy_(gpt2.ln_f.weight)
            if hasattr(gpt2.ln_f, "bias") and gpt2.ln_f.bias is not None:
                target.norm.bias.copy_(gpt2.ln_f.bias)

        # 3. Collapse 12 layers × 12 heads into unified 144-head metric field
        print("🌌 Collapsing 12 discrete attention layers → unified SpacetimeMetricField...")
        W_Q_all = []
        W_K_all = []
        for hf_block in gpt2.h:
            qkv_w = hf_block.attn.c_attn.weight.t()
            q_w, k_w, _ = qkv_w.chunk(3, dim=0)
            W_Q_all.append(q_w.view(12, 64, EMBED_DIM))
            W_K_all.append(k_w.view(12, 64, EMBED_DIM))

        unified_Q = torch.cat(W_Q_all, dim=0)
        unified_K = torch.cat(W_K_all, dim=0)
        target.unified_field.W_Q.data.copy_(unified_Q)
        target.unified_field.W_K.data.copy_(unified_K)
        print("✅ 144 heads superposed into metric field.")

        # 4. Build 4D Pauli + PCA terrain (this also sets V_bridge)
        print("🗺️ Mapping semantic topology (PCA + Pauli Exclusion)...")
        # We delegate to the terrain object if present, else build directly
        if hasattr(target, "terrain") and target.terrain is not None:
            # terrain was already constructed in __init__ using the (now updated) embedding
            # Rebuild to pick up the real GPT-2 embedding distribution
            target.terrain._build()
            target.V_bridge = target.terrain.V_bridge
            target.token_positions = target.terrain.token_positions
            target.token_masses = target.terrain.token_masses
            target.token_charges = target.terrain.token_charges
        else:
            # Fallback path (standalone before terrain wired)
            weights = target.embedding.weight.data
            centered = weights - torch.mean(weights, dim=0)
            U, S, V = torch.pca_lowrank(centered, q=4)
            target.V_bridge = V
            base_pos = U * S.unsqueeze(0) * SEMANTIC_SPREAD
            idxs = torch.arange(VOCAB_SIZE, device=weights.device).float()
            phi = idxs * GOLDEN_RATIO * math.pi
            theta = torch.acos(1.0 - 2.0 * (idxs + 0.5) / VOCAB_SIZE)
            jitter = torch.stack([
                torch.sin(theta) * torch.cos(phi),
                torch.sin(theta) * torch.sin(phi),
                torch.cos(theta),
                torch.sin(idxs * 0.1),
            ], dim=1)
            target.token_positions = base_pos + (jitter * PAULI_ORBIT_RADIUS)
            target.token_masses = torch.norm(weights, p=2, dim=1)
            target.token_charges = torch.sign(U[:, 0])

        # Phase 2: initialize the learnable head->4D projection in the metric from the (now final) bridge
        if hasattr(target, 'unified_field') and hasattr(target.unified_field, '_init_head_proj') and getattr(target, 'V_bridge', None) is not None:
            target.unified_field._init_head_proj(target.V_bridge)

        # 5. Scattering nodes (FFN → 4D continuous deflectors)
        tuning = getattr(target, "physics_tuning", PHYSICS_TUNING)
        print("🌌 Mapping FFN weights → Spectral Scattering Nodes...")
        target.scattering_field = SpectralScatteringField(
            gpt2,
            target.V_bridge,
            sigma_s=tuning.get("scatter_sigma_s", 0.55),
            sigma_tau=tuning.get("scatter_sigma_tau", 0.18),
            strength=tuning.get("scatter_strength", 2.5),
            init_random=False,  # continued pretraining from GPT-2 transplant
        )
        print("✅ 36,864 Scattering Nodes deployed.")

    print("✅ GPT-2 weight transplant complete. Physics substrate is live.")
