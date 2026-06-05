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
wells_core.terrain.spacetime_terrain
Pure 4D spacetime terrain construction for the vocabulary manifold.

All generation in Wells Lite Core is geodesic trajectories on (or through)
this learnable, data-dependent 4D manifold embedded in semantic space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from wells_core.config import (
    EMBED_DIM,
    VOCAB_SIZE,
    GOLDEN_RATIO,
    PAULI_ORBIT_RADIUS,
    SEMANTIC_SPREAD,
    N_SPECTRAL_LAYERS,
)


@dataclass
class TerrainState:
    """Snapshot of the static 4D vocabulary terrain (for diagnostics / serialization)."""
    token_positions: torch.Tensor  # (VOCAB_SIZE, 4)
    token_masses: torch.Tensor     # (VOCAB_SIZE,)
    token_charges: torch.Tensor    # (VOCAB_SIZE,)
    V_bridge: torch.Tensor         # (768, 4) — 4D -> semantic projection matrix
    spectral_wave: torch.Tensor    # (VOCAB_SIZE, 1) — for launch velocity + acoustic jitter


class SpacetimeTerrain:
    """
    Owns the 4D Pauli-exclusion terrain for the entire vocabulary.

    This replaces the old ad-hoc _build_spacetime_terrain + ingest logic.
    In Phase 2+ this becomes a learnable field (we can backprop into V_bridge,
    the lattice parameters, or even a small network that predicts positions).
    """

    def __init__(
        self,
        embedding: torch.nn.Embedding,
        semantic_spread: float = SEMANTIC_SPREAD,
        pauli_radius: float = PAULI_ORBIT_RADIUS,
        device: Optional[torch.device] = None,
    ):
        self.embedding = embedding
        self.semantic_spread = semantic_spread
        self.pauli_radius = pauli_radius
        self.device = device or embedding.weight.device

        self.token_positions: Optional[torch.Tensor] = None
        self.token_masses: Optional[torch.Tensor] = None
        self.token_charges: Optional[torch.Tensor] = None
        self.V_bridge: Optional[torch.Tensor] = None
        self.spectral_wave: Optional[torch.Tensor] = None

        self._build()

    def _build(self) -> None:
        """Construct the full 4D terrain + bridges. Idempotent."""
        weights = self.embedding.weight.data.to(self.device)

        # 1. Mass = L2 norm (dense semantic tokens are "heavier")
        self.token_masses = torch.norm(weights, p=2, dim=1)

        # 2. PCA for semantic macro-structure (restore variance with S)
        centered = weights - torch.mean(weights, dim=0)
        U, S, V = torch.pca_lowrank(centered, q=4)  # V: (768, 4)

        # The critical bridge: 4D position -> 768D semantic vector for collapse
        self.V_bridge = V  # shape (768, 4)

        base_positions = U * S.unsqueeze(0) * self.semantic_spread

        # 3. Pauli Exclusion Principle — deterministic 4D micro-orbits
        # Golden-ratio Fibonacci lattice projected onto 3-sphere + spectral 4th dim
        indices = torch.arange(VOCAB_SIZE, device=self.device, dtype=torch.float32)

        phi = indices * GOLDEN_RATIO * math.pi
        theta = torch.acos(1.0 - 2.0 * (indices + 0.5) / VOCAB_SIZE)

        jitter_4d = torch.stack(
            [
                torch.sin(theta) * torch.cos(phi),
                torch.sin(theta) * torch.sin(phi),
                torch.cos(theta),
                torch.sin(indices * 0.1),  # ties into spectral wave / acoustic resonance
            ],
            dim=1,
        )

        self.token_positions = base_positions + (jitter_4d * self.pauli_radius)

        # 4. Simple charge proxy (sign of first PC) — used in some legacy force calcs
        self.token_charges = torch.sign(U[:, 0])

        # 5. Spectral wave (separate from embedding; used for launch vel + jitter)
        self.spectral_wave = compute_spectral_wave(VOCAB_SIZE, device=self.device)

        # Sanity
        assert self.token_positions.shape == (VOCAB_SIZE, 4)
        assert self.V_bridge.shape == (EMBED_DIM, 4)

    def get_token_state(self, token_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pos_4d, mass, charge) for a single token."""
        if self.token_positions is None:
            self._build()
        idx = int(token_idx)
        return (
            self.token_positions[idx].clone(),
            self.token_masses[idx].clone(),
            self.token_charges[idx].clone(),
        )

    def project_to_semantic(self, pos_4d: torch.Tensor) -> torch.Tensor:
        """z' = V_bridge @ pos  (the wavefront collapse operator)"""
        if self.V_bridge is None:
            raise RuntimeError("Terrain not built")
        return torch.matmul(self.V_bridge, pos_4d)

    def state_dict(self) -> dict:
        return {
            "token_positions": self.token_positions,
            "token_masses": self.token_masses,
            "token_charges": self.token_charges,
            "V_bridge": self.V_bridge,
            "spectral_wave": self.spectral_wave,
        }

    def load_state_dict(self, state: dict) -> None:
        self.token_positions = state["token_positions"].to(self.device)
        self.token_masses = state["token_masses"].to(self.device)
        self.token_charges = state["token_charges"].to(self.device)
        self.V_bridge = state["V_bridge"].to(self.device)
        self.spectral_wave = state["spectral_wave"].to(self.device)


def build_4d_terrain(
    embedding: torch.nn.Embedding,
    semantic_spread: float = SEMANTIC_SPREAD,
    pauli_radius: float = PAULI_ORBIT_RADIUS,
) -> SpacetimeTerrain:
    """Factory for a fully populated SpacetimeTerrain."""
    return SpacetimeTerrain(embedding, semantic_spread, pauli_radius)


def compute_spectral_wave(vocab_size: int = VOCAB_SIZE, device: Optional[torch.device] = None) -> torch.Tensor:
    """Simple sinusoidal spectral density wave used for launch velocity and acoustic jitter."""
    device = device or torch.device("cpu")
    indices = torch.arange(vocab_size, device=device, dtype=torch.float32)
    angle = indices * 0.1
    wave = torch.sin(angle).unsqueeze(1) * 0.1
    return wave
