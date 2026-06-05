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

"""Lightweight terrain tests (no GPT-2 ingest)."""
import torch
from wells_core.config import DEVICE, EMBED_DIM, VOCAB_SIZE
from wells_core.terrain import SpacetimeTerrain, build_4d_terrain, compute_spectral_wave


def test_spectral_wave_shape():
    wave = compute_spectral_wave(100, device=DEVICE)
    assert wave.shape == (100, 1)


def test_terrain_builds_from_fake_embedding():
    # Fake embedding to avoid downloading GPT-2 in unit tests
    emb = torch.nn.Embedding(VOCAB_SIZE, EMBED_DIM).to(DEVICE)
    terrain = build_4d_terrain(emb)
    assert terrain.token_positions.shape == (VOCAB_SIZE, 4)
    assert terrain.V_bridge.shape == (EMBED_DIM, 4)
    assert terrain.token_masses.shape == (VOCAB_SIZE,)
    assert terrain.spectral_wave is not None

    pos, mass, charge = terrain.get_token_state(42)
    assert pos.shape == (4,)
    z = terrain.project_to_semantic(pos)
    assert z.shape == (EMBED_DIM,)
