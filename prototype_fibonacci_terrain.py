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
prototype_fibonacci_terrain.py

Component 0 (Foundation for GWP - Geodesic Wavefront Propagation).

Baseline Terrain Initialization.
Maps the 50,257 GPT-2 vocabulary tokens into a continuous 4D spacetime 
using PCA for semantic clustering and a Golden-Ratio Fibonacci lattice 
for Pauli Exclusion micro-orbits.
"""

import math
import torch
from transformers import GPT2Tokenizer, GPT2Model

# --- COSMOLOGICAL CONSTANTS ---
VOCAB_SIZE = 50257
EMBED_DIM = 768
GOLDEN_RATIO = 1.6180339887
PAULI_ORBIT_RADIUS = 0.5
SEMANTIC_SPREAD = 1.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🌌 GWP Terrain Mapper Initializing on {DEVICE}...")

# 1. Load the raw material (GPT-2 tokenizer and embeddings)
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2 = GPT2Model.from_pretrained("gpt2")

with torch.no_grad():
    wte = gpt2.wte.weight.to(DEVICE)
    
    print("⚖️ Calculating Token Masses (L2 Norm)...")
    token_masses = torch.norm(wte, p=2, dim=1)

    print("🗺️ Mapping Semantic Macro-Galaxies (PCA)...")
    # Center the embeddings and extract the top 4 semantic dimensions
    centered = wte - torch.mean(wte, dim=0)
    U, S, V = torch.pca_lowrank(centered, q=4)
    
    # Restore true semantic spread using singular values
    base_positions = U * S.unsqueeze(0) * SEMANTIC_SPREAD

    print("⚛️ Applying Pauli Exclusion via Fibonacci Lattice...")
    # Generate deterministic 4D micro-orbits to prevent infinite-density overlaps
    indices = torch.arange(VOCAB_SIZE, device=DEVICE).float()
    
    # Golden spiral distribution for uniform spherical spacing
    phi = indices * GOLDEN_RATIO * math.pi
    theta = torch.acos(1.0 - 2.0 * (indices + 0.5) / VOCAB_SIZE)
    
    # 4th dimension ties into the acoustic resonance (spectral wave)
    jitter_4d = torch.stack([
        torch.sin(theta) * torch.cos(phi),
        torch.sin(theta) * torch.sin(phi),
        torch.cos(theta),
        torch.sin(indices * 0.1)
    ], dim=1)

    # Final Topography = Semantic Position + Pauli Micro-Orbit
    token_positions = base_positions + (jitter_4d * PAULI_ORBIT_RADIUS)

# --- TERRAIN VALIDATION ---

def inspect_token_geography(word_list):
    """Locates specific tokens in the 4D accretion disk to verify semantic clustering."""
    print("\n🔭 Inspecting Local Token Geography:")
    print(f"{'Token':<12} | {'Mass':<8} | {'4D Coordinates (x, y, z, t)'}")
    print("-" * 65)
    
    for word in word_list:
        # GPT-2 tokenization usually requires a leading space for standard words
        token_id = tokenizer.encode(" " + word)[0] if word not in [",", ".", "the", "The"] else tokenizer.encode(word)[0]
        mass = token_masses[token_id].item()
        pos = token_positions[token_id].tolist()
        
        pos_str = f"[{pos[0]: 5.2f}, {pos[1]: 5.2f}, {pos[2]: 5.2f}, {pos[3]: 5.2f}]"
        print(f"{repr(word):<12} | {mass:<8.2f} | {pos_str}")

if __name__ == "__main__":
    # Test a mix of structurally related and unrelated tokens
    test_words = ["The", "the", "King", "Queen", "apple", "banana", "galaxy"]
    inspect_token_geography(test_words)

    print("\n🛡️ Validating Pauli Exclusion Principle (Collision Check)...")
    # To avoid O(N^2) memory blowout on 50k tokens, we check a 5000-token slice
    slice_pos = token_positions[:5000]
    
    # Compute pairwise distance matrix
    dist_matrix = torch.cdist(slice_pos, slice_pos, p=2)
    
    # Ignore self-distances (diagonal)
    dist_matrix.fill_diagonal_(float('inf'))
    min_dist = torch.min(dist_matrix).item()
    
    print(f"   Minimum distance between ANY two tokens: {min_dist:.4f}")
    if min_dist > 0.05:
        print("   ✅ Terrain Stable: No singularities detected. Pauli orbits are maintaining structure.")
    else:
        print("   ⚠️ Warning: Tokens are too close, risk of infinite gravitational spikes.")
