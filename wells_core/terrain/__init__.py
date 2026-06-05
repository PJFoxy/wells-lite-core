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
wells_core.terrain
4D spacetime token manifold + Pauli Exclusion Principle.

This is Component 0 of Wells Lite Core:
    - Semantic macro-structure via PCA on embeddings (restored variance)
    - Quantum exclusion micro-orbits via Golden-Ratio Fibonacci lattice on 3-sphere
    - V_bridge: the differentiable (in future training) 4D <-> 768D coordinate system
    - token masses, charges for physics interactions
"""

from .spacetime_terrain import (
    SpacetimeTerrain,
    build_4d_terrain,
    compute_spectral_wave,
)

__all__ = [
    "SpacetimeTerrain",
    "build_4d_terrain",
    "compute_spectral_wave",
]
