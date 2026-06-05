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
wells_core.geodesic
Geodesic integration, Christoffel symbols, and non-linear scattering nodes.

This package implements the "physics MLP" of Wells Lite Core:
    - Continuous 4D scattering nodes (harvested from GPT-2 FFN, will become native)
    - RK4 integration through the dynamic metric
    - Christoffel connection for covariant derivatives
"""

from .scattering import SpectralScatteringField
from .integrator import (
    compute_christoffel_symbols,
    compute_geodesic_derivatives,
    rk4_geodesic_step,
)

__all__ = [
    "SpectralScatteringField",
    "compute_christoffel_symbols",
    "compute_geodesic_derivatives",
    "rk4_geodesic_step",
]
