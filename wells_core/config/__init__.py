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
wells_core.config
Central configuration, cosmological constants, and validated PHYSICS_TUNING.
Physics is the architecture — this module owns the tunable "laws" of the substrate.
"""

from .physics_tuning import (
    PHYSICS_TUNING,
    DEFAULT_PHYSICS_TUNING,
    validate_physics_tuning,
    update_physics_tuning,
    PhysicsTuning,
    # Re-export key constants for convenience
    EMBED_DIM,
    VOCAB_SIZE,
    N_PARTICLES_MAX,
    HORIZON_RES,
    BATCH_SIZE,
    GOLDEN_RATIO,
    PAULI_ORBIT_RADIUS,
    SEMANTIC_SPREAD,
    N_SPECTRAL_LAYERS,
    BASE_SPECTRAL_FREQ,
    SPECTRAL_CHIRP_RATE,
    LAYER_FREQUENCIES,
    N_GRAV_LAYERS,
    G_CONST,
    C_SPEED,
    DT,
    SCHWARZSCHILD_M,
    KERR_SPIN_A,
    ACCRETION_DRAG,
    HAWKING_TEMP_BASE,
    PRIVACY_MASS_THRESHOLD,
    DEEP_FREEZE_DIR,
    HNSW_M,
    HNSW_EF,
    DISK_I_O_THREADS,
    C_STRIDE,
    FLAG_DEAD,
    FLAG_ACTIVE,
    FLAG_IN_FALL,
    FLAG_RADIATED,
    # Runtime
    DEVICE,
    ACCELERATOR,
)

__all__ = [
    "PHYSICS_TUNING",
    "DEFAULT_PHYSICS_TUNING",
    "validate_physics_tuning",
    "update_physics_tuning",
    "PhysicsTuning",
    "EMBED_DIM",
    "VOCAB_SIZE",
    "N_PARTICLES_MAX",
    "HORIZON_RES",
    "BATCH_SIZE",
    "N_GRAV_LAYERS",
    "GOLDEN_RATIO",
    "PAULI_ORBIT_RADIUS",
    "SEMANTIC_SPREAD",
    "N_SPECTRAL_LAYERS",
    "N_GRAV_LAYERS",
    "G_CONST",
    "C_SPEED",
    "DT",
    "SCHWARZSCHILD_M",
    "KERR_SPIN_A",
    "ACCRETION_DRAG",
    "HAWKING_TEMP_BASE",
    "PRIVACY_MASS_THRESHOLD",
    "DEEP_FREEZE_DIR",
    "HNSW_M",
    "HNSW_EF",
    "C_STRIDE",
    "FLAG_DEAD",
    "FLAG_ACTIVE",
    "FLAG_IN_FALL",
    "FLAG_RADIATED",
    "DEVICE",
    "ACCELERATOR",
]
