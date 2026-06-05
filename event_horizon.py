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
event_horizon.py — Phase 0 compatibility shim (Wells Lite Core)

All real code now lives in the clean, modular wells_core/ package.

Old scripts that do:
    from event_horizon import EventHorizonEngine, MotherSingularity, ...
will continue to work and will receive the new WellsLiteCore implementation.

New code should import from:
    from wells_core import WellsLiteCore, MotherSingularity
    from wells_core.config import PHYSICS_TUNING
    from wells_core.engine import ingest_gpt2_weights
"""

import warnings

warnings.warn(
    "event_horizon.py is now a thin compatibility shim. "
    "The ~1800-line monolith has been modularized into wells_core/ as part of Phase 0. "
    "Please migrate imports to wells_core.* . This shim will be removed after Phase 1.",
    DeprecationWarning,
    stacklevel=2,
)

# Re-exports (the new implementations)
from wells_core import (
    WellsLiteCore as EventHorizonEngine,
    MotherSingularity,
    GLOBAL_SINGULARITY,
)
from wells_core.engine import ingest_gpt2_weights
from wells_core.memory import SingularityIndex
from wells_core.config import (
    # Model geometry
    EMBED_DIM,
    VOCAB_SIZE,
    N_PARTICLES_MAX,
    HORIZON_RES,
    BATCH_SIZE,
    N_GRAV_LAYERS,
    # Topology
    GOLDEN_RATIO,
    PAULI_ORBIT_RADIUS,
    SEMANTIC_SPREAD,
    # Spectral
    N_SPECTRAL_LAYERS,
    BASE_SPECTRAL_FREQ,
    SPECTRAL_CHIRP_RATE,
    LAYER_FREQUENCIES,
    # Physics
    G_CONST,
    C_SPEED,
    DT,
    SCHWARZSCHILD_M,
    KERR_SPIN_A,
    ACCRETION_DRAG,
    HAWKING_TEMP_BASE,
    PRIVACY_MASS_THRESHOLD,
    # Memory
    DEEP_FREEZE_DIR,
    HNSW_M,
    HNSW_EF,
    DISK_I_O_THREADS,
    # SoA layout
    C_STRIDE,
    FLAG_DEAD,
    FLAG_ACTIVE,
    FLAG_IN_FALL,
    FLAG_RADIATED,
    # Tuning (the live mutable dict)
    PHYSICS_TUNING,
    # Hardware
    DEVICE,
    ACCELERATOR,
)

# Also expose the validated update helper
from wells_core.config.physics_tuning import (
    DEFAULT_PHYSICS_TUNING,
    validate_physics_tuning,
    update_physics_tuning as update_physics_tuning_dict,
    PhysicsTuning,
)

__all__ = [
    "EventHorizonEngine",
    "MotherSingularity",
    "SingularityIndex",
    "GLOBAL_SINGULARITY",
    "ingest_gpt2_weights",
    "PHYSICS_TUNING",
    "DEVICE",
    # ... (many more via the froms above)
]
