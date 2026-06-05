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
Wells Lite Core
A physics-native foundation model (zero transformers, zero attention).

Generation = geodesic trajectories through a learnable spacetime metric.
Non-linear reasoning = continuous 4D scattering nodes.
Everything respects geometric, causal, and conservation-like principles.
"""

from wells_core.config import (
    PHYSICS_TUNING,
    validate_physics_tuning,
    update_physics_tuning as update_physics_tuning_dict,
)
from wells_core.engine.wells_lite_core import (
    WellsLiteCore,
    MotherSingularity,
    EventHorizonEngine,  # alias for transition
)
from wells_core.memory import GLOBAL_SINGULARITY, SingularityIndex
from wells_core.utils.diagnostics import PhysicsState, FlightStep, FlightTrace
from wells_core.utils.tuning import TuningSweeper, auto_calibrate

# Phase 2 training
from wells_core.training import PhysicsTrainer, combined_physics_loss, lm_cross_entropy, physics_residual_loss

__version__ = "0.2.0-phase1"

__all__ = [
    "WellsLiteCore",
    "MotherSingularity",
    "EventHorizonEngine",
    "GLOBAL_SINGULARITY",
    "SingularityIndex",
    "PHYSICS_TUNING",
    "validate_physics_tuning",
    "PhysicsState",
    "FlightStep",
    "FlightTrace",
    "TuningSweeper",
    "auto_calibrate",
    "PhysicsTrainer",
    "combined_physics_loss",
    "lm_cross_entropy",
    "physics_residual_loss",
]
