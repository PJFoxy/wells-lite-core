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
wells_core.utils
Research & observability utilities (Phase 1+).

- diagnostics: PhysicsState, FlightTrace, helpers for full internal state exposure.
- tuning: (to be added) sweeper + auto-calibration.
"""

from .diagnostics import (
    PhysicsState,
    FlightStep,
    FlightTrace,
    summarize_metric,
    compute_disk_stats,
)
from .tuning import TuningSweeper, auto_calibrate

__all__ = [
    "PhysicsState",
    "FlightStep",
    "FlightTrace",
    "summarize_metric",
    "compute_disk_stats",
    "TuningSweeper",
    "auto_calibrate",
]
