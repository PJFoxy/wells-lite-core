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
wells_core.metric
SpacetimeMetricField: the unified geometric substrate that replaces attention.

Generation = geodesic trajectories through a learnable, data-dependent spacetime metric.
The metric receives contributions from:
  - Spectral chirp (Grand Unified Equation) — syntax at low tau → semantics at high tau
  - Accretion disk gravity (context mass)
  - (future) learned perturbations
"""

from .spacetime_metric import SpacetimeMetricField

__all__ = ["SpacetimeMetricField"]
