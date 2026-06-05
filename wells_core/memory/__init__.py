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
wells_core.memory
Long-term structure and retrieval:
    - SingularityIndex: HNSW-backed "black hole" memory (local + global)
    - Accretion disk: live particle state (the working context)
    - Consolidation: deep-sleep DBSCAN clustering into the global singularity
"""

from .singularity_index import SingularityIndex, GLOBAL_SINGULARITY
from .accretion_disk import AccretionDisk
from .consolidation import consolidate_local_singularities, deep_sleep_consolidation

__all__ = [
    "SingularityIndex",
    "GLOBAL_SINGULARITY",
    "AccretionDisk",
    "consolidate_local_singularities",
    "deep_sleep_consolidation",
]
