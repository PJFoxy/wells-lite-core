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
wells_core.memory.singularity_index
HNSW-backed singularity for long-term memory (Hawking radiation retrieval).

Items that cross the event horizon are absorbed here.
Retrieval = "Hawking radiation" of semantically similar past events.
"""

from __future__ import annotations

import os
import pickle
import threading
from typing import Any, Dict, List, Optional

import hnswlib

from wells_core.config import (
    EMBED_DIM,
    DEEP_FREEZE_DIR,
    HNSW_M,
    HNSW_EF,
)


class SingularityIndex:
    """
    Thread-safe HNSW index + metadata store representing a black hole's memory.
    Each engine/session owns a local one; there is also a shared GLOBAL_SINGULARITY.
    """

    def __init__(
        self,
        dim: int = EMBED_DIM,
        max_elements: int = 100_000,
        index_name: str = "global",
    ):
        self.dim = dim
        self.index_name = index_name
        self.index_path = os.path.join(DEEP_FREEZE_DIR, f"singularity_{index_name}_{dim}.bin")
        self.map_path = os.path.join(DEEP_FREEZE_DIR, f"event_log_{index_name}_{dim}.pkl")

        self.idx = hnswlib.Index(space="cosine", dim=dim)
        if os.path.exists(self.index_path):
            print(f"⚫ Singularity [{index_name}] detected. Loading...")
            self.idx.load_index(self.index_path, max_elements=max_elements)
            with open(self.map_path, "rb") as f:
                self.metadata: Dict[int, Dict[str, Any]] = pickle.load(f)
        else:
            print(f"✨ Forming new Singularity [{index_name}]...")
            self.idx.init_index(max_elements=max_elements, ef_construction=HNSW_EF, M=HNSW_M)
            self.metadata = {}

        self.lock = threading.Lock()

    def absorb(self, vector: Any, meta_dict: Dict[str, Any]) -> int:
        """Consume a particle (embedding) into the singularity."""
        vector = vector.reshape(1, -1).astype("float32")
        with self.lock:
            int_id = len(self.metadata)
            self.idx.add_items(vector, [int_id])
            self.metadata[int_id] = meta_dict
            return int_id

    def save(self) -> None:
        """Atomic persist of index + metadata."""
        with self.lock:
            tmp_index = self.index_path + ".tmp"
            tmp_map = self.map_path + ".tmp"
            self.idx.save_index(tmp_index)
            with open(tmp_map, "wb") as f:
                pickle.dump(self.metadata, f)
            os.replace(tmp_index, self.index_path)
            os.replace(tmp_map, self.map_path)

    def radiate(self, query_vector: Any, k: int = 5) -> List[Dict[str, Any]]:
        """Thread-safe semantic retrieval (Hawking radiation)."""
        with self.lock:
            n = len(self.metadata)
            if n == 0:
                return []
            safe_k = min(k, n)
            q = query_vector.reshape(1, -1).astype("float32")
            labels, distances = self.idx.knn_query(q, k=safe_k)
            results = []
            for label, dist in zip(labels[0], distances[0]):
                if label in self.metadata:
                    res = self.metadata[label].copy()
                    res["dist"] = dist
                    results.append(res)
            return results

    def __len__(self) -> int:
        return len(self.metadata)


# Module-level shared "Mother" memory (all sessions can radiate from it)
GLOBAL_SINGULARITY = SingularityIndex(EMBED_DIM, max_elements=10_000_000, index_name="global")
