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
wells_core.memory.consolidation
Deep-sleep consolidation: DBSCAN clustering of local singularities into the global Mother Singularity.

This is the "cosmological consolidation" mechanism — local episodic memory
is periodically clustered and promoted into long-term shared structure
(Pauli + PCA terrain + global index).
"""

from __future__ import annotations

import glob
import os
import pickle
from typing import Any, Dict, List, Tuple

import numpy as np
import hnswlib

from wells_core.config import EMBED_DIM, DEEP_FREEZE_DIR
from wells_core.memory.singularity_index import GLOBAL_SINGULARITY, SingularityIndex

# DBSCAN is optional (deep-sleep research feature)
try:
    from sklearn.cluster import DBSCAN  # type: ignore
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    DBSCAN = None  # type: ignore


def load_local_singularities() -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Load all local singularities into flat arrays.

    Returns (all_vectors: np.ndarray, all_metas: list[dict]) with parallel ordering.
    This allows proper meta selection during clustering (fix for Phase 2 provenance).
    """
    all_vectors_list = []
    all_metas = []
    meta_paths = glob.glob(os.path.join(DEEP_FREEZE_DIR, "event_log_*.pkl"))
    for meta_path in meta_paths:
        if "global" in meta_path:
            continue
        with open(meta_path, "rb") as f:
            metadata: Dict[int, Dict[str, Any]] = pickle.load(f)
        index_filename = os.path.basename(meta_path).replace("event_log_", "singularity_").replace(".pkl", ".bin")
        index_path = os.path.join(DEEP_FREEZE_DIR, index_filename)
        if not os.path.exists(index_path):
            print(f"[consolidation] WARN: missing index for {meta_path}")
            continue
        index = hnswlib.Index(space="cosine", dim=EMBED_DIM)
        index.load_index(index_path, max_elements=max(len(metadata) + 10, 50000))
        ids = list(metadata.keys())
        if not ids:
            continue
        vectors = np.array(index.get_items(ids), dtype=np.float32)
        metas_for_this = [metadata[iid] for iid in ids]
        all_vectors_list.append(vectors)
        all_metas.extend(metas_for_this)
    if not all_vectors_list:
        return np.empty((0, EMBED_DIM), dtype=np.float32), []
    all_vectors = np.vstack(all_vectors_list)
    return all_vectors, all_metas


def consolidate_local_singularities(
    eps: float = 0.35,
    min_samples: int = 2,
    max_clusters: int = 5000,
) -> int:
    """
    Run DBSCAN over all local singularities and absorb cluster centroids
    into the GLOBAL_SINGULARITY.

    Requires scikit-learn. Returns number of new items absorbed into global.
    """
    if not HAS_SKLEARN:
        print("[consolidation] scikit-learn not installed. Skipping DBSCAN consolidation.")
        print("              pip install scikit-learn  # for deep-sleep research feature")
        return 0

    all_vecs, all_metas = load_local_singularities()
    if len(all_vecs) == 0:
        print("[consolidation] No local singularities found.")
        return 0

    print(f"[consolidation] Loaded {len(all_vecs)} vectors from local singularities.")

    clustering = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(all_vecs)  # type: ignore
    labels = clustering.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"[consolidation] DBSCAN found {n_clusters} clusters (eps={eps}).")

    absorbed = 0
    unique_labels = set(labels)
    for lab in unique_labels:
        if lab == -1:
            # Noise: optionally absorb very high-mass outliers later
            continue
        cluster_mask = labels == lab
        cluster_indices = np.where(cluster_mask)[0]
        cluster_vecs = all_vecs[cluster_mask]

        # Centroid as prototype
        centroid = cluster_vecs.mean(axis=0).astype(np.float32)

        # Pick representative meta: the one closest to centroid (preserves real provenance/token info)
        # This fixes the previous placeholder that lost all original metadata.
        if len(cluster_indices) > 0 and len(all_metas) > 0:
            sub_vecs = all_vecs[cluster_indices]
            dists = np.linalg.norm(sub_vecs - centroid, axis=1)
            best_local_idx = cluster_indices[np.argmin(dists)]
            base_meta = all_metas[best_local_idx].copy() if best_local_idx < len(all_metas) else {}
        else:
            base_meta = {}

        # Augment with cluster info, keep original fields like token_id if present
        meta = {
            **base_meta,
            "is_cluster": True,
            "cluster_size": int(cluster_mask.sum()),
            "source": "deep_sleep_consolidation",
            "cluster_id": int(lab),
        }
        # Ensure token_id is int if present
        if "token_id" in meta and meta["token_id"] is not None:
            try:
                meta["token_id"] = int(meta["token_id"])
            except (ValueError, TypeError):
                meta["token_id"] = -1

        GLOBAL_SINGULARITY.absorb(centroid, meta)
        absorbed += 1

        if absorbed >= max_clusters:
            break

    GLOBAL_SINGULARITY.save()
    print(f"[consolidation] Absorbed {absorbed} consolidated prototypes into GLOBAL_SINGULARITY.")
    return absorbed


# Alias for the old module name
deep_sleep_consolidation = consolidate_local_singularities
