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

import os
import glob
import pickle
import time
import numpy as np
import hnswlib

# Legacy deep-sleep script (pre-modularization). Prefer: python -m wells_core.memory.consolidation or from wells_core.memory.consolidation import ...
# Updated for SPDX/Apache-2.0 + current wells_core imports (no more event_horizon monolith dep).

from wells_core.config import EMBED_DIM, DEEP_FREEZE_DIR
from wells_core.memory.singularity_index import GLOBAL_SINGULARITY

# DBSCAN optional (matches wells_core/memory/consolidation.py handling)
try:
    from sklearn.cluster import DBSCAN  # type: ignore
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    DBSCAN = None  # type: ignore

def load_local_singularities():
    """Load all local event_log_*.pkl files and their corresponding HNSW indexes.
    Returns a list of (vectors: np.ndarray, meta_dicts: list[dict]) tuples.
    """
    data = []
    # Find all metadata pickle files
    meta_paths = glob.glob(os.path.join(DEEP_FREEZE_DIR, "event_log_*.pkl"))
    for meta_path in meta_paths:
        # Skip the global shared index
        if "global" in meta_path:
            continue
        # Load metadata dictionary {int_id: meta}
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)
        # Derive the matching index file – same directory, same naming scheme
        # Index filename includes the same name prefix as the metadata file
        index_filename = os.path.basename(meta_path).replace("event_log_", "singularity_").replace(".pkl", ".bin")
        index_path = os.path.join(DEEP_FREEZE_DIR, index_filename)
        if not os.path.exists(index_path):
            print(f"[WARN] Index file missing for {meta_path}, skipping.")
            continue
        # Load the HNSW index
        index = hnswlib.Index(space="cosine", dim=EMBED_DIM)
        # Ensure we keep the same max_elements ceiling as when the index was created
        index.load_index(index_path, max_elements=max(len(metadata) + 10, 50000))
        # Retrieve vectors for all stored ids (metadata keys)
        ids = list(metadata.keys())
        if not ids:
            continue
        vectors = index.get_items(ids)  # shape (N, EMBED_DIM)
        data.append((vectors, [metadata[i] for i in ids]))
    return data

def consolidate_clusters(vectors, metas, eps=0.15, min_samples=50):
    """Run DBSCAN on the provided vectors and absorb cluster centroids into the global singularity.
    Only clusters with at least `min_samples` distinct user identifiers are kept.
    """
    if len(vectors) == 0:
        print("[INFO] No vectors to cluster.")
        return
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(vectors)
    labels = clustering.labels_
    unique_labels = set(labels) - {-1}
    print(f"[INFO] DBSCAN produced {len(unique_labels)} clusters (excluding noise).")
    for label in unique_labels:
        cluster_indices = np.where(labels == label)[0]
        if len(cluster_indices) < min_samples:
            continue
        # Extract user IDs if present in meta, otherwise fall back to token_id count
        user_ids = set()
        for idx in cluster_indices:
            meta = metas[idx]
            uid = meta.get("user_id") or meta.get("session_id")
            if uid is not None:
                user_ids.add(uid)

        # Fallback: if no user/session ids are present (common in current absorb paths),
        # use cluster size or distinct token_ids as a proxy for "importance".
        if len(user_ids) == 0:
            token_ids = {m.get("token_id") for m in (metas[i] for i in cluster_indices) if m.get("token_id") is not None}
            effective_count = max(len(cluster_indices), len(token_ids))
        else:
            effective_count = len(user_ids)

        if effective_count < min_samples:
            # Not enough distinct users/sessions/tokens – skip this cluster
            continue
        cluster_vecs = vectors[cluster_indices]
        centroid = np.mean(cluster_vecs, axis=0).astype(np.float32)
        meta = {
            "cluster_id": int(label),
            "size": int(len(cluster_indices)),
            "timestamp": time.time(),
            "distinct_users": int(len(user_ids)),
        }
        # Absorb into the global singularity
        GLOBAL_SINGULARITY.absorb(centroid, meta)
        print(f"[INFO] Absorbed cluster {label} (size={len(cluster_indices)}, users={len(user_ids)}) into GLOBAL_SINGULARITY.")

def purge_local_files():
    """Delete all local event_log_*.pkl and matching index files after successful consolidation."""
    meta_paths = glob.glob(os.path.join(DEEP_FREEZE_DIR, "event_log_*.pkl"))
    for meta_path in meta_paths:
        # Skip the global shared index
        if "global" in meta_path:
            continue
        try:
            os.remove(meta_path)
            print(f"[INFO] Removed metadata file {meta_path}")
        except OSError as e:
            print(f"[WARN] Could not delete {meta_path}: {e}")
        # Also remove the matching index file
        index_filename = os.path.basename(meta_path).replace("event_log_", "singularity_").replace(".pkl", ".bin")
        index_path = os.path.join(DEEP_FREEZE_DIR, index_filename)
        try:
            if os.path.exists(index_path):
                os.remove(index_path)
                print(f"[INFO] Removed local index file {index_path}")
        except OSError as e:
            print(f"[WARN] Could not delete index file {index_path}: {e}")
    # The global index file is shared; delete it only if no metadata files remain
    remaining = glob.glob(os.path.join(DEEP_FREEZE_DIR, "event_log_*.pkl"))
    if not remaining:
        # Global index uses name "global"
        index_path = os.path.join(DEEP_FREEZE_DIR, f"singularity_global_{EMBED_DIM}.bin")
        try:
            if os.path.exists(index_path):
                os.remove(index_path)
                print(f"[INFO] Removed global index file {index_path}")
        except OSError as e:
            print(f"[WARN] Could not delete global index file {index_path}: {e}")

def main():
    # SAFETY: Running this while the FastAPI server is live can race with
    # ongoing absorb() calls into GLOBAL_SINGULARITY and local indexes.
    # In production, gate this job behind a lockfile, health-check, or maintenance window.
    print("[INFO] Deep-sleep consolidator starting. Ensure no live server is writing to the indexes.")

    # Load all local singularities
    local_data = load_local_singularities()
    if not local_data:
        print("[INFO] No local singularity data found – exiting.")
        return
    # Concatenate all vectors and metas
    all_vectors = np.vstack([v for v, _ in local_data])
    all_metas = [m for _, metas in local_data for m in metas]
    # Run clustering and absorb centroids into the global singularity
    consolidate_clusters(all_vectors, all_metas)
    # Persist the updated global singularity
    GLOBAL_SINGULARITY.save()
    # Optionally purge local files
    purge_local_files()
    print("[INFO] Deep‑Sleep consolidation complete.")

if __name__ == "__main__":
    main()
