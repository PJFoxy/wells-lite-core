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

"""run_singularity_demo_fixed_v3.py (legacy)

A corrected demo that:
- Imports missing symbols into fastapi_server.
- Runs inside an asyncio event loop.
- Absorbs tokens using proper vectors and metadata.
- Saves and consolidates the global singularity.

Legacy script; see wells_core/memory/consolidation.py and demos/ for current usage.
"""

import sys
import os
import time
import asyncio
import numpy as np

# Ensure the project root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

# Updated legacy script for current modular layout (no direct event_horizon dep).
from wells_core import GLOBAL_SINGULARITY
from wells_core.config import EMBED_DIM
from fastapi_server import Session
from deep_sleep_consolidation import main as consolidate_global

def absorb_tokens_into_singularity(target_singularity, tokens, mass_value):
    """Helper to embed and absorb tokens into a SingularityIndex.
    Generates a random semantic vector of size EMBED_DIM and creates
    a metadata dict containing the token string, timestamp and mass.
    """
    for token in tokens:
        vector = np.random.randn(EMBED_DIM).astype(np.float32)
        meta = {
            "token_str": token,
            "timestamp": time.time(),
            "mass": mass_value,
        }
        target_singularity.absorb(vector, meta)
        print(f" [+] Absorbed '{token}' (mass {mass_value}) into {target_singularity}")

async def async_main():
    print("🌌 Booting Multiverse Demo...\n")

    # Create two async sessions (each gets its own local singularity)
    sess_a = Session()
    sess_a.start()
    sess_b = Session()
    sess_b.start()
    print(f"[*] Created sessions A={sess_a.session_id}, B={sess_b.session_id}\n")

    # Absorb common low‑mass tokens into the global singularity
    print("[*] Feeding common tokens into GLOBAL_SINGULARITY...")
    common_tokens = ["the", "def", "return"]
    absorb_tokens_into_singularity(GLOBAL_SINGULARITY, common_tokens, mass_value=1.0)

    # Absorb high‑mass secret tokens into each session's local singularity
    print("\n[*] Feeding secret tokens into local singularities...")
    print(f"   -> Session A ({sess_a.session_id})")
    absorb_tokens_into_singularity(sess_a.local_singularity, ["aws_key_12345"], mass_value=10.0)
    print(f"   -> Session B ({sess_b.session_id})")
    absorb_tokens_into_singularity(sess_b.local_singularity, ["db_password_admin"], mass_value=10.0)

    # Persist global index
    print("\n[*] Saving GLOBAL_SINGULARITY to disk...")
    GLOBAL_SINGULARITY.save()

    # Consolidator will be run after session shutdown (moved below)

    # Show results
    print("\n=== GLOBAL_SINGULARITY METADATA ===")
    print(GLOBAL_SINGULARITY.metadata)
    print("\n=== SESSION A LOCAL METADATA ===")
    print(sess_a.local_singularity.metadata)
    print("\n=== SESSION B LOCAL METADATA ===")
    print(sess_b.local_singularity.metadata)

    # Graceful shutdown of sessions
    await sess_a.shutdown()
    await sess_b.shutdown()

    # Run nightly consolidator (deep‑sleep)
    print("\n[*] Running deep‑sleep consolidator...")
    consolidate_global()

def main():
    asyncio.run(async_main())

if __name__ == "__main__":
    main()
