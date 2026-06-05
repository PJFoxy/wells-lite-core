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

"""Basic unit tests for config and physics tuning (no heavy deps)."""
import pytest
from wells_core.config import (
    PHYSICS_TUNING,
    validate_physics_tuning,
    DEFAULT_PHYSICS_TUNING,
    EMBED_DIM,
    VOCAB_SIZE,
)


def test_constants_sane():
    assert EMBED_DIM == 768
    assert VOCAB_SIZE == 50257
    assert isinstance(PHYSICS_TUNING, dict)


def test_validate_roundtrip():
    clean = validate_physics_tuning({"h_attn_scale": 4.2, "scatter_strength": 1.5})
    assert clean["h_attn_scale"] == 4.2
    assert clean["scatter_strength"] == 1.5
    # Unknown keys ignored
    clean2 = validate_physics_tuning({"foo": 99, "disk_phi_scale": 0.03})
    assert "foo" not in clean2
    assert clean2["disk_phi_scale"] == 0.03


def test_defaults_present():
    for k in DEFAULT_PHYSICS_TUNING:
        assert k in PHYSICS_TUNING
