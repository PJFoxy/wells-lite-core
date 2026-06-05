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

"""Integration smoke test — requires GPT-2 download on first run (cached after)."""
import pytest
import torch

from wells_core import WellsLiteCore, MotherSingularity


@pytest.mark.slow
def test_standalone_boot_and_forward():
    engine = WellsLiteCore(start_background=False)
    logits = engine(17)
    assert logits.shape[-1] == 50257
    assert hasattr(engine, "last_effective_layer")
    assert 1.0 <= engine.last_effective_layer <= 12.0


@pytest.mark.slow
def test_mother_binding():
    mother = MotherSingularity()
    e1 = WellsLiteCore(start_background=False, mother=mother)
    e2 = WellsLiteCore(start_background=False, mother=mother)
    assert e1.embedding is e2.embedding
    assert e1.unified_field is e2.unified_field
    _ = e1(5)
    _ = e2(99)
