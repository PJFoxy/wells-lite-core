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
Lightweight Phase 1 tests for diagnostics + tuning utilities.
These do not require full model weights or long generations.
"""

import torch
from wells_core.utils.diagnostics import PhysicsState, FlightStep, FlightTrace, summarize_metric, compute_disk_stats
from wells_core.utils.tuning import TuningSweeper


def test_flight_step_and_trace_dataclasses():
    step = FlightStep(tau=0.25, pos=[1., 2., 0., 0.1], vel=[0.1, 1., 0., 0.], g00=-0.3, scatter_mag=1.2)
    assert step.tau == 0.25
    assert step.scatter_potential is None

    trace = FlightTrace(token_idx=42, flight_steps=4, steps=[step])
    assert trace.token_idx == 42
    assert len(trace.steps) == 1
    assert trace.g00_range == (0.0, 0.0)  # default


def test_physics_state_roundtrip():
    state = PhysicsState(
        bh_mass=250.0,
        active_particles=12,
        disk_total_mass=45.3,
        quantum_amplitude=0.12,
        redshift_rate=0.1,
        last_g00=-0.42,
        last_g00_range=(-0.5, -0.1),
        last_effective_layer=8.7,
        last_effective_layer_range=(3.2, 11.1),
        last_scatter_mag=2.1,
        last_pos_norm=2.8,
        local_singularity_size=7,
        global_singularity_size=1234,
        effective_temperature=1.18,
    )
    d = state.to_dict(include_trace=False)
    assert d["bh_mass"] == 250.0
    assert d["last_effective_layer"] == 8.7
    assert "last_flight_trace" not in d or d["last_flight_trace"] is None


def test_summarize_metric_and_disk_stats():
    g = torch.diag(torch.tensor([-1.0, 1.1, 0.9, 1.05]))
    summ = summarize_metric(g)
    assert "g00" in summ
    assert abs(summ["g00"] + 1.0) < 1e-5

    # Fake disk state (B, N, C_STRIDE) style
    p_state = torch.zeros(1, 8, 14)
    p_state[0, :3, 0:3] = torch.tensor([[1., 0., 0.], [0., 2., 0.], [0., 0., 0.5]])
    p_state[0, :3, 8] = torch.tensor([1.5, 0.8, 2.1])
    p_state[0, :3, 13] = 1.0  # active

    active = p_state[0, :, 13] == 1.0
    stats = compute_disk_stats(p_state[0], active)
    assert stats["total_mass"] > 4.0
    assert stats["mean_r"] > 0.0


def test_tuning_sweeper_scoring_logic():
    # Minimal fake engine that the sweeper can call
    class FakeEngine:
        def __init__(self):
            self.physics_trace = []
            self.last_effective_layer = 6.5
            self.last_effective_layer_range = (3.0, 10.0)
            self.last_scatter_mag = 1.8
            self.last_pos_norm = 2.9
            self.quantum_amplitude = 0.08
            self.active_counts = type("C", (), {"sum": lambda s: torch.tensor(7)})()
            self.bh_mass = 180.0

        def generate(self, prompt, max_tokens=3, **kw):
            # Return something with a few unique words
            return "field geodesic curvature test particle orbit"

        def update_physics_tuning(self, **kw):
            pass

    def factory():
        return FakeEngine()

    sw = TuningSweeper(factory)
    res = sw.grid_search(
        {"scatter_strength": [2.0, 2.5], "restoring_k": [0.2]},
        max_tokens=3,
        prompt="test",
        verbose=False,
    )

    assert "best_params" in res
    assert res["best_score"] > 0.0
    assert "trials" in res and res["trials"] > 0
