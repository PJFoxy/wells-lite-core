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
wells_core.utils.diagnostics
Rich, observable physics state for debugging, research, and serving.

Phase 1 deliverable: full internal state exposure (metric tensors, trajectories,
effective layer curves, scatter forces with per-layer breakdown, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import torch


@dataclass
class FlightStep:
    """One micro-step (RK4 stage or sub-flight) snapshot."""
    tau: float
    pos: List[float]          # 4D
    vel: List[float]          # 4D
    g00: float
    scatter_mag: float
    scatter_potential: Optional[float] = None
    active_scatter_layers: Optional[int] = None


@dataclass
class FlightTrace:
    """Complete record of one token's geodesic flight."""
    token_idx: int
    flight_steps: int
    start_tau: float = 0.0
    end_tau: float = 1.0
    steps: List[FlightStep] = field(default_factory=list)
    final_pos_norm: float = 0.0
    avg_scatter: float = 0.0
    eff_layer_start: float = 0.0
    eff_layer_end: float = 0.0
    g00_range: Tuple[float, float] = (0.0, 0.0)
    last_metric_diag: Optional[Dict[str, float]] = None  # h_attn, h_disk summaries


@dataclass
class PhysicsState:
    """
    Snapshot of the full observable internal state of a WellsLiteCore at a point in time.
    Use engine.get_physics_diagnostics() to populate.
    """
    # Current engine / disk
    bh_mass: float
    active_particles: int
    disk_total_mass: float
    quantum_amplitude: float
    redshift_rate: float

    # Last geodesic flight
    last_g00: float
    last_g00_range: Tuple[float, float]
    last_effective_layer: float
    last_effective_layer_range: Tuple[float, float]
    last_scatter_mag: float
    last_pos_norm: float
    last_logits_norm: Optional[float] = None

    # Rich Phase 1 data
    last_flight_trace: Optional[FlightTrace] = None
    last_h_attn_summary: Optional[float] = None   # e.g. mean or g00 component
    last_h_disk_summary: Optional[float] = None

    # Memory
    local_singularity_size: int = 0
    global_singularity_size: int = 0

    # Sampling state (physics-driven)
    effective_temperature: float = 1.0
    last_nucleus_p: Optional[float] = None

    # Arbitrary extra (for future extensions / sweeps)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_trace: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        if not include_trace:
            d.pop("last_flight_trace", None)
        return d


def summarize_metric(g: Optional[torch.Tensor]) -> Dict[str, float]:
    """Quick scalar summary of a 4x4 metric tensor for logs/diagnostics."""
    if g is None:
        return {}
    g = g.detach().cpu()
    return {
        "g00": float(g[0, 0]),
        "g11": float(g[1, 1]),
        "trace_spatial": float(g[1, 1] + g[2, 2] + g[3, 3]),
        "det": float(torch.linalg.det(g).item()) if g.ndim == 2 else 0.0,
    }


def compute_disk_stats(p_state: torch.Tensor, active_mask: torch.Tensor) -> Dict[str, float]:
    """Helper for disk mass / radius stats (used in diagnostics)."""
    if active_mask.sum() == 0:
        return {"total_mass": 0.0, "mean_r": 0.0, "max_r": 0.0}
    masses = p_state[active_mask, 8]
    pos = p_state[active_mask, 0:3]
    rs = pos.norm(dim=1)
    return {
        "total_mass": float(masses.sum().item()),
        "mean_mass": float(masses.mean().item()),
        "mean_r": float(rs.mean().item()),
        "max_r": float(rs.max().item()),
    }
