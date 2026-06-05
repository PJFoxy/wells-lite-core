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
wells_core.config.physics_tuning
Physics-native hyperparameters and the central PHYSICS_TUNING registry.

Core Philosophy:
    Physics is not a loss term. Physics is the architecture.
    All generation, reasoning, and memory emerge from geodesic flow, metric
    perturbations, scattering, and causal structure.

This module is the single source of truth for tunable "physical laws".
It supports live updates (for research sweeps) and basic validation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch

# =============================================================================
# COSMOLOGICAL / MODEL CONSTANTS (immutable geometry of the substrate)
# =============================================================================

# Model Geometry
EMBED_DIM: int = 768          # Dimensionality of the semantic space (GPT-2 small)
VOCAB_SIZE: int = 50257       # GPT-2 BPE tokenizer vocabulary size
N_PARTICLES_MAX: int = 32768  # Maximum active particles in the accretion disk
HORIZON_RES: int = 1024       # Holographic resolution (max context for legacy paths)
N_GRAV_LAYERS: int = 12       # Structural layers (match GPT-2-small for transplant)
BATCH_SIZE: int = 1           # Default; will support >1 in later scaling

# Semantic Topology & Pauli Exclusion Principle (4D Vocabulary Manifold)
GOLDEN_RATIO: float = 1.6180339887
PAULI_ORBIT_RADIUS: float = 0.5
SEMANTIC_SPREAD: float = 1.5

# Spectral Layer Decomposition (Grand Unified Equation / chirp)
N_SPECTRAL_LAYERS: int = 12
BASE_SPECTRAL_FREQ: float = 0.05
SPECTRAL_CHIRP_RATE: float = 1.6180339887  # Golden ratio inspiral
LAYER_FREQUENCIES: list[float] = [
    BASE_SPECTRAL_FREQ * (SPECTRAL_CHIRP_RATE ** i) for i in range(N_SPECTRAL_LAYERS)
]

# Physics Simulation Units (geometric units, tunable scale)
G_CONST: float = 1.0
C_SPEED: float = 10.0
DT: float = 0.05
SCHWARZSCHILD_M: float = 50.0
KERR_SPIN_A: float = 0.8
ACCRETION_DRAG: float = 0.02
HAWKING_TEMP_BASE: float = 1.0
PRIVACY_MASS_THRESHOLD: float = 1.0

# Memory / Retrieval
DEEP_FREEZE_DIR: str = "event_horizon_data"
HNSW_M: int = 32
HNSW_EF: int = 200
DISK_I_O_THREADS: int = 2

# Tensor Structure of Arrays (SoA) for accretion disk state
# Columns: [0:4] Pos(xyzt), [4:8] Vel, [8] Mass, [9] Charge, [10] Temp, [11] Age, [12] ID, [13] Flags
C_STRIDE: int = 14
FLAG_DEAD: float = 0.0
FLAG_ACTIVE: float = 1.0
FLAG_IN_FALL: float = 2.0   # Falling into singularity
FLAG_RADIATED: float = 3.0  # Escaping (emitted token)

# Ensure data dir exists on import (idempotent)
os.makedirs(DEEP_FREEZE_DIR, exist_ok=True)


# =============================================================================
# PHYSICS_TUNING — the learnable / sweepable "laws"
# =============================================================================

DEFAULT_PHYSICS_TUNING: Dict[str, float] = {
    # --- Metric (Grand Unified spectral chirp + disk gravity) ---
    # Strength of the tau-chirped attention-like term in the metric. Controls how strongly
    # the geodesic "listens" to structural layers as tau increases (syntax → semantics).
    "h_attn_scale": 3.0,

    # Disk gravity (memory mass) contribution to effective g. Keep low so scattering + chirp
    # can steer meaning instead of just pulling toward high-mass generic tokens.
    "disk_phi_scale": 0.012,

    # --- Non-linear Scattering Nodes (the physics MLP) ---
    "scatter_strength": 2.5,
    "scatter_sigma_s": 0.55,      # spatial Gaussian radius of node influence
    "scatter_sigma_tau": 0.18,    # proper-time resonance width (must stay synced with metric chirp)

    # --- Projection & collapse ---
    "z_prime_scale": 2.2,

    # --- Numerical / manifold stability ---
    # These are last-resort; the goal of Phase 1 is to need them less often.
    "pos_clamp_radius": 5.5,
    "max_scatter_force": 6.0,
    "max_vel": 30.0,
    "max_raw_scatter": 9.0,
    "radial_damping": 0.7,
    "restoring_k": 0.25,

    # --- Phase 1: Adaptive geodesic integration ---
    # Enable adaptive sub-stepping inside the tau flight when |acceleration| or curvature is high.
    # 1.0 = on (recommended for stability), 0.0 = fixed steps (faster but can oscillate).
    "adaptive_enabled": 1.0,
    # Minimum micro d_tau (prevents too many tiny steps).
    "min_dtau": 0.04,
    # How aggressively to shrink d_tau when local |g00| or scatter is large.
    "curvature_step_scale": 0.6,
    # Hard cap on number of RK4 micro-evals per token flight (safety).
    "max_substeps_per_flight": 12.0,

    # --- Phase 1: Physics-driven sampling ---
    # Base nucleus (top-p) probability. Actual p is modulated by disk "temperature" / scatter energy.
    "nucleus_p_base": 0.92,
    # Strength of physics-informed repetition control. Higher = more penalty when trajectory shows
    # stagnation (low scatter variance + high local disk mass concentration).
    "repetition_physics_scale": 0.07,
}

# Module-level mutable registry (for live sweeps + shared Mother visibility).
# Callers should prefer engine.update_physics_tuning(...) which does validation.
PHYSICS_TUNING: Dict[str, float] = DEFAULT_PHYSICS_TUNING.copy()


@dataclass(frozen=True)
class PhysicsTuning:
    """
    Immutable, validated view of the physics tuning parameters.
    Useful for logging, checkpointing, or passing snapshots.
    """
    h_attn_scale: float = 3.0
    disk_phi_scale: float = 0.012
    scatter_strength: float = 2.5
    scatter_sigma_s: float = 0.55
    scatter_sigma_tau: float = 0.18
    z_prime_scale: float = 2.2
    pos_clamp_radius: float = 5.5
    max_scatter_force: float = 6.0
    max_vel: float = 30.0
    max_raw_scatter: float = 9.0
    radial_damping: float = 0.7
    restoring_k: float = 0.25

    # Phase 1 additions (adaptive + sampling)
    adaptive_enabled: float = 1.0
    min_dtau: float = 0.04
    curvature_step_scale: float = 0.6
    max_substeps_per_flight: float = 12.0
    nucleus_p_base: float = 0.92
    repetition_physics_scale: float = 0.07

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "PhysicsTuning":
        validated = validate_physics_tuning(d)
        return cls(**{k: validated[k] for k in cls.__dataclass_fields__})

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def validate_physics_tuning(tuning: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """
    Validate and return a clean copy of tuning parameters.
    Unknown keys are ignored (with warning in future).
    Applies soft bounds for numerical sanity.
    """
    base = DEFAULT_PHYSICS_TUNING.copy()
    if tuning:
        for k, v in tuning.items():
            if k in base:
                try:
                    base[k] = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"PHYSICS_TUNING[{k}] must be numeric, got {v!r}")

    # Soft sanity bounds (not hard physics limits, just to catch typos during sweeps)
    bounds = {
        "h_attn_scale": (0.1, 20.0),
        "disk_phi_scale": (0.0, 1.0),
        "scatter_strength": (0.0, 20.0),
        "scatter_sigma_s": (0.01, 5.0),
        "scatter_sigma_tau": (0.01, 2.0),
        "z_prime_scale": (0.1, 10.0),
        "pos_clamp_radius": (1.0, 100.0),
        "max_scatter_force": (0.1, 50.0),
        "max_vel": (1.0, 200.0),
        "max_raw_scatter": (0.1, 100.0),
        "radial_damping": (0.0, 2.0),
        "restoring_k": (0.0, 5.0),
        # Phase 1
        "adaptive_enabled": (0.0, 1.0),
        "min_dtau": (0.001, 0.25),
        "curvature_step_scale": (0.1, 2.0),
        "max_substeps_per_flight": (4.0, 32.0),
        "nucleus_p_base": (0.5, 1.0),
        "repetition_physics_scale": (0.0, 0.5),
    }
    for k, (lo, hi) in bounds.items():
        val = base[k]
        if not (lo <= val <= hi):
            # Clamp with warning semantics for research use; do not silently destroy experiments
            print(f"[PhysicsTuning] Warning: {k}={val} outside recommended [{lo}, {hi}]; using as-is.")
    return base


def update_physics_tuning(target: Dict[str, float], **kwargs: Any) -> Dict[str, float]:
    """
    In-place update of a tuning dict (module-level or per-engine copy).
    Returns the updated dict for chaining.
    Does NOT mutate the DEFAULT.
    """
    if not kwargs:
        return target
    clean = validate_physics_tuning({**target, **kwargs})
    for k in list(target.keys()):
        if k in clean:
            target[k] = clean[k]
    # Add any brand-new keys the caller supplied (future-proof)
    for k, v in kwargs.items():
        if k not in target and k in DEFAULT_PHYSICS_TUNING:
            target[k] = float(v)
    return target


# Convenience: on import, ensure the live PHYSICS_TUNING is validated
PHYSICS_TUNING = validate_physics_tuning(PHYSICS_TUNING)


# =============================================================================
# RUNTIME HARDWARE (not a "constant" but convenient to have centrally)
# =============================================================================
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    ACCELERATOR = "CUDA"
    try:
        gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        gpu_name = "unknown"
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    print(f"✅ HARDWARE: NVIDIA CUDA – {gpu_name}")
else:
    DEVICE = torch.device("cpu")
    ACCELERATOR = "CPU"
    print("⚠️ HARDWARE: No CUDA GPU detected. Running on CPU.")
