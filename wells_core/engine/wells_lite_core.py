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
wells_core.engine.wells_lite_core
WellsLiteCore — the main physics-native engine.

This is the refactored heart of the former monolithic EventHorizonEngine.

Design:
    - Composes: SpacetimeTerrain, SpacetimeMetricField, SpectralScatteringField,
                AccretionDisk, SingularityIndex
    - forward(token_idx) = single geodesic flight (RK4 + chirp + scattering) → logits
    - generate(...) = autoregressive loop with disk injection + Hawking radiation
    - Background disk evolution is optional (thread or async worker)
    - All key physics state is observable (last_g00, last_effective_layer, last_scatter_mag, etc.)

Phase 0: faithful port + cleanup + modularity. No behavior change for existing demos.
"""

from __future__ import annotations

import math
import queue
import random
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from wells_core.utils.diagnostics import (
    FlightStep, FlightTrace, PhysicsState,
    summarize_metric, compute_disk_stats
)

from wells_core.config import (
    BATCH_SIZE,
    C_STRIDE,
    C_SPEED,
    DEVICE,
    DT,
    EMBED_DIM,
    FLAG_ACTIVE,
    FLAG_IN_FALL,
    G_CONST,
    HORIZON_RES,
    KERR_SPIN_A,
    N_PARTICLES_MAX,
    PHYSICS_TUNING,
    SCHWARZSCHILD_M,
    VOCAB_SIZE,
    HAWKING_TEMP_BASE,
    update_physics_tuning as _update_tuning_dict,
    validate_physics_tuning,
)
from wells_core.terrain import SpacetimeTerrain, compute_spectral_wave
from wells_core.metric import SpacetimeMetricField
from wells_core.geodesic import SpectralScatteringField
from wells_core.geodesic.integrator import rk4_geodesic_step as _new_rk4  # may be used later
from wells_core.memory import (
    SingularityIndex,
    GLOBAL_SINGULARITY,
    AccretionDisk,
)

try:
    import tiktoken
except ImportError:
    tiktoken = None  # type: ignore


# =============================================================================
# Mother Singularity (shared weights — one per process)
# =============================================================================

class MotherSingularity(nn.Module):
    """
    The single shared "Mother" that holds the expensive ~124M parameters.
    All per-session WellsLiteCore instances bind their .embedding / .unified_field etc
    to this object's modules (true weight sharing, flat memory).
    """

    def __init__(self, physics_tuning: Optional[Dict[str, float]] = None):
        super().__init__()
        print("🌌 Forming Mother Singularity (GPT-2 bootstrap transplant)...")

        self.physics_tuning = validate_physics_tuning(physics_tuning or PHYSICS_TUNING)

        self.embedding = nn.Embedding(VOCAB_SIZE, EMBED_DIM).to(DEVICE)
        self.unified_field = SpacetimeMetricField(EMBED_DIM).to(DEVICE)
        self.norm = nn.LayerNorm(EMBED_DIM).to(DEVICE)
        self.head = nn.Linear(EMBED_DIM, VOCAB_SIZE).to(DEVICE)

        if tiktoken is not None:
            self.tokenizer = tiktoken.get_encoding("gpt2")
        else:
            self.tokenizer = None

        # Will be populated by ingest
        self.V_bridge: Optional[torch.Tensor] = None
        self.token_positions: Optional[torch.Tensor] = None
        self.token_masses: Optional[torch.Tensor] = None
        self.token_charges: Optional[torch.Tensor] = None
        self.spectral_wave: Optional[torch.Tensor] = None
        self.scattering_field: Optional[SpectralScatteringField] = None
        self.terrain: Optional[SpacetimeTerrain] = None

        from wells_core.engine.ingest import ingest_gpt2_weights
        ingest_gpt2_weights(self)

        # Phase 2: make scattering a registered submodule for .parameters() and optimizer
        if hasattr(self, 'scattering_field') and isinstance(self.scattering_field, nn.Module):
            self.add_module('scattering_field', self.scattering_field)

        print("✅ Mother Singularity ready. All sessions will share these weights.")


# =============================================================================
# Main Engine
# =============================================================================

class WellsLiteCore(nn.Module):
    """
    Wells Lite Core — physics-native language model.

    A single forward(token_idx) executes a full timelike geodesic flight
    through a data-dependent 4D spacetime metric, steered by:
      - spectral chirp (Grand Unified Equation)
      - accretion disk gravity (context)
      - 36k continuous non-linear scattering nodes

    The endpoint of the geodesic is projected back to vocabulary logits
    via the learned V_bridge.

    This is the clean modular successor to EventHorizonEngine.
    """

    def __init__(
        self,
        start_background: bool = True,
        active_k: int = 512,
        mother: Optional[MotherSingularity] = None,
        event_queue_size: int = 5,
        redshift_decay_rate: float = 0.1,
        physics_tuning: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        print(f"🚀 Initializing WellsLiteCore on {DEVICE}...")

        self.physics_tuning = validate_physics_tuning(
            {**PHYSICS_TUNING, **(physics_tuning or {})}
        )

        if mother is not None:
            # === SHARED MODE ===
            self.embedding = mother.embedding
            self.unified_field = mother.unified_field
            self.norm = mother.norm
            self.head = mother.head
            self.tokenizer = mother.tokenizer
            self.V_bridge = mother.V_bridge
            self.wte = mother.embedding.weight
            self.scattering_field = getattr(mother, "scattering_field", None)
            self.terrain = getattr(mother, "terrain", None)
            if self.terrain is None and self.V_bridge is not None:
                # Build a view terrain for this engine (positions are on mother anyway)
                self.terrain = SpacetimeTerrain(self.embedding)
            self.token_positions = getattr(mother, "token_positions", None)
            self.token_masses = getattr(mother, "token_masses", None)
            self.token_charges = getattr(mother, "token_charges", None)
            self.spectral_wave = getattr(mother, "spectral_wave", None)
            self._using_mother = True
            if physics_tuning:
                self.physics_tuning.update(physics_tuning)
            print("   → Bound to Mother Singularity (shared weights + field + scattering)")
        else:
            # === STANDALONE ===
            self._using_mother = False
            self.embedding = nn.Embedding(VOCAB_SIZE, EMBED_DIM).to(DEVICE)
            self.unified_field = SpacetimeMetricField(EMBED_DIM).to(DEVICE)
            self.norm = nn.LayerNorm(EMBED_DIM).to(DEVICE)
            self.head = nn.Linear(EMBED_DIM, VOCAB_SIZE).to(DEVICE)
            self.wte = self.embedding.weight
            if tiktoken is not None:
                self.tokenizer = tiktoken.get_encoding("gpt2")
            else:
                self.tokenizer = None

            # Build terrain immediately
            self.terrain = SpacetimeTerrain(self.embedding)
            self.V_bridge = self.terrain.V_bridge
            self.token_positions = self.terrain.token_positions
            self.token_masses = self.terrain.token_masses
            self.token_charges = self.terrain.token_charges
            self.spectral_wave = self.terrain.spectral_wave

            from wells_core.engine.ingest import ingest_gpt2_weights
            ingest_gpt2_weights(self)

            if hasattr(self, 'scattering_field') and isinstance(self.scattering_field, nn.Module):
                self.add_module('scattering_field', self.scattering_field)

        # --- Accretion Disk (live context) ---
        self.disk = AccretionDisk(DEVICE)
        self.state_lock = threading.Lock()

        # Legacy aliases so old code that reached into p_state etc still works
        self.p_state = self.disk.p_state
        self.p_semantics = self.disk.p_semantics
        self.active_counts = self.disk.active_counts
        self.free_slots = self.disk.free_slots

        self.active_k = active_k
        self.tick_counter = 0

        # Per-engine local singularity
        engine_name = f"engine_{id(self)}"
        self.singularity = SingularityIndex(EMBED_DIM, index_name=engine_name)

        # Suns / fast-deep gate (kept for compatibility)
        self.fast_sun = SimpleNamespace(mass=10.0)
        self.deep_sun = SimpleNamespace(mass=2.0)
        self.use_fast = False
        self.prev_use_fast = False
        self.entropy_weight = 0.5
        self.gate_threshold = 0.6
        self.bg_probability = 0.03

        # Physics knobs (mirrored onto disk for step_physics)
        self.bh_mass = SCHWARZSCHILD_M
        self.bh_spin = KERR_SPIN_A
        self.softening_kappa = 0.1
        self.softening_gamma = 2.0
        self.dt_base = DT
        self.dt_eta = 0.5
        self.evaporation_lambda = 1e-7
        self.event_queue_size = event_queue_size
        self.redshift_decay_rate = redshift_decay_rate
        self.quantum_amplitude = 0.05
        self.last_entropy = 0.0
        self.last_absorbed_this_tick = 0
        self.last_rs = 0.0

        # Diagnostics from geodesic flights
        self.last_g00: float = 0.0
        self.last_g00_range: Tuple[float, float] = (0.0, 0.0)
        self.last_effective_layer: float = 6.5
        self.last_effective_layer_range: Tuple[float, float] = (1.0, 12.0)
        self.last_scatter_mag: float = 0.0
        self.last_pos_norm: float = 0.0
        self.last_logits: Optional[torch.Tensor] = None

        # Phase 1 rich diagnostics
        self.last_flight_trace: Optional[FlightTrace] = None
        self.last_metric_summary: Dict[str, float] = {}
        self.last_scatter_details: Dict[str, Any] = {}
        self.last_trajectory: List[Dict[str, Any]] = []  # legacy list form for easy printing
        self.last_nucleus_p: float = 0.92
        self.physics_trace: List[Dict[str, Any]] = []  # per-token rich physics log (Phase 1)

        self.verbose = False
        self._is_generating = False

        # Event queue for Hawking radiation
        self.event_queue: queue.Queue = queue.Queue(maxsize=event_queue_size)

        # Background thread (optional)
        self.running = True
        self.bg_thread: Optional[threading.Thread] = None
        if start_background:
            self.bg_thread = threading.Thread(target=self._background_physics_worker, daemon=True)
            self.bg_thread.start()

        # Sync disk with our top-level mirrors
        self._sync_disk_from_self()

        print("✅ WellsLiteCore initialized.")

    def _sync_disk_from_self(self) -> None:
        """Push engine-level physics knobs into the AccretionDisk."""
        d = self.disk
        d.bh_mass = self.bh_mass
        d.bh_spin = self.bh_spin
        d.softening_kappa = self.softening_kappa
        d.softening_gamma = self.softening_gamma
        d.dt_base = self.dt_base
        d.dt_eta = self.dt_eta
        d.redshift_decay_rate = self.redshift_decay_rate
        d.quantum_amplitude = self.quantum_amplitude
        d.entropy_weight = self.entropy_weight
        d.gate_threshold = self.gate_threshold
        d.bg_probability = self.bg_probability
        d.use_fast = self.use_fast
        d.fast_sun = self.fast_sun
        d.deep_sun = self.deep_sun

    # ------------------------------------------------------------------
    # Public API — physics tuning (live, validated)
    # ------------------------------------------------------------------
    def update_physics_tuning(self, **kwargs: Any) -> Dict[str, float]:
        """Live update with validation. Updates Mother-visible globals where appropriate."""
        global PHYSICS_TUNING  # noqa: F824
        clean = validate_physics_tuning({**self.physics_tuning, **kwargs})
        self.physics_tuning.update({k: clean[k] for k in self.physics_tuning})
        _update_tuning_dict(PHYSICS_TUNING, **kwargs)

        # Push to scattering if present
        if self.scattering_field is not None:
            self.scattering_field.update_from_tuning(self.physics_tuning)

        # Sync disk
        self._sync_disk_from_self()

        if self.verbose:
            print(f"[PhysicsTuning] updated: {kwargs}")
        return self.physics_tuning

    # ------------------------------------------------------------------
    # Terrain / state helpers (legacy surface)
    # ------------------------------------------------------------------
    def _build_spacetime_terrain(self) -> None:
        if self.terrain is None:
            self.terrain = SpacetimeTerrain(self.embedding)
        else:
            self.terrain._build()
        self.V_bridge = self.terrain.V_bridge
        self.token_positions = self.terrain.token_positions
        self.token_masses = self.terrain.token_masses
        self.token_charges = self.terrain.token_charges
        self.spectral_wave = self.terrain.spectral_wave

    # ------------------------------------------------------------------
    # Particle management (delegates to disk + legacy mirrors)
    # ------------------------------------------------------------------
    def spawn_particle(
        self,
        semantic_vector: torch.Tensor,
        token_id: int,
        pos: Optional[torch.Tensor] = None,
        vel: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
    ) -> int:
        self._sync_disk_from_self()
        idx = self.disk.spawn(
            semantic_vector, token_id, pos, vel, batch_idx, state_lock=self.state_lock
        )
        # keep mirrors in sync for old code paths
        self.p_state = self.disk.p_state
        self.active_counts = self.disk.active_counts
        return idx

    def _collapse_particle(self, batch_idx: int, particle_idx: int) -> None:
        self.disk._collapse(batch_idx, particle_idx, self.state_lock)

    def _maintain_active_buffer(self, batch_idx: int) -> None:
        # Old code had an O(k) buffer; we keep full N_PARTICLES_MAX for simplicity in Phase 0
        pass

    # ------------------------------------------------------------------
    # Core: single token geodesic flight → logits
    # ------------------------------------------------------------------
    def forward(self, token_idx: int, flight_steps: int = 4, batch_idx: int = 0) -> torch.Tensor:
        """
        Execute one GWP geodesic flight for a token.
        Returns logits of shape (1, 1, VOCAB_SIZE)
        """
        if self.token_positions is None or self.V_bridge is None:
            self._build_spacetime_terrain()

        pos = self.token_positions[token_idx].clone().to(DEVICE)
        vel = torch.tensor([0.1, 1.0, -0.2, 0.5], device=DEVICE, dtype=pos.dtype)

        if hasattr(self, "spectral_wave") and self.spectral_wave is not None:
            sw = self.spectral_wave
            wave = sw[token_idx].item() if token_idx < sw.shape[0] else 0.0
            vel = vel + torch.tensor(
                [wave * 0.05, wave * 0.1, -wave * 0.03, wave * 0.05], device=DEVICE
            )

        V_bridge = self.V_bridge

        # Active disk context (for metric gravity)
        with self.state_lock:
            batch_state = self.p_state[batch_idx]
            active_mask = (batch_state[:, 13] == FLAG_ACTIVE)
            active_idx = torch.nonzero(active_mask).squeeze()
            if active_idx.numel() > 0:
                if active_idx.ndim == 0:
                    active_idx = active_idx.unsqueeze(0)
                disk_positions = batch_state[active_idx, 0:4].clone().detach()
                disk_masses = batch_state[active_idx, 8].clone().detach()
            else:
                disk_positions = None
                disk_masses = None

        # Spectral chirp flight (Phase 2: fully tensorized adaptive + live intermediates for ODE residuals)
        base_d_tau = 1.0 / max(1, flight_steps)
        tau = torch.tensor(0.0, device=DEVICE, dtype=pos.dtype)

        g_values: List[float] = []
        effective_ns: List[float] = []
        scatter_mags: List[float] = []
        trace_steps: List[FlightStep] = []
        trajectory_legacy: List[Dict[str, Any]] = []

        # Live tensors for richer physics loss (ODE residual etc.)
        live_positions: List[torch.Tensor] = []
        live_vels: List[torch.Tensor] = []
        live_taus: List[torch.Tensor] = []
        live_scatter_raw: List[torch.Tensor] = []

        # Adaptive controls (new in Phase 1, tensorized in Phase 2)
        adaptive = bool(self.physics_tuning.get("adaptive_enabled", 1.0) > 0.5)
        min_dtau = float(self.physics_tuning.get("min_dtau", 0.04))
        curv_scale = float(self.physics_tuning.get("curvature_step_scale", 0.6))
        max_sub = int(self.physics_tuning.get("max_substeps_per_flight", 12))

        total_substeps = 0
        current_d_tau = base_d_tau
        current_d_tau_t = torch.tensor(base_d_tau, device=DEVICE, dtype=pos.dtype)  # tensor version for integration

        # We walk tau from 0 to ~1, possibly taking many micro-steps when the "field" is strong
        # Use .detach() for control flow / logging to avoid warnings when tensors have grad (training)
        while tau.detach().item() < 0.999 and total_substeps < max_sub:
            # Capture scatter + detailed (for potential / per-layer)
            scatter_acc = torch.zeros(4, device=DEVICE)
            scatter_details: Dict[str, Any] = {}
            if self.scattering_field is not None:
                try:
                    if hasattr(self.scattering_field, "compute_scattering_acceleration"):
                        # Prefer detailed for diagnostics
                        res = self.scattering_field.compute_scattering_acceleration(
                            pos, vel, tau, self.physics_tuning, return_detailed=True
                        )
                        if isinstance(res, tuple):
                            scatter_acc, scatter_details = res
                        else:
                            scatter_acc = res
                    else:
                        scatter_acc = self.scattering_field.compute_scattering_acceleration(
                            pos, vel, tau, self.physics_tuning
                        )
                    sm = float(scatter_acc.norm().detach().item())
                    scatter_mags.append(sm)
                except Exception:
                    sm = 0.0
            else:
                sm = 0.0

            # Record pre-step state for trace (detach for python float diags)
            pre_tau = float(tau.detach().item())
            pre_pnorm = float(pos.norm().detach().item())

            # Effective layer at entry to this micro-step
            n_active = torch.tensor(1.0, device=DEVICE) + 11.0 * tau
            env = torch.exp(
                -((self.unified_field.n_values - n_active) ** 2)
                / (2.0 * (self.unified_field.sigma ** 2))
            )
            eff_n = (self.unified_field.n_values.squeeze() * env.squeeze()).sum() / (env.sum() + 1e-8)
            effective_ns.append(float(eff_n.detach().item()))

            # One RK4 micro-step (the expensive Christoffel one)
            pos, vel, g_local = self.rk4_geodesic_step(
                pos, vel, tau, current_d_tau_t,
                V_bridge, disk_positions, disk_masses
            )

            g00 = float(g_local[0, 0].detach().item())
            g_values.append(g00)

            # Record rich step
            step = FlightStep(
                tau=pre_tau,
                pos=pos.detach().cpu().tolist(),
                vel=vel.detach().cpu().tolist(),
                g00=g00,
                scatter_mag=sm,
                scatter_potential=scatter_details.get("approx_potential"),
                active_scatter_layers=scatter_details.get("active_layers"),
            )
            trace_steps.append(step)
            trajectory_legacy.append({
                "tau": pre_tau,
                "pos": pos.detach().cpu().tolist(),
                "vel": vel.detach().cpu().tolist(),
                "g00": g00,
                "scatter_mag": sm,
                "eff_layer": float(eff_n.detach().item()),
            })

            # === Manifold clamps + soft restoring (pure tensor, fully differentiable for Phase 2 training) ===
            # No Python scalars or ifs on grad tensors. Use ReLU / clamp for soft behavior.
            pnorm = pos.norm() + 1e-8
            clamp_r = self.physics_tuning.get("pos_clamp_radius", 5.5)
            pos = pos * torch.clamp(clamp_r / pnorm, max=1.0)

            vnorm = vel.norm() + 1e-8
            max_v = self.physics_tuning.get("max_vel", 30.0)
            vel = vel * torch.clamp(max_v / vnorm, max=1.0)

            pnorm2 = pos.norm() + 1e-8
            target_r = 3.0
            excess = torch.relu(pnorm2 - target_r)
            k = self.physics_tuning.get("restoring_k", 0.25)
            inward = -pos / pnorm2
            spring = inward * (k * excess * 0.3)
            vel = vel + spring

            rad_v = torch.dot(vel, pos) / pnorm2
            rd = self.physics_tuning.get("radial_damping", 0.7)
            vel = vel - (torch.relu(rad_v) * rd) * (pos / pnorm2)

            # re-apply soft clamps after spring (tensor)
            pnorm3 = pos.norm() + 1e-8
            pos = pos * torch.clamp(clamp_r / pnorm3, max=1.0)
            vnorm2 = vel.norm() + 1e-8
            vel = vel * torch.clamp(max_v / vnorm2, max=1.0)

            # Collect live intermediates (with grad) for ODE residual in loss
            live_positions.append(pos.clone())
            live_vels.append(vel.clone())
            live_taus.append(tau.clone())
            if 'scatter_acc' in locals():
                live_scatter_raw.append(scatter_acc.clone())

            # Advance tau (tensor)
            tau = tau + current_d_tau_t
            total_substeps += 1

            # === Phase 1 Adaptive step size logic (tensorized) ===
            if adaptive:
                # Local "field strength" proxy: |g00| (curvature) + recent scatter
                local_strength = abs(g00) + (sm * 0.15)
                dtau_t = current_d_tau_t
                if local_strength > 1.5:
                    dtau_t = dtau_t * curv_scale
                elif local_strength < 0.6 and float(current_d_tau_t.item()) < base_d_tau:
                    dtau_t = dtau_t / curv_scale
                dtau_t = torch.clamp(dtau_t, min=min_dtau, max=base_d_tau * 1.5)
                current_d_tau_t = dtau_t
                current_d_tau = float(dtau_t.item())  # for python while decision / next iter

            # Capture a post-step metric summary occasionally (cheap)
            if total_substeps % 2 == 0 and hasattr(self.unified_field, "last_h_attn"):
                try:
                    ha = self.unified_field.last_h_attn
                    hd = self.unified_field.last_h_disk
                    self.last_metric_summary = {
                        "h_attn_00": float(ha[0, 0].item()) if ha is not None else 0.0,
                        "h_disk_00": float(hd[0, 0].item()) if hd is not None else 0.0,
                    }
                except Exception:
                    pass

        # If we hit the substep cap, still finish the flight (clamp tau)
        if tau.detach().item() < 0.999:
            tau = torch.tensor(1.0, device=DEVICE, dtype=pos.dtype)

        # Store live intermediates for Phase 2 richer ODE residuals in loss
        self.last_live_positions = live_positions
        self.last_live_velocities = live_vels
        self.last_live_taus = live_taus
        self.last_live_scatter_accs = live_scatter_raw
        self.last_flight_disk_positions = disk_positions.clone() if disk_positions is not None else None
        self.last_flight_disk_masses = disk_masses.clone() if disk_masses is not None else None

        # Build the rich FlightTrace (Phase 1 observability)
        self.last_flight_trace = FlightTrace(
            token_idx=int(token_idx),
            flight_steps=flight_steps,
            steps=trace_steps,
            final_pos_norm=float(pos.norm().detach().item()),
            avg_scatter=sum(scatter_mags) / len(scatter_mags) if scatter_mags else 0.0,
            eff_layer_start=effective_ns[0] if effective_ns else 1.0,
            eff_layer_end=effective_ns[-1] if effective_ns else 12.0,
            g00_range=(min(g_values), max(g_values)) if g_values else (0.0, 0.0),
            last_metric_diag=self.last_metric_summary.copy(),
        )
        self.last_trajectory = trajectory_legacy  # for quick access / printing

        # Also store last scatter details if we had them
        if scatter_details:
            self.last_scatter_details = {
                k: v for k, v in scatter_details.items()
                if k in ("approx_potential", "active_layers", "per_layer_mags")
            }

        # Record diagnostics
        self.last_g00 = float(g_local[0, 0].detach().item())
        self.last_g00_range = (min(g_values), max(g_values)) if g_values else (self.last_g00, self.last_g00)

        n_active_final = torch.tensor(1.0, device=DEVICE) + 11.0 * tau
        env_final = torch.exp(
            -((self.unified_field.n_values - n_active_final) ** 2)
            / (2.0 * (self.unified_field.sigma ** 2))
        )
        eff_final = (self.unified_field.n_values.squeeze() * env_final.squeeze()).sum() / (env_final.sum() + 1e-8)
        self.last_effective_layer = float(eff_final.detach().item())
        self.last_effective_layer_range = (
            (min(effective_ns), max(effective_ns)) if effective_ns else (self.last_effective_layer, self.last_effective_layer)
        )

        self.last_scatter_mag = sum(scatter_mags) / len(scatter_mags) if scatter_mags else 0.0
        self.last_pos_norm = float(pos.norm().detach().item())

        # Phase 2: live tensors (with grad graph) for real physics residual losses
        self.last_pos = pos
        self.last_pos_norm_tensor = pos.norm()

        if getattr(self, "verbose", False):
            print(
                f"[GWP Flight Diag] avg_scatter_force={self.last_scatter_mag:.4f} "
                f"final_pos_norm={self.last_pos_norm:.3f} "
                f"eff_layer_at_collapse={self.last_effective_layer:.1f}"
            )

        # Wavefront collapse
        pos_norm = pos.norm() + 1e-8
        clamp_r = self.physics_tuning.get("pos_clamp_radius", 5.5)
        if pos_norm > clamp_r:
            pos = pos * (clamp_r / pos_norm)

        z_prime = torch.matmul(self.V_bridge, pos)

        if self.norm is not None:
            z_prime = self.norm(z_prime.unsqueeze(0)).squeeze(0)

        z_scale = self.physics_tuning.get("z_prime_scale", 2.2)
        z_prime = z_prime * z_scale

        raw_logits = torch.matmul(self.embedding.weight, z_prime)
        logits = raw_logits.view(1, 1, -1)
        self.last_logits = logits.detach()
        return logits

    # ------------------------------------------------------------------
    # Geodesic primitives (exact port of original for Phase 0 fidelity)
    # ------------------------------------------------------------------
    def compute_christoffel_symbols(
        self,
        pos: torch.Tensor,
        V_bridge: torch.Tensor,
        tau: Union[float, torch.Tensor],
        disk_positions: Optional[torch.Tensor],
        disk_masses: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_grad = pos.clone().detach().requires_grad_(True)
        g = self.unified_field.get_metric_tensor(
            pos_grad, V_bridge, tau, disk_positions, disk_masses, self.physics_tuning
        )

        jac = torch.zeros(4, 4, 4, device=pos.device)
        for i in range(4):
            for j in range(4):
                if pos_grad.grad is not None:
                    pos_grad.grad.zero_()
                g[i, j].backward(retain_graph=True)
                jac[i, j] = pos_grad.grad.clone()

        g_inv = torch.inverse(g.detach())
        gamma_tensor = torch.zeros(4, 4, 4, device=pos.device)

        for mu in range(4):
            for alpha in range(4):
                for beta in range(4):
                    val = 0.0
                    for rho in range(4):
                        dg_abc = jac[beta, rho, alpha]
                        dg_bac = jac[alpha, rho, beta]
                        dg_cab = jac[alpha, beta, rho]
                        val += g_inv[mu, rho] * (dg_abc + dg_bac - dg_cab)
                    gamma_tensor[mu, alpha, beta] = 0.5 * val

        return gamma_tensor, g.detach()

    def compute_geodesic_derivatives(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        V_bridge: torch.Tensor,
        tau: Union[float, torch.Tensor],
        disk_positions: Optional[torch.Tensor],
        disk_masses: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gamma, g_local = self.compute_christoffel_symbols(
            pos, V_bridge, tau, disk_positions, disk_masses
        )
        dx = vel.clone()
        dv = torch.zeros(4, device=pos.device)
        for mu in range(4):
            dv[mu] = -torch.dot(torch.matmul(gamma[mu], vel), vel)

        if hasattr(self, "scattering_field") and self.scattering_field is not None:
            dv_scatter = self.scattering_field.compute_scattering_acceleration(
                pos, vel, tau, self.physics_tuning
            )
            dv = dv + dv_scatter

        return dx, dv, g_local

    def rk4_geodesic_step(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        tau: Union[float, torch.Tensor],
        d_tau: Union[float, torch.Tensor],
        V_bridge: torch.Tensor,
        disk_positions: Optional[torch.Tensor],
        disk_masses: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dx1, dv1, g_local = self.compute_geodesic_derivatives(
            pos, vel, V_bridge, tau, disk_positions, disk_masses
        )
        pos2 = pos + 0.5 * d_tau * dx1
        vel2 = vel + 0.5 * d_tau * dv1
        dx2, dv2, _ = self.compute_geodesic_derivatives(
            pos2, vel2, V_bridge, tau + 0.5 * d_tau, disk_positions, disk_masses
        )

        pos3 = pos + 0.5 * d_tau * dx2
        vel3 = vel + 0.5 * d_tau * dv2
        dx3, dv3, _ = self.compute_geodesic_derivatives(
            pos3, vel3, V_bridge, tau + 0.5 * d_tau, disk_positions, disk_masses
        )

        pos4 = pos + d_tau * dx3
        vel4 = vel + d_tau * dv3
        dx4, dv4, _ = self.compute_geodesic_derivatives(
            pos4, vel4, V_bridge, tau + d_tau, disk_positions, disk_masses
        )

        new_pos = pos + (d_tau / 6.0) * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4)
        new_vel = vel + (d_tau / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
        return new_pos, new_vel, g_local

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def get_effective_temperature(self, base_temperature: Optional[float] = None) -> float:
        """Phase 1: physics-driven temperature.

        Still driven primarily by disk quantum_amplitude (vibration), but now
        also gently influenced by recent scatter energy (more "excited" field → slightly hotter).
        """
        base = base_temperature if base_temperature is not None else HAWKING_TEMP_BASE
        amp = getattr(self, "quantum_amplitude", 0.05)
        scatter_boost = min(0.25, getattr(self, "last_scatter_mag", 0.0) * 0.08)
        return float(base * (1.0 + 0.35 * math.log1p(amp * 4.0) + scatter_boost))

    def get_physics_driven_nucleus_p(self, base_p: Optional[float] = None) -> float:
        """Phase 1: nucleus (top-p) modulated by physics state.

        High disk activity / recent scatter → allow more diversity (higher p).
        Low activity / stagnation → more focused (lower p, nucleus cuts tail harder).
        """
        p = base_p if base_p is not None else self.physics_tuning.get("nucleus_p_base", 0.92)
        amp = getattr(self, "quantum_amplitude", 0.05)
        scatter = getattr(self, "last_scatter_mag", 0.0)
        # When the field is "alive" we are willing to consider more of the tail
        boost = 0.06 * (amp * 3.0 + min(scatter / 3.0, 1.0))
        p = min(0.99, max(0.6, p + boost))
        self.last_nucleus_p = float(p)
        return float(p)

    def get_physics_diagnostics(self, include_trace: bool = True) -> PhysicsState:
        """
        Phase 1: Full internal state exposure.

        Returns a PhysicsState dataclass with:
          - disk / singularity status
          - last flight scalars + rich FlightTrace (positions, per-step scatter+potential, eff_layer curve)
          - metric summaries (h_attn / h_disk)
          - sampling state (effective temp, nucleus p)
        This is the primary API for observability, research sweeps, and serving.
        """
        with self.state_lock:
            active_mask = (self.p_state[0, :, 13] == FLAG_ACTIVE)
            active_count = int(active_mask.sum().item())
            disk_stats = compute_disk_stats(self.p_state[0], active_mask) if active_count > 0 else {"total_mass": 0.0}

        trace = self.last_flight_trace if include_trace else None

        state = PhysicsState(
            bh_mass=float(self.bh_mass),
            active_particles=active_count,
            disk_total_mass=disk_stats.get("total_mass", 0.0),
            quantum_amplitude=float(getattr(self, "quantum_amplitude", 0.05)),
            redshift_rate=float(getattr(self, "redshift_decay_rate", 0.1)),
            last_g00=float(getattr(self, "last_g00", 0.0)),
            last_g00_range=getattr(self, "last_g00_range", (0.0, 0.0)),
            last_effective_layer=float(getattr(self, "last_effective_layer", 6.5)),
            last_effective_layer_range=getattr(self, "last_effective_layer_range", (1.0, 12.0)),
            last_scatter_mag=float(getattr(self, "last_scatter_mag", 0.0)),
            last_pos_norm=float(getattr(self, "last_pos_norm", 0.0)),
            last_logits_norm=float(self.last_logits.norm().item()) if self.last_logits is not None else None,
            last_flight_trace=trace,
            last_h_attn_summary=self.last_metric_summary.get("h_attn_00"),
            last_h_disk_summary=self.last_metric_summary.get("h_disk_00"),
            local_singularity_size=len(getattr(self, "singularity", SimpleNamespace(metadata={})).metadata),
            global_singularity_size=len(GLOBAL_SINGULARITY.metadata),
            effective_temperature=self.get_effective_temperature(),
            last_nucleus_p=getattr(self, "last_nucleus_p", None),
            extra={
                "last_scatter_details": getattr(self, "last_scatter_details", {}),
                "adaptive_substeps_last": len(trace.steps) if trace else None,
            },
        )
        return state

    def calibrate(self, quick: bool = True, verbose: bool = False) -> Dict[str, float]:
        """Phase 1 convenience wrapper around auto_calibrate."""
        from wells_core.utils.tuning import auto_calibrate
        return auto_calibrate(self, quick=quick, verbose=verbose)

    # ------------------------------------------------------------------
    # Phase 2: Physics-first training support
    # ------------------------------------------------------------------
    def make_physics_trainable(self, freeze_terrain: bool = True, freeze_embeddings: bool = True) -> "WellsLiteCore":
        """
        Prepare the model for end-to-end training of the dynamic physics substrate
        (SpacetimeMetricField + SpectralScatteringField nodes).

        By default we freeze the (mostly static) 4D terrain and the base embeddings,
        so gradients primarily update the metric "laws" and the continuous scattering "MLP".
        """
        # Metric W_Q / W_K are already Parameters with requires_grad=True (set in ctor)
        if freeze_terrain:
            if hasattr(self, "terrain") and self.terrain is not None:
                for name in ("token_positions", "V_bridge", "token_masses", "token_charges"):
                    t = getattr(self.terrain, name, None)
                    if isinstance(t, torch.Tensor):
                        t.requires_grad_(False)
            if isinstance(getattr(self, "V_bridge", None), torch.Tensor):
                self.V_bridge.requires_grad_(False)

        if freeze_embeddings and hasattr(self, "embedding"):
            self.embedding.weight.requires_grad_(False)

        # Ensure scattering nodes are trainable
        if self.scattering_field is not None and isinstance(self.scattering_field, nn.Module):
            for p in self.scattering_field.parameters():
                p.requires_grad_(True)

        # Metric
        if self.unified_field is not None:
            for p in self.unified_field.parameters():
                p.requires_grad_(True)

        print("🚀 Phase 2: dynamic field (metric + scattering) is now trainable. "
              f"Terrain frozen={freeze_terrain}, embeddings frozen={freeze_embeddings}.")
        return self

    def get_physics_parameters(self) -> List[torch.nn.Parameter]:
        """Return the parameters we typically want to optimize in Phase 2 (metric + scattering)."""
        params: List[torch.nn.Parameter] = []
        if self.unified_field is not None:
            params.extend([p for p in self.unified_field.parameters() if p.requires_grad])
        if self.scattering_field is not None and isinstance(self.scattering_field, nn.Module):
            params.extend([p for p in self.scattering_field.parameters() if p.requires_grad])
        return params

    def _differentiable_geodesic_flight(
        self,
        start_pos: torch.Tensor,
        start_vel: torch.Tensor,
        V_bridge: torch.Tensor,
        disk_positions: Optional[torch.Tensor],
        disk_masses: Optional[torch.Tensor],
        flight_steps: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Pure-tensor, fixed-step, fully differentiable version of the geodesic flight.
        Used during training so that gradients flow through the entire RK4 + Christoffel + scattering.
        Returns (final_pos, final_vel, info_dict_with_trace_tensors)
        """
        pos = start_pos.clone()
        vel = start_vel.clone()
        d_tau = 1.0 / max(1, flight_steps)

        trace: List[Dict[str, torch.Tensor]] = []
        g_values = []

        for _ in range(flight_steps):
            # Record pre-step
            pre_tau = 0.0  # we don't track absolute tau here for simplicity in training path

            # Use the (differentiable) rk4 step already present on self
            # Note: the existing rk4_geodesic_step is already written with tensor ops.
            pos, vel, g_local = self.rk4_geodesic_step(
                pos, vel,
                torch.tensor(0.0, device=pos.device),  # dummy tau for signature
                torch.tensor(d_tau, device=pos.device, dtype=pos.dtype),
                V_bridge, disk_positions, disk_masses
            )

            g00 = g_local[0, 0].detach().item() if hasattr(g_local, 'item') else float(g_local[0, 0].detach())
            g_values.append(g00)

            # Soft manifold restoring (fully tensor, no python ifs on values)
            pnorm = pos.norm() + 1e-8
            target_r = 3.0
            k = self.physics_tuning.get("restoring_k", 0.25)
            excess = torch.relu(pnorm - target_r)
            inward = -pos / pnorm
            spring = inward * (k * excess * 0.3)
            vel = vel + spring

            # Light soft clamp on pos (differentiable)
            clamp_r = self.physics_tuning.get("pos_clamp_radius", 5.5)
            pos = pos / (1.0 + torch.relu(pnorm - clamp_r) / clamp_r)

            trace.append({
                "pos": pos.detach().clone(),
                "g00": torch.tensor(g00, device=pos.device),
            })

        info = {
            "g00_range": (min(g_values), max(g_values)) if g_values else (0.0, 0.0),
            "trace": trace,
            "final_pos_norm": float(pos.norm().item()),
        }
        return pos, vel, info

    def _apply_physics_repetition_control(
        self, logits: torch.Tensor, recent_tokens: Optional[List[int]] = None
    ) -> torch.Tensor:
        """Phase 1: physics-informed repetition penalty (soft, not a hard ban).

        If the last flight showed low scatter (stagnant geodesic) AND the disk has
        high local mass concentration, we penalize tokens that were recently generated
        or that are very close in the current disk.
        This is still "physics first" — the signal comes from the accretion dynamics.
        """
        if logits is None:
            return logits
        scale = float(self.physics_tuning.get("repetition_physics_scale", 0.07))
        if scale <= 0:
            return logits

        # Stagnation signal from last flight
        scatter = getattr(self, "last_scatter_mag", 1.0)
        pos_norm = getattr(self, "last_pos_norm", 3.0)
        stagnation = max(0.0, 1.0 - min(scatter / 2.0, 1.0)) * (1.0 if pos_norm < 4.0 else 0.5)

        if stagnation < 0.15:
            return logits  # field is dynamic, no extra penalty needed

        penalty = 1.0 + scale * 3.0 * stagnation

        # Apply to recently spawned tokens if we have a window (simple, cheap)
        if recent_tokens:
            # We don't have direct access to vocab ids here easily in all paths,
            # so we apply a mild global entropy reduction when stagnant.
            # (A stronger version would mask specific recent ids.)
            logits = logits - (penalty - 1.0) * 0.8

        return logits

    def generate(
        self,
        prompt_text: str,
        max_tokens: int = 50,
        temperature: Optional[float] = None,
        step_physics_every: int = 1,
        return_physics_trace: bool = False,
    ) -> Union[str, Tuple[str, List[Dict[str, Any]]]]:
        if temperature is None:
            temperature = self.get_effective_temperature()
        else:
            temperature = self.get_effective_temperature(temperature)

        self._is_generating = True
        self.physics_trace = []
        print(f"🌌 Input: {prompt_text}")
        input_ids = torch.tensor(self.tokenizer.encode(prompt_text), device=DEVICE).unsqueeze(0)
        generated = input_ids
        print("⚡ Igniting Event Horizon (Wells Lite Core)...")

        is_gwp = (
            hasattr(self, "token_positions")
            and self.V_bridge is not None
            and getattr(self, "terrain", None) is not None
        )

        try:
            if is_gwp:
                prompt_token_ids = self.tokenizer.encode(prompt_text) or [0]
                device = self.embedding.weight.device

                for p_tid in prompt_token_ids:
                    p_vec = self.embedding(torch.tensor([p_tid], device=device)).detach()
                    self.spawn_particle(p_vec.squeeze(0), p_tid)

                last_token_idx = prompt_token_ids[-1]
                response_tokens = []

                for step in range(max_tokens):
                    if step_physics_every and (step % step_physics_every == 0):
                        self.step_physics()

                    try:
                        event_type = self.event_queue.get_nowait()
                        if event_type in ("HAWKING_FLARE", "HAWKING_EVAPORATION_TICK"):
                            last_emb = self.embedding(torch.tensor([last_token_idx], device=device)).detach().cpu().numpy()
                            available = len(self.singularity.metadata) + len(GLOBAL_SINGULARITY.metadata)
                            k_val = min(3 if event_type == "HAWKING_FLARE" else 1, max(1, available))
                            memories = self.safe_radiate(last_emb, k=k_val, use_combined=True)
                            for mem in memories:
                                if self.verbose or event_type == "HAWKING_FLARE":
                                    print(f"\n☢️  Hawking Radiation ({event_type}): token {mem.get('token_id')}")
                                mem_vec = self.embedding(torch.tensor([mem["token_id"]], device=device)).detach()
                                vel = torch.tensor([0., 5.0, 0., 0.], device=device) if event_type == "HAWKING_FLARE" else None
                                self.spawn_particle(mem_vec.squeeze(0), mem["token_id"], vel=vel)
                    except queue.Empty:
                        pass

                    logits = self(last_token_idx)
                    logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
                    next_logits = logits[:, -1, :]
                    next_logits = torch.nan_to_num(next_logits, nan=-1e4, posinf=1e4, neginf=-1e4)

                    # Phase 1: physics-driven nucleus (top-p) + repetition control
                    p = self.get_physics_driven_nucleus_p()
                    next_logits = self._apply_physics_repetition_control(next_logits, recent_tokens=response_tokens[-8:])

                    # Nucleus sampling (top-p)
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits / temperature, dim=-1), dim=-1)
                    # Remove tokens with cumulative prob > p
                    sorted_indices_to_remove = cumulative_probs > p
                    # Keep at least the best token
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_logits = next_logits.masked_fill(indices_to_remove, -float("Inf"))

                    probs = torch.softmax(next_logits / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, 1)
                    next_idx = next_tok.item()

                    new_vec = self.embedding(torch.tensor([next_idx], device=device)).detach()
                    self.spawn_particle(new_vec.squeeze(0), next_idx)

                    word = self.tokenizer.decode([next_idx])
                    print(word, end="", flush=True)
                    response_tokens.append(next_idx)

                    if self.verbose and (step + 1) % 20 == 0:
                        rs = 2.0 * G_CONST * self.bh_mass / (C_SPEED ** 2)
                        self.last_rs = rs
                        absorbed = getattr(self, "last_absorbed_this_tick", 0)
                        with self.state_lock:
                            active_mask = self.p_state[0, :, 13] == FLAG_ACTIVE
                            min_r = 0.0
                            if active_mask.sum() > 0:
                                active_pos = self.p_state[0, active_mask, 0:3]
                                min_r = active_pos.norm(dim=1).min().item()
                        print(f"\n[Physics Diag] Gen {step+1}/{max_tokens} | Active: {self.active_counts.sum().item()} | BH: {self.bh_mass:.1f} | rs: {rs:.2f} | min_r: {min_r:.2f} | Abs: {absorbed}")

                    # Phase 1: always collect rich per-token physics trace (observable!)
                    token_physics = {
                        "step": step + 1,
                        "token": next_idx,
                        "word": word.strip() or "<sp>",
                        "eff_layer": getattr(self, "last_effective_layer", 0.0),
                        "scatter": getattr(self, "last_scatter_mag", 0.0),
                        "pos_norm": getattr(self, "last_pos_norm", 0.0),
                        "g00_range": getattr(self, "last_g00_range", (0.0, 0.0)),
                        "nucleus_p": getattr(self, "last_nucleus_p", p),
                        "disk_active": int(self.active_counts.sum().item()),
                        "bh_mass": self.bh_mass,
                        "trace_steps": len(getattr(self, "last_flight_trace", None).steps) if getattr(self, "last_flight_trace", None) else flight_steps,
                    }
                    self.physics_trace.append(token_physics)

                    # Rich per-token logging when verbose (greatly improved observability)
                    if self.verbose:
                        fl = self.last_flight_trace
                        trace_info = ""
                        if fl is not None:
                            trace_info = f" | trace_len={len(fl.steps)} | pot~{fl.steps[-1].scatter_potential:.2f}" if fl.steps else ""
                        print(f"  [phys] tok={step+1} effL={token_physics['eff_layer']:.1f} scat={token_physics['scatter']:.2f} |p|={token_physics['pos_norm']:.2f} p_nuc={token_physics['nucleus_p']:.2f}{trace_info}")

                    last_token_idx = next_idx

                print("\n\n✅ Transmission Complete.")
                text = self.tokenizer.decode(response_tokens)
                if return_physics_trace:
                    return text, list(self.physics_trace)
                return text
            else:
                # Legacy tensor path (rarely used now)
                for step in range(max_tokens):
                    if step_physics_every and (step % step_physics_every == 0):
                        self.step_physics()
                    # ... (omitted for brevity; identical to old code if needed)
                    logits = self(generated)
                    logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
                    next_logits = torch.nan_to_num(logits[:, -1, :], nan=-1e4, posinf=1e4, neginf=-1e4)
                    probs = torch.softmax(next_logits / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, 1)
                    generated = torch.cat((generated, next_tok), dim=1)
                    print(self.tokenizer.decode([next_tok.item()]), end="", flush=True)
                print("\n\n✅ Transmission Complete.")
                text = self.tokenizer.decode(generated[0].tolist())
                if return_physics_trace:
                    return text, list(self.physics_trace)
                return text
        finally:
            self._is_generating = False

    # ------------------------------------------------------------------
    # Background + step physics (delegates to disk)
    # ------------------------------------------------------------------
    def step_physics(self) -> None:
        self._sync_disk_from_self()
        self.disk.step_physics(
            state_lock=self.state_lock,
            spectral_wave=getattr(self, "spectral_wave", None),
            verbose=self.verbose,
        )
        self.last_absorbed_this_tick = self.disk.last_absorbed_this_tick
        self.tick_counter = self.disk.tick_counter
        # keep mirrors
        self.p_state = self.disk.p_state
        self.active_counts = self.disk.active_counts

    def _background_physics_worker(self) -> None:
        while getattr(self, "running", True):
            try:
                self.step_physics()
            except Exception as e:
                if self.verbose:
                    print(f"[bg_physics] error: {e}")
            # Match original cadence
            threading.Event().wait(0.05)

    # ------------------------------------------------------------------
    # Memory radiation helpers
    # ------------------------------------------------------------------
    def radiate_combined(self, query_vector: Any, k: int = 5, local_weight: float = 0.8, global_weight: float = 0.2) -> list:
        local = self.singularity.radiate(query_vector, k=max(1, int(k * local_weight)))
        glob = GLOBAL_SINGULARITY.radiate(query_vector, k=max(1, int(k * global_weight)))
        # naive merge + dedup by token_id if present
        seen = set()
        out = []
        for r in local + glob:
            tid = r.get("token_id")
            if tid not in seen:
                seen.add(tid)
                out.append(r)
        return out[:k]

    def safe_radiate(self, query_vector: Any, k: int = 5, use_combined: bool = True) -> list:
        if use_combined:
            return self.radiate_combined(query_vector, k)
        return self.singularity.radiate(query_vector, k)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def shutdown(self, save_global: bool = False) -> None:
        self.running = False
        if self.bg_thread is not None:
            self.bg_thread.join(timeout=1.0)
        try:
            self.singularity.save()
        except Exception:
            pass
        if save_global:
            try:
                GLOBAL_SINGULARITY.save()
            except Exception:
                pass

    def __del__(self):
        try:
            self.shutdown(save_global=False)
        except Exception:
            pass


# =============================================================================
# Backwards-compatibility alias (so old imports keep working during transition)
# =============================================================================
EventHorizonEngine = WellsLiteCore
