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
wells_core.memory.accretion_disk
Live particle state (accretion disk) management and background Newtonian + Kerr physics.

This is distinct from the geodesic flight:
  - Disk particles = injected prompt + generated tokens + radiated memory
  - Their masses curve the metric that the *current* generating geodesic feels.
  - Background simulation applies gravity to singularity, frame-dragging, drag, redshift, horizon crossing.
"""

from __future__ import annotations

import contextlib
import math
import random
import threading
from typing import Optional, Tuple

import torch

from wells_core.config import (
    BATCH_SIZE,
    N_PARTICLES_MAX,
    C_STRIDE,
    FLAG_ACTIVE,
    FLAG_IN_FALL,
    FLAG_DEAD,
    EMBED_DIM,
    G_CONST,
    C_SPEED,
    DT,
    SCHWARZSCHILD_M,
    KERR_SPIN_A,
    ACCRETION_DRAG,
    PRIVACY_MASS_THRESHOLD,
    PHYSICS_TUNING,
    DEVICE,
)


class AccretionDisk:
    """
    Manages the SoA particle buffer for one or more batches.
    Thread-safe via external lock (engine provides it).
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.p_state = torch.zeros(
            (BATCH_SIZE, N_PARTICLES_MAX, C_STRIDE), device=device, dtype=torch.float32
        )
        self.p_semantics = torch.zeros(
            (BATCH_SIZE, N_PARTICLES_MAX, EMBED_DIM), device=device, dtype=torch.float32
        )
        self.free_slots = torch.arange(N_PARTICLES_MAX - 1, -1, -1, device=device)
        self.active_counts = torch.zeros(BATCH_SIZE, dtype=torch.long, device=device)
        self.tick_counter = 0
        self.last_absorbed_this_tick = 0

        # Per-engine tunable physics (cloned from global at construction)
        self.bh_mass = SCHWARZSCHILD_M
        self.bh_spin = KERR_SPIN_A
        self.softening_kappa = 0.1
        self.softening_gamma = 2.0
        self.dt_base = DT
        self.dt_eta = 0.5
        self.quantum_amplitude = 0.05
        self.redshift_decay_rate = 0.1
        self.entropy_weight = 0.5
        self.gate_threshold = 0.6
        self.bg_probability = 0.03
        self.use_fast = False
        self.fast_sun = type("obj", (object,), {"mass": 10.0})()
        self.deep_sun = type("obj", (object,), {"mass": 2.0})()

    def reset(self) -> None:
        self.p_state.zero_()
        self.p_semantics.zero_()
        self.free_slots = torch.arange(N_PARTICLES_MAX - 1, -1, -1, device=self.device)
        self.active_counts.zero_()
        self.tick_counter = 0
        self.last_absorbed_this_tick = 0

    def spawn(
        self,
        semantic_vector: torch.Tensor,
        token_id: int,
        pos: Optional[torch.Tensor] = None,
        vel: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
        state_lock: Optional[threading.Lock] = None,
    ) -> int:
        """Inject a token as a particle into the disk. Returns the slot index used."""
        ctx = state_lock if state_lock is not None else contextlib.nullcontext()
        with ctx:
            batch_idx = int(batch_idx)
            if batch_idx >= BATCH_SIZE:
                raise IndexError(f"batch_idx {batch_idx} >= BATCH_SIZE")

            if self.active_counts[batch_idx] >= N_PARTICLES_MAX:
                victim = random.randint(0, N_PARTICLES_MAX - 1)
                self._collapse(batch_idx, victim, state_lock=None)
                idx = victim
            else:
                idx = int(self.free_slots[-1].item())
                self.free_slots = self.free_slots[:-1]

            if pos is None:
                # Default launch near origin with small spread (will be overwritten by caller often)
                pos = torch.randn(4, device=self.device) * 0.3
            if vel is None:
                vel = torch.tensor([0.1, 1.0, -0.2, 0.5], device=self.device)

            mass = float(torch.norm(semantic_vector).item())
            charge = float(torch.sign(semantic_vector[0]).item()) if semantic_vector.numel() > 0 else 0.0

            self.p_state[batch_idx, idx, 0:4] = pos
            self.p_state[batch_idx, idx, 4:8] = vel
            self.p_state[batch_idx, idx, 8] = mass
            self.p_state[batch_idx, idx, 9] = charge
            self.p_state[batch_idx, idx, 10] = 0.0  # temp
            self.p_state[batch_idx, idx, 11] = 0.0  # age
            self.p_state[batch_idx, idx, 12] = float(token_id)
            self.p_state[batch_idx, idx, 13] = FLAG_ACTIVE

            self.p_semantics[batch_idx, idx] = semantic_vector.detach().to(self.device)

            self.active_counts[batch_idx] += 1
            return idx

    def _collapse(self, batch_idx: int, particle_idx: int, state_lock: Optional[threading.Lock] = None) -> None:
        """Remove / absorb a particle (called internally when disk full or horizon crossed)."""
        ctx = state_lock if state_lock is not None else contextlib.nullcontext()
        with ctx:
            if self.p_state[batch_idx, particle_idx, 13] == FLAG_ACTIVE:
                self.active_counts[batch_idx] = max(0, self.active_counts[batch_idx] - 1)
            self.p_state[batch_idx, particle_idx, 13] = FLAG_DEAD
            # push back to free stack (simple, not perfect uniqueness but sufficient)
            self.free_slots = torch.cat([self.free_slots, torch.tensor([particle_idx], device=self.device)])

    def get_active(self, batch_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (positions, masses, semantics) of currently active particles."""
        batch_state = self.p_state[batch_idx]
        active_mask = (batch_state[:, 13] == FLAG_ACTIVE)
        active_idx = torch.nonzero(active_mask).squeeze()
        if active_idx.numel() == 0:
            return (
                torch.empty(0, 4, device=self.device),
                torch.empty(0, device=self.device),
                torch.empty(0, EMBED_DIM, device=self.device),
            )
        if active_idx.ndim == 0:
            active_idx = active_idx.unsqueeze(0)
        pos = batch_state[active_idx, 0:4].clone().detach()
        mass = batch_state[active_idx, 8].clone().detach()
        sem = self.p_semantics[batch_idx, active_idx].clone().detach()
        return pos, mass, sem

    def step_physics(
        self,
        state_lock: threading.Lock,
        spectral_wave: Optional[torch.Tensor] = None,
        verbose: bool = False,
    ) -> None:
        """
        One tick of background accretion disk evolution (gravity + spin + drag + redshift + horizon).
        This mutates p_state in place. Called from background thread or server worker.
        """
        with state_lock:
            any_active = False
            self.last_absorbed_this_tick = 0

            for b in range(BATCH_SIZE):
                if self.active_counts[b] == 0:
                    continue
                any_active = True
                self.tick_counter += 1

                batch = self.p_state[b]
                active_mask = (batch[:, 13] == FLAG_ACTIVE)
                active_idx = torch.nonzero(active_mask).squeeze()
                if active_idx.numel() == 0:
                    continue
                if active_idx.ndim == 0:
                    active_idx = active_idx.unsqueeze(0)

                pos = batch[active_idx, 0:4]
                vel = batch[active_idx, 4:8]
                mass = batch[active_idx, 8]

                # Mass zoning for differential drag / frame drag
                mass_threshold = mass.mean()
                low_mask = (mass < mass_threshold).unsqueeze(1)
                high_mask = (mass >= mass_threshold).unsqueeze(1)

                # Gravitational acceleration toward singularity (softened)
                r_vec = -pos
                r_sq = (r_vec ** 2).sum(dim=1, keepdim=True) + 0.1
                r_dist = r_sq.sqrt()
                r_hat = r_vec / r_dist
                soft_den = r_sq + self.softening_kappa * (self.bh_mass ** self.softening_gamma)
                f_grav = (G_CONST * self.bh_mass) / soft_den
                acc = f_grav * r_hat

                # Kerr frame-dragging (spin)
                sun_scale = self.fast_sun.mass if self.use_fast else self.deep_sun.mass
                spin_factor = (self.bh_spin * self.bh_mass) / (r_dist ** 3 + 1.0)
                spin_factor = spin_factor * (high_mask.float() * 2.0 + low_mask.float() * 0.5) * sun_scale
                tangent = torch.stack(
                    [-pos[:, 2], torch.zeros_like(pos[:, 1]), pos[:, 0], torch.zeros_like(pos[:, 3])], dim=1
                )
                acc = acc + tangent * spin_factor * 5.0

                # Disk drag (mass-dependent)
                drag_coeff = ACCRETION_DRAG * (high_mask.float() * 2.0 + low_mask.float() * 0.5) * sun_scale
                acc = acc - vel * drag_coeff

                # Adaptive dt
                max_acc = acc.norm(dim=1).max().item()
                if not math.isfinite(max_acc) or max_acc < 0:
                    max_acc = 0.0
                dt_eff = self.dt_base / math.sqrt(1.0 + self.dt_eta * max_acc)

                # Spectral quantum jitter (acoustic resonance from genesis wave)
                if spectral_wave is not None:
                    active_tids = batch[active_idx, 12].long()
                    base_freq = spectral_wave[active_tids % spectral_wave.shape[0]]
                    q_phase = torch.sin(base_freq + (self.tick_counter * 0.05))
                    perp_vel = torch.stack([-vel[:, 2], vel[:, 1], vel[:, 0], vel[:, 3]], dim=1)
                    jitter = (perp_vel * q_phase * self.quantum_amplitude).clamp(-3.0, 3.0)
                else:
                    jitter = torch.zeros_like(vel)

                acc = acc.clamp(-20.0, 20.0)
                new_vel = (vel + acc * dt_eff + jitter).clamp(-12.0, 12.0)
                new_pos = (pos + new_vel * dt_eff).clamp(-100.0, 100.0)

                # Age / redshift
                batch[active_idx, 11] += dt_eff
                age = batch[active_idx, 11]
                # Simple exponential mass decay with age (redshift)
                decay = torch.exp(-self.redshift_decay_rate * age)
                batch[active_idx, 8] = mass * decay.clamp(min=0.01)

                # Event horizon crossing
                rs = 2.0 * G_CONST * self.bh_mass / (C_SPEED ** 2)
                falling = (r_dist <= rs).squeeze(-1)

                # Write back
                batch[active_idx, 0:4] = new_pos
                batch[active_idx, 4:8] = new_vel
                new_flags = torch.where(falling, torch.tensor(FLAG_IN_FALL, device=self.device), batch[active_idx, 13])
                batch[active_idx, 13] = new_flags

                absorbed = int(falling.sum().item())
                self.last_absorbed_this_tick += absorbed

                # Mark dead those that crossed
                for i, is_fall in enumerate(falling):
                    if is_fall:
                        pid = int(active_idx[i].item())
                        batch[pid, 13] = FLAG_DEAD
                        self.active_counts[b] = max(0, self.active_counts[b] - 1)

            if verbose and any_active:
                print(f"[Disk] tick={self.tick_counter} absorbed_this_tick={self.last_absorbed_this_tick}")


# NOTE: The free functions spawn_particle etc. were removed in Phase 2 cleanup.
# All access should go through engine.spawn_particle / AccretionDisk methods or model methods.
# Old imports will fail loudly (AttributeError on import) instead of runtime NotImplemented at call time.
