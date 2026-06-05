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
wells_core.geodesic.integrator
RK4 geodesic integration through a dynamic spacetime metric + scattering forces.

Core of Wells Lite Core:
    Generation = timelike geodesic trajectories
    Non-linear reasoning = continuous scattering deflections during flight
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from wells_core.config import PHYSICS_TUNING


def compute_christoffel_symbols(
    metric_fn,
    pos: torch.Tensor,
    V_bridge: torch.Tensor,
    tau: Union[float, torch.Tensor],
    disk_positions: Optional[torch.Tensor],
    disk_masses: Optional[torch.Tensor],
    physics_tuning: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Numerically compute Christoffel symbols of the second kind via autograd.
    Γ^λ_μν = 1/2 g^λσ (∂_μ g_νσ + ∂_ν g_μσ - ∂_σ g_μν)
    """
    pos_grad = pos.clone().detach().requires_grad_(True)
    g = metric_fn(pos_grad, V_bridge, tau, disk_positions, disk_masses, physics_tuning)

    # For 4D we compute the full connection (small, fully differentiable)
    Gamma = torch.zeros(4, 4, 4, device=pos.device, dtype=pos.dtype)

    # Inverse metric (we use the fact that perturbations are small; for exactness use pinverse)
    g_inv = torch.linalg.pinv(g)

    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                # ∂g/∂x via autograd
                dg_mu = torch.autograd.grad(
                    g[nu, :].sum(), pos_grad, retain_graph=True, create_graph=True
                )[0]
                dg_nu = torch.autograd.grad(
                    g[mu, :].sum(), pos_grad, retain_graph=True, create_graph=True
                )[0]
                dg_lam = torch.autograd.grad(
                    g[mu, nu], pos_grad, retain_graph=True, create_graph=True
                )[0]

                term = dg_mu[nu] + dg_nu[mu] - dg_lam[mu]  # simplified indexing
                Gamma[lam, mu, nu] = 0.5 * torch.sum(g_inv[lam, :] * term)

    return g, Gamma


def compute_geodesic_derivatives(
    pos: torch.Tensor,
    vel: torch.Tensor,
    metric_fn,
    V_bridge: torch.Tensor,
    tau: Union[float, torch.Tensor],
    disk_positions: Optional[torch.Tensor],
    disk_masses: Optional[torch.Tensor],
    scattering_field=None,
    physics_tuning: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return (dx/dtau, dv/dtau, g00) for the timelike geodesic + scattering.
    The scattering term is the "force" from the non-linear nodes.
    """
    tuning = physics_tuning or PHYSICS_TUNING

    g = metric_fn(pos, V_bridge, tau, disk_positions, disk_masses, tuning)

    # Christoffel contribution (covariant geodesic equation)
    # For simplicity and speed in Phase 0 we use a light-weight numeric approx
    # of the connection terms (full autograd Christoffel is expensive per step).
    # The original implementation used a reduced form focused on g00 curvature + disk.
    # We keep the spirit: curvature pulls + explicit scattering.

    # Reduced curvature acceleration (original spirit)
    r = torch.norm(pos) + 1e-8
    curvature_pull = - (2.0 * g[0, 0].abs() + 0.1) * pos / r

    # Scattering (the physics-native non-linearity)
    scatter_acc = torch.zeros(4, device=pos.device, dtype=pos.dtype)
    if scattering_field is not None:
        scatter_acc = scattering_field.compute_scattering_acceleration(
            pos, vel, tau, tuning
        )

    # Total 4-acceleration
    dv = curvature_pull + scatter_acc

    # dx/dtau = velocity (by definition for affine parameter)
    dx = vel.clone()

    return dx, dv, g[0, 0]


def rk4_geodesic_step(
    pos: torch.Tensor,
    vel: torch.Tensor,
    tau: Union[float, torch.Tensor],
    d_tau: Union[float, torch.Tensor],
    metric_fn,
    V_bridge: torch.Tensor,
    disk_positions: Optional[torch.Tensor],
    disk_masses: Optional[torch.Tensor],
    scattering_field=None,
    physics_tuning: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Classic 4th-order Runge-Kutta integration of the geodesic equation
    augmented with scattering "forces".
    """
    tuning = physics_tuning or PHYSICS_TUNING

    def deriv(p, v, t):
        return compute_geodesic_derivatives(
            p, v, metric_fn, V_bridge, t,
            disk_positions, disk_masses, scattering_field, tuning
        )

    k1x, k1v, g1 = deriv(pos, vel, tau)
    k2x, k2v, g2 = deriv(pos + 0.5 * d_tau * k1x, vel + 0.5 * d_tau * k1v, tau + 0.5 * d_tau)
    k3x, k3v, g3 = deriv(pos + 0.5 * d_tau * k2x, vel + 0.5 * d_tau * k2v, tau + 0.5 * d_tau)
    k4x, k4v, g4 = deriv(pos + d_tau * k3x, vel + d_tau * k3v, tau + d_tau)

    new_pos = pos + (d_tau / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
    new_vel = vel + (d_tau / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

    # Return final g for diagnostics (use last stage)
    return new_pos, new_vel, g4.unsqueeze(0).unsqueeze(0)  # shape compatible with old code
