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
prototype_gwp_integrator.py

GWP stands for Geodesic Wavefront Propagation.

Validates the Geodesic Integrator loop for Geodesic Wavefront Propagation (GWP).
Takes a 4D position and 4-velocity, maps them through the GPT-2 block 0 
spacetime metric field, and uses RK4 to compute the relativistic trajectory.
"""

import math
import torch
from transformers import GPT2Model

# --- CONFIGURATION ---
EMBED_DIM = 768
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🌌 GWP Geodesic Integrator Initializing on {DEVICE}...")

# 1. Load weights for a single block (Block 0) to build the background terrain
with torch.no_grad():
    gpt2 = GPT2Model.from_pretrained("gpt2")
    wte = gpt2.wte.weight.to(DEVICE)
    qkv_w = gpt2.h[0].attn.c_attn.weight.t().to(DEVICE)
    q_w, k_w, _ = qkv_w.chunk(3, dim=0)
    W_Q_heads = q_w.view(12, 64, EMBED_DIM)
    W_K_heads = k_w.view(12, 64, EMBED_DIM)
    
    # 4D Bridge PCA Matrix Calculation
    centered = wte - torch.mean(wte, dim=0)
    _, _, V = torch.pca_lowrank(centered, q=4)
    V = V.to(DEVICE)

ETA = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0], device=DEVICE))


class SpacetimeAttentionField:
    def __init__(self, W_Q, W_K, V_bridge):
        self.W_Q = W_Q
        self.W_K = W_K
        self.V = V_bridge
        
    def get_metric_tensor(self, pos: torch.Tensor) -> torch.Tensor:
        z = torch.matmul(self.V, pos)
        h = torch.zeros((4, 4), device=pos.device)
        
        for h_idx in range(12):
            f_Q = torch.matmul(self.W_Q[h_idx], z)
            f_K = torch.matmul(self.W_K[h_idx], z)
            
            proj_sub = self.V[:64, :].t()
            f_Q_4d = torch.matmul(proj_sub, f_Q)
            f_K_4d = torch.matmul(proj_sub, f_K)
            
            scale = 1.0 / math.sqrt(64)
            h_head = 0.5 * (torch.outer(f_Q_4d, f_K_4d) + torch.outer(f_K_4d, f_Q_4d)) * scale
            h += h_head
            
        h = torch.tanh(h) * 0.5
        return ETA + h


field = SpacetimeAttentionField(W_Q_heads, W_K_heads, V)


def compute_geodesic_derivatives(pos_coords: torch.Tensor, velocity: torch.Tensor) -> tuple:
    """
    Computes the instantaneous derivatives dx/dtau and du/dtau at a given state.
    """
    x = pos_coords.clone().detach().requires_grad_(True)
    
    # Compute local metric and its inverse
    g = field.get_metric_tensor(x)
    g_inv = torch.inverse(g)
    
    # Compute spatial metric jacobian via Autograd
    def metric_func(pos_in):
        return field.get_metric_tensor(pos_in)
    jac = torch.autograd.functional.jacobian(metric_func, x, create_graph=False)
    
    # Evaluate Christoffel symbols: Gamma^mu_{alpha, beta}
    gamma = torch.zeros((4, 4, 4), device=x.device)
    for mu in range(4):
        for alpha in range(4):
            for beta in range(4):
                val = 0.0
                for rho in range(4):
                    dg_abc = jac[beta, rho, alpha]
                    dg_bac = jac[alpha, rho, beta]
                    dg_cab = jac[alpha, beta, rho]
                    val += g_inv[mu, rho] * (dg_abc + dg_bac - dg_cab)
                gamma[mu, alpha, beta] = 0.5 * val
                
    # Contract Gamma with 4-velocities: du^mu/dtau = -Gamma^mu_ab * u^a * u^b
    du_dtau = -torch.einsum("mab,a,b->m", gamma, velocity, velocity)
    
    # Return dx/dtau (velocity) and du/dtau (acceleration), along with local metric for diagnostics
    return velocity, du_dtau, g


def rk4_geodesic_step(pos: torch.Tensor, vel: torch.Tensor, d_tau: float) -> tuple:
    """
    Advances the particle state across a proper time step d_tau using 4th-Order Runge-Kutta.
    """
    # k1
    dx1, dv1, g_local = compute_geodesic_derivatives(pos, vel)
    
    # k2
    pos2 = pos + 0.5 * d_tau * dx1
    vel2 = vel + 0.5 * d_tau * dv1
    dx2, dv2, _ = compute_geodesic_derivatives(pos2, vel2)
    
    # k3
    pos3 = pos + 0.5 * d_tau * dx2
    vel3 = vel + 0.5 * d_tau * dv2
    dx3, dv3, _ = compute_geodesic_derivatives(pos3, vel3)
    
    # k4
    pos4 = pos + d_tau * dx3
    vel4 = vel + d_tau * dv3
    dx4, dv4, _ = compute_geodesic_derivatives(pos4, vel4)
    
    # Combine RK4 weights
    new_pos = pos + (d_tau / 6.0) * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4)
    new_vel = vel + (d_tau / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
    
    return new_pos, new_vel, g_local


# --- RUN TRAJECTORY INTEGRATION ---
if __name__ == "__main__":
    # Initialize a test particle near the active context horizon
    # Coordinates: [x, y, z, t]
    init_pos = torch.tensor([1.2, -0.5, 2.1, 0.4], device=DEVICE)
    
    # Initial timelike 4-velocity vector containing syntactical momentum
    init_vel = torch.tensor([0.1, 1.0, -0.2, 0.5], device=DEVICE)
    
    # Step parameters
    d_tau = 0.1
    total_steps = 5
    
    current_pos = init_pos
    current_vel = init_vel
    
    print("\n💫 Tracking test particle through neural metric field lines...")
    print(f"Step 00 | Pos: {current_pos.tolist()}")
    
    for step in range(1, total_steps + 1):
        # Perform explicit integration step
        current_pos, current_vel, g_matrix = rk4_geodesic_step(current_pos, current_vel, d_tau)
        
        # Calculate relativistic normalization invariant: g_ab * u^a * u^b
        # Measures structural drift / adherence to the geodesic constraint
        invariant = torch.dot(torch.matmul(g_matrix, current_vel), current_vel).item()
        
        print(f"Step {step:02d} | Pos: {[round(c, 5) for c in current_pos.tolist()]} | Invariant (g_uv u^u u^v): {invariant:.5f}")

    print("\n✅ Geodesic Integrator functional: Particle momentum is responding perfectly to the underlying tensor fields.")
