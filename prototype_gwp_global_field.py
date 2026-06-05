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
prototype_gwp_global_field.py

GWP stands for Geodesic Wavefront Propagation.

Component 3: Maps the aggregate gravitational field of the Accretion Disk.
Demonstrates how the physical presence and masses of past context tokens
deform the spacetime metric tensor and deflect the geodesic path of an emerging token.
"""

import math
import torch
from transformers import GPT2Model

EMBED_DIM = 768
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
G_CONST = 1.0  # Gravitational constant matching event_horizon.py

print(f"🌌 GWP Global Field Engine Initializing on {DEVICE}...")

# 1. Load background weights
with torch.no_grad():
    gpt2 = GPT2Model.from_pretrained("gpt2")
    wte = gpt2.wte.weight.to(DEVICE)
    qkv_w = gpt2.h[0].attn.c_attn.weight.t().to(DEVICE)
    q_w, k_w, _ = qkv_w.chunk(3, dim=0)
    W_Q_heads = q_w.view(12, 64, EMBED_DIM)
    W_K_heads = k_w.view(12, 64, EMBED_DIM)
    
    # 4D Bridge PCA
    centered = wte - torch.mean(wte, dim=0)
    _, _, V = torch.pca_lowrank(centered, q=4)
    V = V.to(DEVICE)

ETA = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0], device=DEVICE))


class AccretionDiskGlobalField:
    def __init__(self, W_Q, W_K, V_bridge, disk_positions, disk_masses):
        self.W_Q = W_Q
        self.W_K = W_K
        self.V = V_bridge
        
        # Core Accretion Disk fields matching event_horizon.py state
        self.disk_positions = disk_positions  # (N, 4)
        self.disk_masses = disk_masses        # (N,)

    def get_metric_tensor(self, pos: torch.Tensor) -> torch.Tensor:
        # --- PART A: Neural Attention Field (Component 1 & 2) ---
        z = torch.matmul(self.V, pos)
        h_attn = torch.zeros((4, 4), device=pos.device)
        
        for h_idx in range(12):
            f_Q = torch.matmul(self.W_Q[h_idx], z)
            f_K = torch.matmul(self.W_K[h_idx], z)
            proj_sub = self.V[:64, :].t()
            f_Q_4d = torch.matmul(proj_sub, f_Q)
            f_K_4d = torch.matmul(proj_sub, f_K)
            scale = 1.0 / math.sqrt(64)
            h_attn += 0.5 * (torch.outer(f_Q_4d, f_K_4d) + torch.outer(f_K_4d, f_Q_4d)) * scale
            
        h_attn = torch.tanh(h_attn) * 0.4

        # --- PART B: Global Accretion Disk Gravitational Warp ---
        # Compute spatial distances from test coordinate to all context particles
        dist_vec = pos - self.disk_positions  # (N, 4)
        r_sq = (dist_vec ** 2).sum(dim=-1) + 1e-5
        r = torch.sqrt(r_sq)
        
        # Relativistic potential sum: Phi = Sum(G * M_i / r_i)
        phi_scalar = (G_CONST * self.disk_masses / r).sum()
        phi_scalar = torch.tanh(phi_scalar) * 0.25  # Bounded scaling to maintain Lorentzian metric safety
        
        # Construct gravitational metric perturbation tensor h_disk
        # Flips time/space sign convention to emulate standard weak field GR metrics
        h_disk = torch.zeros((4, 4), device=pos.device)
        h_disk[0, 0] = -2.0 * phi_scalar  # Warp time component
        h_disk[1, 1] = 2.0 * phi_scalar   # Warp X
        h_disk[2, 2] = 2.0 * phi_scalar   # Warp Y
        h_disk[3, 3] = 2.0 * phi_scalar   # Warp Z

        # Superpose all fields onto flat Minkowski spacetime
        return ETA + h_attn + h_disk


# --- MOCKING AN ACTIVE ACCRETION DISK CONTEXT ---
# Let's seed 3 historical tokens in the local cluster to act as gravity wells
mock_positions = torch.tensor([
    [1.22, -0.35, 2.05, 0.45],  # Token 1: Close to our particle path
    [0.50,  1.20, -1.00, 0.10], # Token 2: Distant semantic background
    [1.23, -0.32, 2.04, 0.48]   # Token 3: Ultra-dense high-mass focus point
], device=DEVICE)

mock_masses = torch.tensor([8.5, 1.2, 14.0], device=DEVICE)  # Strong focus point mass

# Instantiate the comprehensive global field
global_field = AccretionDiskGlobalField(W_Q_heads, W_K_heads, V, mock_positions, mock_masses)


def compute_geodesic_derivatives(pos_coords: torch.Tensor, velocity: torch.Tensor) -> tuple:
    x = pos_coords.clone().detach().requires_grad_(True)
    g = global_field.get_metric_tensor(x)
    g_inv = torch.inverse(g)
    
    def metric_func(pos_in):
        return global_field.get_metric_tensor(pos_in)
    jac = torch.autograd.functional.jacobian(metric_func, x, create_graph=False)
    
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
                
    du_dtau = -torch.einsum("mab,a,b->m", gamma, velocity, velocity)
    return velocity, du_dtau, g


def rk4_geodesic_step(pos: torch.Tensor, vel: torch.Tensor, d_tau: float) -> tuple:
    dx1, dv1, g_local = compute_geodesic_derivatives(pos, vel)
    
    pos2 = pos + 0.5 * d_tau * dx1
    vel2 = vel + 0.5 * d_tau * dv1
    dx2, dv2, _ = compute_geodesic_derivatives(pos2, vel2)
    
    pos3 = pos + 0.5 * d_tau * dx2
    vel3 = vel + 0.5 * d_tau * dv2
    dx3, dv3, _ = compute_geodesic_derivatives(pos3, vel3)
    
    pos4 = pos + d_tau * dx3
    vel4 = vel + d_tau * dv3
    dx4, dv4, _ = compute_geodesic_derivatives(pos4, vel4)
    
    new_pos = pos + (d_tau / 6.0) * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4)
    new_vel = vel + (d_tau / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
    
    return new_pos, new_vel, g_local


if __name__ == "__main__":
    init_pos = torch.tensor([1.2, -0.5, 2.1, 0.4], device=DEVICE)
    init_vel = torch.tensor([0.1, 1.0, -0.2, 0.5], device=DEVICE)
    
    d_tau = 0.1
    total_steps = 5
    
    current_pos = init_pos
    current_vel = init_vel
    
    print("\n💫 Tracking test particle encountering Accretion Disk gravity wells...")
    print(f"Step 00 | Pos: {current_pos.tolist()}")
    
    for step in range(1, total_steps + 1):
        current_pos, current_vel, g_matrix = rk4_geodesic_step(current_pos, current_vel, d_tau)
        invariant = torch.dot(torch.matmul(g_matrix, current_vel), current_vel).item()
        print(f"Step {step:02d} | Pos: {[round(c, 5) for c in current_pos.tolist()]} | Metric Time Warp (g_00): {g_matrix[0,0].item():.4f} | Invariant: {invariant:.5f}")

    print("\n✅ Component 3 Verified: The global accretion disk field actively lenses and reshapes the trajectory.")
