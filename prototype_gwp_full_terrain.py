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
prototype_gwp_full_terrain.py

GWP stands for Geodesic Wavefront Propagation.

Merged Full GWP Prototype: Terrain + Metric + Integrator + Projection.
Uses the exact PCA + Fibonacci Pauli Exclusion terrain from Component 0
as the source of truth for accretion disk particle positions and masses.
Demonstrates the complete closed-loop Geodesic Wavefront Propagation pipeline.
"""

import math
import torch
from transformers import GPT2Tokenizer, GPT2Model

# --- COSMOLOGICAL CONSTANTS (matching your framework) ---
VOCAB_SIZE = 50257
EMBED_DIM = 768
GOLDEN_RATIO = 1.6180339887
PAULI_ORBIT_RADIUS = 0.5
SEMANTIC_SPREAD = 1.5
G_CONST = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🌌 Full GWP Pipeline (Terrain + Metric + Integrator) Initializing on {DEVICE}...")

# ============================================================
# COMPONENT 0: TERRAIN INITIALIZATION (Exact from prototype_fibonacci_terrain.py)
# ============================================================
print("\n[Component 0] Building 4D Accretion Disk Terrain (PCA + Pauli Exclusion)...")

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2 = GPT2Model.from_pretrained("gpt2")

with torch.no_grad():
    wte = gpt2.wte.weight.to(DEVICE)
    
    # Token Masses
    token_masses = torch.norm(wte, p=2, dim=1)
    
    # PCA Semantic Macro-Galaxies
    centered = wte - torch.mean(wte, dim=0)
    U, S, V = torch.pca_lowrank(centered, q=4)
    base_positions = U * S.unsqueeze(0) * SEMANTIC_SPREAD
    
    # Pauli Exclusion via Fibonacci Lattice
    indices = torch.arange(VOCAB_SIZE, device=DEVICE).float()
    phi = indices * GOLDEN_RATIO * math.pi
    theta = torch.acos(1.0 - 2.0 * (indices + 0.5) / VOCAB_SIZE)
    
    jitter_4d = torch.stack([
        torch.sin(theta) * torch.cos(phi),
        torch.sin(theta) * torch.sin(phi),
        torch.cos(theta),
        torch.sin(indices * 0.1)
    ], dim=1)
    
    # Final 4D Token Positions (the terrain)
    token_positions = base_positions + (jitter_4d * PAULI_ORBIT_RADIUS)

print("✅ Terrain built: 50,257 tokens mapped with semantic clustering + Pauli micro-orbits.")

# ============================================================
# SHARED: Attention Field Logic (from Component 1)
# ============================================================
print("\n[Shared] Extracting Attention Weights for Metric Field...")

with torch.no_grad():
    qkv_w = gpt2.h[0].attn.c_attn.weight.t().to(DEVICE)
    q_w, k_w, _ = qkv_w.chunk(3, dim=0)
    W_Q_heads = q_w.view(12, 64, EMBED_DIM)
    W_K_heads = k_w.view(12, 64, EMBED_DIM)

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
            h += 0.5 * (torch.outer(f_Q_4d, f_K_4d) + torch.outer(f_K_4d, f_Q_4d)) * scale
        h = torch.tanh(h) * 0.4
        return ETA + h

# ============================================================
# COMPONENT 3: Global Field with Real Terrain Particles
# ============================================================
class AccretionDiskGlobalField:
    def __init__(self, W_Q, W_K, V_bridge, disk_positions, disk_masses):
        self.attention_field = SpacetimeAttentionField(W_Q, W_K, V_bridge)
        self.disk_positions = disk_positions
        self.disk_masses = disk_masses

    def get_metric_tensor(self, pos: torch.Tensor) -> torch.Tensor:
        # Neural Attention contribution
        h_attn = self.attention_field.get_metric_tensor(pos) - ETA
        
        # Disk Gravity contribution (using real terrain positions/masses)
        dist_vec = pos.unsqueeze(0) - self.disk_positions
        r = torch.sqrt((dist_vec ** 2).sum(dim=-1) + 1e-5)
        phi_scalar = (G_CONST * self.disk_masses / r).sum()
        phi_scalar = torch.tanh(phi_scalar) * 0.25
        
        h_disk = torch.zeros((4, 4), device=pos.device)
        h_disk[0, 0] = -2.0 * phi_scalar
        h_disk[1, 1] = 2.0 * phi_scalar
        h_disk[2, 2] = 2.0 * phi_scalar
        h_disk[3, 3] = 2.0 * phi_scalar
        
        return ETA + h_attn + h_disk

# ============================================================
# COMPONENT 2: Geodesic Integrator (RK4)
# ============================================================
def compute_geodesic_derivatives(field, pos_coords, velocity):
    x = pos_coords.clone().detach().requires_grad_(True)
    g = field.get_metric_tensor(x)
    g_inv = torch.inverse(g)
    
    def metric_func(p):
        return field.get_metric_tensor(p)
    jac = torch.autograd.functional.jacobian(metric_func, x, create_graph=False)
    
    gamma = torch.zeros((4, 4, 4), device=x.device)
    for mu in range(4):
        for alpha in range(4):
            for beta in range(4):
                val = 0.0
                for rho in range(4):
                    val += g_inv[mu, rho] * (jac[beta, rho, alpha] + jac[alpha, rho, beta] - jac[alpha, beta, rho])
                gamma[mu, alpha, beta] = 0.5 * val
    
    du_dtau = -torch.einsum("mab,a,b->m", gamma, velocity, velocity)
    return velocity, du_dtau, g

def rk4_geodesic_step(field, pos, vel, d_tau):
    dx1, dv1, g_local = compute_geodesic_derivatives(field, pos, vel)
    
    pos2 = pos + 0.5 * d_tau * dx1
    vel2 = vel + 0.5 * d_tau * dv1
    dx2, dv2, _ = compute_geodesic_derivatives(field, pos2, vel2)
    
    pos3 = pos + 0.5 * d_tau * dx2
    vel3 = vel + 0.5 * d_tau * dv2
    dx3, dv3, _ = compute_geodesic_derivatives(field, pos3, vel3)
    
    pos4 = pos + d_tau * dx3
    vel4 = vel + d_tau * dv3
    dx4, dv4, _ = compute_geodesic_derivatives(field, pos4, vel4)
    
    new_pos = pos + (d_tau / 6) * (dx1 + 2*dx2 + 2*dx3 + dx4)
    new_vel = vel + (d_tau / 6) * (dv1 + 2*dv2 + 2*dv3 + dv4)
    
    return new_pos, new_vel, g_local

# ============================================================
# COMPONENT 4: Projection Bridge (for completeness)
# ============================================================
class GWPProjectionBridge:
    def __init__(self, wte_matrix, V_bridge):
        self.wte = wte_matrix
        self.V = V_bridge

    def extract_logits(self, final_pos):
        if final_pos.dim() == 1:
            final_pos = final_pos.unsqueeze(-1)
        z = torch.matmul(self.V, final_pos).squeeze(-1)
        return torch.matmul(self.wte, z)

# ============================================================
# MAIN: Full Pipeline Demonstration
# ============================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("FULL GWP PIPELINE: Terrain → Metric → Integrator → Projection")
    print("="*60)

    # Select a small active "accretion disk" from the real terrain
    # (e.g., high-mass tokens for stronger gravitational effect in demo)
    num_disk_particles = 8
    top_mass_indices = torch.topk(token_masses, num_disk_particles).indices
    disk_positions = token_positions[top_mass_indices]
    disk_masses = token_masses[top_mass_indices]

    print(f"\n[Setup] Selected {num_disk_particles} high-mass tokens from terrain as active disk.")

    # Build the full dynamic metric field
    global_field = AccretionDiskGlobalField(W_Q_heads, W_K_heads, V, disk_positions, disk_masses)

    # Initialize a test particle
    init_pos = torch.tensor([1.2, -0.5, 2.1, 0.4], device=DEVICE)
    init_vel = torch.tensor([0.1, 1.0, -0.2, 0.5], device=DEVICE)

    # Integrate
    d_tau = 0.1
    steps = 5
    pos = init_pos
    vel = init_vel

    print(f"\n💫 Integrating geodesic through full terrain-derived field...")
    print(f"Step 00 | Pos: {pos.tolist()}")

    for s in range(1, steps + 1):
        pos, vel, g = rk4_geodesic_step(global_field, pos, vel, d_tau)
        invariant = torch.dot(torch.matmul(g, vel), vel).item()
        g00 = g[0, 0].item()
        print(f"Step {s:02d} | Pos: {[round(x,5) for x in pos.tolist()]} | g00: {g00:.4f} | Invariant: {invariant:.5f}")

    # Final projection (Component 4)
    print("\n[Component 4] Projecting final 4D position back to vocabulary logits...")
    projection = GWPProjectionBridge(wte, V)
    logits = projection.extract_logits(pos)
    top_vals, top_ids = torch.topk(logits, 5)

    print("\n🔮 Top 5 tokens from final geodesic endpoint:")
    for i, (val, tid) in enumerate(zip(top_vals, top_ids)):
        token = tokenizer.decode([tid.item()])
        print(f"  {i+1}. {repr(token):12s} (logit: {val.item():.2f})")

    print("\n✅ Full GWP Pipeline with Real Terrain Complete.")
