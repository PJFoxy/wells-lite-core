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
wells_core.training.losses
Combined objective for physics-native pretraining.

L = L_LM + lambda_phys * L_phys

L_LM : standard next-token cross-entropy (language modeling)
L_phys : sum of differentiable physics residuals computed from the
         internal geodesic flight state (FlightTrace, metric summaries,
         scattering forces, final position, etc.).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from wells_core.utils.diagnostics import FlightTrace


def lm_cross_entropy(
    logits: torch.Tensor,  # (1, 1, vocab) or (batch, seq, vocab) squeezed as needed
    target: torch.Tensor,  # scalar token id or (batch,)
    ignore_index: int = -100,
) -> torch.Tensor:
    """Standard LM loss. Works for the single-token GWP forward used in training."""
    # logits expected [1, 1, V] or flattened
    if logits.dim() == 3:
        logits = logits.squeeze(0)  # [1, V] or handle batch later
    return F.cross_entropy(logits, target.view(-1), ignore_index=ignore_index)


def physics_residual_loss(
    model: Any,  # WellsLiteCore instance after a forward that populated last_flight_trace etc.
    flight_trace: Optional[FlightTrace] = None,
    last_metric_summary: Optional[Dict[str, float]] = None,
    weight_metric: float = 0.01,  # lowered; we allow strong fields for the chirp to do real work
    weight_scatter: float = 0.02,
    weight_manifold: float = 0.03,
    target_radius: float = 3.0,
    weight_signature: float = 0.05,
) -> torch.Tensor:
    """
    Compute scalar physics residual loss.

    This version emphasizes *structural geometric laws* over pure range regularizers:
    - Metric signature preservation (Lorentzian: 1 negative, 3 positive eigenvalues).
    - Soft manifold centering.
    - Scatter "aliveness" (non-vanishing but bounded forces).
    - (Optional) trace-based chirp progression.

    The previous "keep weak field" (large h penalty) is down-weighted because
    h_attn_scale ~ 3 deliberately creates strong effective curvature for the spectral chirp
    to steer syntax->semantics. Enforcing weak field would fight the architecture.

    The LM loss provides the main supervision; these terms encourage the *learned dynamics*
    (metric + scattering) to remain geometrically coherent along the realized trajectories.
    """
    params = [p for p in model.parameters() if p is not None]
    dev = params[0].device if params else torch.device("cpu")
    loss = torch.zeros(1, device=dev)

    # 1. Metric signature law (core geometric invariant)
    # Recompute g at the final live position if available; penalize non-Lorentzian signature.
    pos = getattr(model, 'last_pos', None)
    Vb = getattr(model, 'V_bridge', None)
    if pos is not None and Vb is not None and hasattr(model, 'unified_field'):
        try:
            # Use tau=1.0 (end of flight, deep semantic layer) and current disk if possible
            disk_pos = None
            disk_m = None
            # disk may be expensive to extract; for signature we can ignore disk gravity or use last known
            g = model.unified_field.get_metric_tensor(pos, Vb, 1.0, disk_pos, disk_m,
                                                      getattr(model, 'physics_tuning', None))
            eigs = torch.linalg.eigvalsh(g)  # real symmetric
            # Sort: expect [negative, positive, positive, positive]
            eigs_sorted = torch.sort(eigs)[0]
            # Penalize if the smallest is not clearly negative or others not positive
            loss = loss + weight_signature * torch.relu( - eigs_sorted[0] - 0.5 )**2   # time component should be <= -0.5 or so
            loss = loss + weight_signature * torch.relu( -eigs_sorted[1] )**2
            loss = loss + weight_signature * torch.relu( -eigs_sorted[2] )**2
            loss = loss + weight_signature * torch.relu( -eigs_sorted[3] )**2
            # Also discourage degeneracy (eigs too close to zero)
            loss = loss + 0.01 * torch.relu( 0.2 - eigs_sorted[1:].abs().min() )**2
        except Exception:
            pass  # don't break training if g computation has issues

    # 2. (Down-weighted) metric perturbation size - we tolerate strong h because of chirp design
    if last_metric_summary is None:
        last_metric_summary = getattr(model, 'last_metric_summary', {})
    h_attn = last_metric_summary.get('h_attn_00', 0.0)
    h_disk = last_metric_summary.get('h_disk_00', 0.0)
    if isinstance(h_attn, (int, float)):
        h_attn = torch.tensor(h_attn, device=loss.device)
    if isinstance(h_disk, (int, float)):
        h_disk = torch.tensor(h_disk, device=loss.device)
    loss = loss + weight_metric * (h_attn**2 + h_disk**2)

    # 3. Scatter regularizer (keep the non-linear "forces" active but controlled)
    scatter = getattr(model, 'last_scatter_mag', 0.0)
    if isinstance(scatter, (int, float)):
        scatter = torch.tensor(scatter, device=loss.device)
    scatter_loss = torch.relu(scatter - 5.0)**2 + torch.relu(0.2 - scatter)**2
    loss = loss + weight_scatter * scatter_loss

    # 4. Manifold regularizer
    pos_norm = getattr(model, 'last_pos_norm', target_radius)
    if isinstance(pos_norm, (int, float)):
        pos_norm = torch.tensor(pos_norm, device=loss.device)
    manifold_loss = (pos_norm - target_radius) ** 2
    loss = loss + weight_manifold * manifold_loss

    # 5. From trace (display only; main grad comes via LM on endpoint + signature above)
    if flight_trace is None:
        flight_trace = getattr(model, 'last_flight_trace', None)
    if flight_trace is not None and flight_trace.steps:
        eff_start = flight_trace.eff_layer_start
        eff_end = flight_trace.eff_layer_end
        sweep = abs(eff_end - eff_start)
        if sweep < 3.5:
            loss = loss + 0.005 * (3.5 - sweep) ** 2

    # 6. Richer ODE residual using live intermediates (Phase 2 improvement)
    # Penalize inconsistency between the realized discrete velocity changes and what
    # the current metric + scattering "law" predicts at the points along the path.
    # This is a proper physics residual (geodesic ODE) rather than just range clipping.
    ode_res = _compute_ode_residual(model, weight=0.05)
    loss = loss + ode_res

    return loss


def _compute_ode_residual(model: Any, weight: float = 0.05) -> torch.Tensor:
    """Helper: compute per-step geodesic ODE residual from live flight data."""
    poss = getattr(model, 'last_live_positions', None)
    vels = getattr(model, 'last_live_velocities', None)
    if not poss or not vels or len(poss) < 2:
        return torch.zeros(1, device=next(model.parameters()).device if any(model.parameters()) else 'cpu')

    n = len(poss) - 1
    dtau = 1.0 / n   # approx, since total tau ~1

    Vb = getattr(model, 'V_bridge', None)
    if Vb is None:
        return torch.zeros(1, device=poss[0].device)

    # disk captured at start of this flight (for accurate metric during residual eval)
    dpos = getattr(model, 'last_flight_disk_positions', None)
    dm = getattr(model, 'last_flight_disk_masses', None)

    res = torch.zeros(1, device=poss[0].device)
    for i in range(n):
        p = poss[i]
        v = vels[i]
        tau_i = torch.tensor( (i + 0.5) * dtau , device=p.device, dtype=p.dtype)

        try:
            _, dv_exp, _ = model.compute_geodesic_derivatives(
                p, v, Vb, tau_i, dpos, dm
            )
            dv_obs = (vels[i+1] - v) / dtau
            res = res + (dv_obs - dv_exp).pow(2).mean()
        except Exception:
            pass  # if deriv fails for some reason, skip

    return weight * res / n


def combined_physics_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    model: Any,
    flight_trace: Optional[FlightTrace] = None,
    lm_weight: float = 1.0,
    physics_weight: float = 0.1,
    **physics_kwargs,
) -> Dict[str, torch.Tensor]:
    """
    Full training objective for one (or accumulated) token prediction.

    Returns dict with 'total', 'lm', 'physics' for logging.
    """
    lm = lm_cross_entropy(logits, target)
    phys = physics_residual_loss(model, flight_trace=flight_trace, **physics_kwargs)

    total = lm_weight * lm + physics_weight * phys

    return {
        "total": total,
        "lm": lm,
        "physics": phys,
    }
