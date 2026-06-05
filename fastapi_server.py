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

import uuid
import asyncio
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import torch

# GWP stands for Geodesic Wavefront Propagation.
# Server uses the EventHorizonEngine in GWP mode (token_idx + disk injection + tau chirp).

# Backward-compat shim during Phase 0 modularization.
# Prefer: from wells_core.serving.server import app
from wells_core.serving.server import app, get_mother_singularity, Session, log_physics_state
from wells_core import (
    WellsLiteCore as EventHorizonEngine,
    MotherSingularity,
    GLOBAL_SINGULARITY,
)
from wells_core.memory import SingularityIndex
from wells_core.config import (
    EMBED_DIM, HAWKING_TEMP_BASE, HORIZON_RES, G_CONST, C_SPEED, PHYSICS_TUNING,
)

app = FastAPI(title="Wells‑Lite Event Horizon Inference Server")

# Protocol constant (clients should import or match this)
TRANSMISSION_COMPLETE = "[TRANSMISSION COMPLETE]"

# ---------------------------------------------------------------------------
# THE MOTHER SINGULARITY (loaded once for the entire process)
# ---------------------------------------------------------------------------
_MOTHER_SINGULARITY: Optional[MotherSingularity] = None


def get_mother_singularity() -> MotherSingularity:
    """Return the single shared Mother Singularity, creating it on first access."""
    global _MOTHER_SINGULARITY
    if _MOTHER_SINGULARITY is None:
        # Pass the (editable) PHYSICS_TUNING dict so scattering strength, sigmas, h_attn_scale etc.
        # are taken from the single source of truth at the top of event_horizon.py.
        _MOTHER_SINGULARITY = MotherSingularity(physics_tuning=PHYSICS_TUNING)
    return _MOTHER_SINGULARITY

# ---------------------------------------------------------------------------
# Session wrapper – each connected client gets its own isolated engine instance.
# ---------------------------------------------------------------------------
class Session:
    def __init__(self):
        self.session_id: str = str(uuid.uuid4())

        # Get the single shared Mother Singularity (loaded only once in the whole process)
        mother = get_mother_singularity()

        # Each session still gets its own EventHorizonEngine for isolated physics state
        # (accretion disk, local singularity, black hole mass/spin, event queue, etc.),
        # but it binds to the Mother's neural weights instead of duplicating them.
        self.engine = EventHorizonEngine(
            start_background=False, 
            mother=mother, 
            event_queue_size=20,           # Option B - same as interactive physics demo
            physics_tuning=PHYSICS_TUNING, # allows constructor-level override / visibility
        )
        # Give server sessions the FULL set of boosted initial conditions from run_physics_demo.py (Option 2)
        # This ensures per-session engines start with the same "hot" physics state the interactive demo uses:
        # strong BH, larger radiation queue, visible diagnostics, and a slightly warmed quantum amplitude
        # so the first generations already feel the accretion disk dynamics instead of cold start.
        self.engine.bh_mass = 250.0
        self.engine.last_rs = 2.0 * G_CONST * self.engine.bh_mass / (C_SPEED**2)
        self.engine.verbose = True         # Temporary for debugging physics (Option C visibility)
        self.engine.quantum_amplitude = 0.12   # Start slightly above baseline 0.05 so amplitude→temp link engages immediately
        self.engine.last_entropy = 0.75        # Seed so delta_entropy logic has realistic history from tick 0
        self.engine.redshift_decay_rate = 0.1  # Explicit (matches demo default) for consistent redshift behavior

        # GWP-aware warm-up using the new token_idx interface (Option B)
        if hasattr(self.engine, 'token_positions') and self.engine.V_bridge is not None:
            try:
                warmup_token_idx = 0  # safe starting token
                _ = self.engine(warmup_token_idx)
                print(f"[Session {self.session_id}] ✅ GWP forward path pre-warmed with token_idx.")
            except Exception as e:
                print(f"[Session {self.session_id}] ⚠️ GWP warm-up failed: {e}")

        # === ACTIVE PHYSICS CALIBRATIONS (A / B / C + Dynamic Gamma) ===
        # These live in the EventHorizonEngine and are automatically active for every session:
        #   A. Logarithmic Temperature Scaling → get_effective_temperature uses log1p to prevent plasma (temp stays ~1.0-1.35)
        #   B. Mass-Dependent Orbital Decay   → spawn_particle now protects heavy tokens from falling in too fast
        #   C. Balanced Unified Field         → gamma=2.0 so semantic entanglement matches gravitational lensing strength
        #   D. Dynamic Gamma Scaling          → gamma scales with sqrt(bh_mass) in every layer to prevent Semantic Erasure as the black hole grows over long sessions

        # Create a private local singularity for this session (still per-client)
        self.local_singularity = SingularityIndex(
            EMBED_DIM,
            max_elements=50000,
            index_name=self.session_id  # unique per‑session name
        )

        # Background physics loop – runs until the websocket disconnects.
        self._running = False
        self._physics_task = None

    def start(self):
        """Start the background physics worker for this session."""
        if not self._running:
            self._running = True
            self._physics_task = asyncio.create_task(self._physics_worker())

    async def _physics_worker(self):
        """Continuously step the physics simulation for this session.
        The original engine uses a sleep(0.01) inside its thread version; we keep the same
        cadence (DT = 0.05 s) to match the physical model.
        """
        while self._running:
            await asyncio.to_thread(self.engine.step_physics)
            # Give the event loop a chance to schedule other coroutines.
            await asyncio.sleep(0.05)

    async def shutdown(self):
        """Gracefully stop the background loop and persist the singularity."""
        self._running = False
        try:
            # Bounded wait so one bad physics task doesn't hang shutdown
            await asyncio.wait_for(self._physics_task, timeout=3.0)
        except asyncio.TimeoutError:
            pass
        except Exception:
            pass  # task may have already failed or been cancelled
        # Only the per-session local singularity is saved here.
        # Global is best-effort saved on process exit or explicit calls.
        self.engine.shutdown(save_global=False)

# ---------------------------------------------------------------------------
# In‑memory registry of active sessions.
# ---------------------------------------------------------------------------
_sessions: dict[str, Session] = {}

def log_physics_state(session_id: str, engine: "EventHorizonEngine", note: str = ""):
    """Helper to log key physics quantities for a session (for visibility)."""
    amp = getattr(engine, "quantum_amplitude", 0.05)
    absorbed = getattr(engine, "last_absorbed_this_tick", 0)
    bh = engine.bh_mass
    active = engine.active_counts.sum().item()
    rs = getattr(engine, "last_rs", 0.0)
    sing_size = len(engine.singularity.metadata)
    g00 = getattr(engine, "last_g00", 0.0)
    g_range = getattr(engine, "last_g00_range", (g00, g00))
    g00_delta = g_range[1] - g_range[0] if g_range else 0.0
    eff_layer = getattr(engine, "last_effective_layer", 6.5)
    eff_layer_range = getattr(engine, "last_effective_layer_range", (eff_layer, eff_layer))
    eff_layer_delta = eff_layer_range[1] - eff_layer_range[0] if eff_layer_range else 0.0
    # eff_layer is now the final (tau=1) "semantic" layer that dictated the collapse; sweep shows the chirp range experienced during the flight
    # h_attn_00 and h_disk_00 to see the relative strength of spectral chirp vs disk gravity on the metric
    h_attn_00 = 0.0
    h_disk_00 = 0.0
    if hasattr(engine, 'unified_field') and hasattr(engine.unified_field, 'last_h_attn'):
        h_attn_00 = engine.unified_field.last_h_attn[0, 0].item()
        h_disk_00 = engine.unified_field.last_h_disk[0, 0].item()
    # New GWP scattering + geometry diagnostics (for tuning disk vs scattering balance)
    scatter = getattr(engine, "last_scatter_mag", 0.0)
    pnorm = getattr(engine, "last_pos_norm", 0.0)
    # Surface the Option 1 physics→temperature link so we can see what sampling temp
    # the current quantum_amplitude is actually driving.
    try:
        eff_temp = engine.get_effective_temperature(HAWKING_TEMP_BASE)
    except Exception:
        eff_temp = HAWKING_TEMP_BASE
    print(f"[Server Physics][{session_id}] {note} | Amp: {amp:.2f} | EffTemp: {eff_temp:.2f} | Absorbed: {absorbed:2d} | BH: {bh:6.1f} | Active: {active:3d} | rs: {rs:5.2f} | g00: {g00:+.4f} (delta {g00_delta:+.4f}) | eff_layer: {eff_layer:.1f} (sweep {eff_layer_delta:.1f}) | h_attn00: {h_attn_00:+.4f} | h_disk00: {h_disk_00:+.4f} | scatter: {scatter:.3f} | posnorm: {pnorm:.2f} | Sing: {sing_size:4d}")

# ---------------------------------------------------------------------------
# WebSocket endpoint – streamed token generation.
# ---------------------------------------------------------------------------
@app.websocket("/ws/generate")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    # Create a fresh session for this connection.
    session = Session()
    session.start()
    _sessions[session.session_id] = session
    try:
        while True:
            # Receive the next prompt from the client (plain text).
            init_msg = await ws.receive_text()
            if not init_msg:
                continue
            prompt = init_msg.strip()
            
            log_physics_state(session.session_id, session.engine, "Prompt start")
            
            # === THE FIX: Error Catching Armor ===
            try:
                # Encode the prompt – the engine works with torch tensors on DEVICE.
                input_ids = torch.tensor(session.engine.tokenizer.encode(prompt), device=session.engine.embedding.weight.device).unsqueeze(0)
                generated = input_ids
                max_tokens = 100  

                # Option 1 + 2: mirror the demo/generate path by setting the flag so step_physics
                # respects _is_generating (keeps more flares queued, applies full radiation logic).
                # This is required for server sessions to experience the same boosted physics
                # dynamics (amplitude ramp, redshift, accretion, HAWKING_FLARE spawning) as the interactive demo.
                session.engine._is_generating = True
                try:
                    # Detect if this engine is running in full GWP mode (Phase 3+)
                    is_gwp_mode = (
                        hasattr(session.engine, 'token_positions') and 
                        hasattr(session.engine, 'unified_field') and 
                        session.engine.V_bridge is not None
                    )

                    if is_gwp_mode:
                        # ====================== GWP MODE (Option B) ======================
                        prompt_token_ids = session.engine.tokenizer.encode(prompt)
                        if not prompt_token_ids:
                            prompt_token_ids = [0]  # fallback
                            
                        # --- INJECT PROMPT INTO ACCRETION DISK ---
                        # This physically places the context into the simulation so its gravity bends the geodesic
                        device = session.engine.embedding.weight.device
                        for p_tid in prompt_token_ids:
                            p_vec = session.engine.embedding(torch.tensor([p_tid], device=device)).detach()
                            session.engine.spawn_particle(p_vec.squeeze(0), p_tid)

                        last_token_idx = prompt_token_ids[-1]
                        recent_tokens = list(prompt_token_ids[-10:])  # seed with prompt for repetition penalty

                        for token_idx in range(max_tokens):
                            # Handle Hawking radiation / flares (still works)
                            try:
                                event_type = session.engine.event_queue.get_nowait()
                                if event_type in ["HAWKING_FLARE", "HAWKING_EVAPORATION_TICK"]:
                                    last_emb = session.engine.embedding(torch.tensor([last_token_idx], device=device)).detach().cpu().numpy()
                                    available = len(session.engine.singularity.metadata) + len(GLOBAL_SINGULARITY.metadata)
                                    k_val = min(3 if event_type == "HAWKING_FLARE" else 1, max(1, available))
                                    memories = session.engine.safe_radiate(last_emb, k=k_val, use_combined=True)
                                    for mem in memories:
                                        mem_id = mem["token_id"]
                                        mem_vec = session.engine.embedding(torch.tensor([mem_id], device=device)).detach()
                                        vel = torch.tensor([0., 5.0, 0., 0.], device=device) if event_type == "HAWKING_FLARE" else None
                                        session.engine.spawn_particle(mem_vec.squeeze(0), mem_id, vel=vel)
                                    log_physics_state(session.session_id, session.engine, f"{event_type} processed")
                            except Exception:
                                pass

                            # Core GWP call
                            if token_idx == 0:
                                print(f"[GWP] Using new token_idx-based forward for prompt: '{prompt}'")

                            try:
                                logits = session.engine(last_token_idx)
                            except Exception as fwd_e:
                                print(f"[GWP] forward failed at token {token_idx}: {fwd_e}")
                                # emit a safe fallback token (space or period) and continue so the stream can still complete
                                try:
                                    await ws.send_text(" ")
                                except Exception:
                                    pass
                                last_token_idx = 0
                                continue

                            effective_temp = session.engine.get_effective_temperature(HAWKING_TEMP_BASE)
                            next_logits = logits[:, -1, :] / effective_temp
                            next_logits = torch.nan_to_num(next_logits, nan=-1e4, posinf=1e4, neginf=-1e4)
                            # Hard clamp: even with physics steering, the projected logits can occasionally
                            # be extreme; this keeps softmax and sampling sane.
                            next_logits = torch.clamp(next_logits, min=-25.0, max=25.0)
                            # Stronger repetition penalty + nucleus (top-p) sampling for better quality and less gibberish loops
                            penalty = 2.5
                            for rt in recent_tokens[-15:]:
                                if 0 <= rt < next_logits.shape[1]:
                                    next_logits[0, rt] -= penalty * effective_temp
                            # Nucleus (top-p) sampling - corrected prefix mask on sorted
                            probs = torch.softmax(next_logits, dim=-1)
                            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                            cumulative = torch.cumsum(sorted_probs, dim=-1)
                            # keep tokens until cumulative mass just exceeds p (plus the argmax)
                            p = 0.88
                            nucleus_mask = cumulative <= p
                            nucleus_mask[..., 0] = True
                            # zero everything after the cutoff in the sorted list
                            cutoff = ((cumulative > p).long().argmax(dim=-1, keepdim=True) + 1).clamp(min=1)
                            ar = torch.arange(sorted_probs.size(-1), device=probs.device).unsqueeze(0)
                            nucleus_mask = ar < cutoff
                            nucleus_mask[..., 0] = True
                            # scatter only the kept mass back into vocab order, re-normalize
                            probs = torch.zeros_like(probs)
                            probs.scatter_(1, sorted_indices, sorted_probs * nucleus_mask)
                            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-12)
                            next_token_idx = torch.multinomial(probs, num_samples=1).item()

                            # --- INJECT NEW TOKEN INTO ACCRETION DISK ---
                            # Ensures the model remembers its own generated output
                            new_vec = session.engine.embedding(torch.tensor([next_token_idx], device=device)).detach()
                            session.engine.spawn_particle(new_vec.squeeze(0), next_token_idx)

                            recent_tokens.append(next_token_idx)
                            if len(recent_tokens) > 20:
                                recent_tokens.pop(0)

                            # Decode and stream
                            token_str = session.engine.tokenizer.decode([next_token_idx])
                            await ws.send_text(token_str)
                            await asyncio.sleep(0)

                            last_token_idx = next_token_idx

                            # Periodic logging + VRAM tracking
                            if (token_idx + 1) % 10 == 0:
                                log_physics_state(session.session_id, session.engine, f"Token {token_idx + 1}")
                                if torch.cuda.is_available():
                                    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
                                    cached = torch.cuda.memory_reserved() / (1024 ** 2)
                                    print(f"🌌 [VRAM Tracking] Session {session.session_id} | Allocated: {allocated:.1f} MB | Cached: {cached:.1f} MB")

                    else:
                        # ====================== LEGACY / OLD PATH ======================
                        # Original behavior for non-GWP engines
                        for token_idx in range(max_tokens):
                            # ... (keep the original radiation + sliding window + engine(generated) logic)
                            try:
                                event_type = session.engine.event_queue.get_nowait()
                                if event_type in ["HAWKING_FLARE", "HAWKING_EVAPORATION_TICK"]:
                                    last_emb = session.engine.embedding(generated[0, -1]).detach().cpu().numpy()
                                    available = len(session.engine.singularity.metadata) + len(GLOBAL_SINGULARITY.metadata)
                                    k_val = min(3 if event_type == "HAWKING_FLARE" else 1, max(1, available))
                                    memories = session.engine.safe_radiate(last_emb, k=k_val, use_combined=True)
                                    device = session.engine.embedding.weight.device
                                    for mem in memories:
                                        mem_id = mem["token_id"]
                                        mem_vec = session.engine.embedding(torch.tensor([mem_id], device=device)).detach()
                                        vel = torch.tensor([0., 5.0, 0., 0.], device=device) if event_type == "HAWKING_FLARE" else None
                                        session.engine.spawn_particle(mem_vec.squeeze(0), mem_id, vel=vel)
                                    log_physics_state(session.session_id, session.engine, f"{event_type} processed")
                            except Exception:
                                pass

                            if generated.size(1) >= HORIZON_RES:
                                generated = generated[:, -(HORIZON_RES - 1):]
                                if hasattr(session.engine, "_last_seq_len"):
                                    session.engine._last_seq_len = generated.size(1) - 1

                            logits = session.engine(generated)
                            logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
                            effective_temp = session.engine.get_effective_temperature(HAWKING_TEMP_BASE)
                            next_logits = logits[:, -1, :] / effective_temp
                            next_logits = torch.nan_to_num(next_logits, nan=-1e4, posinf=1e4, neginf=-1e4)
                            next_logits = torch.clamp(next_logits, min=-25.0, max=25.0)
                            probs = torch.softmax(next_logits, dim=-1)
                            next_token = torch.multinomial(probs, num_samples=1)
                            generated = torch.cat((generated, next_token), dim=1)

                            token_str = session.engine.tokenizer.decode([next_token.item()])
                            await ws.send_text(token_str)
                            await asyncio.sleep(0)

                            if (token_idx + 1) % 10 == 0:
                                log_physics_state(session.session_id, session.engine, f"Token {token_idx + 1}")
                                if torch.cuda.is_available():
                                    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
                                    cached = torch.cuda.memory_reserved() / (1024 ** 2)
                                    print(f"🌌 [VRAM Tracking] Session {session.session_id} | Allocated: {allocated:.1f} MB | Cached: {cached:.1f} MB")

                finally:
                    session.engine._is_generating = False
                    
                # Mark end of stream for this prompt.  Guarded so that even if the generation
                # loop was interrupted we still terminate the client receive loop cleanly.
                try:
                    await ws.send_text("\n" + TRANSMISSION_COMPLETE)
                except Exception:
                    pass
                log_physics_state(session.session_id, session.engine, "Prompt complete")
                
            except Exception as e:
                import traceback
                traceback.print_exc()
                # Instead of crashing silently, send the crash report back to the user
                await ws.send_text(f"\n\n[SERVER ERROR ANOMALY]: {str(e)}\n[TRANSMISSION COMPLETE]")
                
    except WebSocketDisconnect:
        print(f"⚠️ Client disconnected – cleaning up session {session.session_id}")
    finally:
        # Cleanup – stops physics thread and saves singularity.
        await session.shutdown()
        _sessions.pop(session.session_id, None)

# ---------------------------------------------------------------------------
# Simple health check.
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return {"message": "Wells‑Lite Event Horizon server is alive"}
