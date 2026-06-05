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
wells_core.utils.tuning
Automated calibration and sweep tools for PHYSICS_TUNING (Phase 1).

Makes the engine "robust and tunable".

Usage:
    from wells_core.utils.tuning import TuningSweeper
    sweeper = TuningSweeper(engine_factory)
    best = sweeper.grid_search({"scatter_strength": [1.5, 2.5, 3.5], ...}, max_tokens=8)
    engine.update_physics_tuning(**best["params"])
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Callable, Dict, List, Optional

from wells_core.config import PHYSICS_TUNING, validate_physics_tuning


class TuningSweeper:
    """
    Lightweight automated calibration for physics parameters.

    Runs many short generations with different tuning combinations and
    scores them on a composite "health" metric:
      - stability (low variance in pos_norm, no explosions)
      - good chirp progression (eff_layer moves across a decent range)
      - reasonable diversity (not total collapse or total randomness)
      - physics "aliveness" (non-zero but not maxed scatter)

    This is the foundation for future Bayesian optimization or RL-on-physics.
    """

    def __init__(self, engine_factory: Callable[[], Any]):
        """
        engine_factory: a zero-arg callable that returns a fresh (or reset)
        WellsLiteCore / EventHorizonEngine instance, preferably with
        start_background=False for speed.
        """
        self.engine_factory = engine_factory

    def _score_one(self, engine: Any, prompt: str = "The field equations", max_tokens: int = 6) -> Dict[str, float]:
        """Run one short generation and return scalar scores."""
        try:
            # Reset any per-run state
            if hasattr(engine, "physics_trace"):
                engine.physics_trace = []

            text = engine.generate(prompt, max_tokens=max_tokens, step_physics_every=1)

            # Collect signals
            eff = getattr(engine, "last_effective_layer", 6.0)
            eff_range = getattr(engine, "last_effective_layer_range", (eff, eff))
            eff_sweep = max(0.0, eff_range[1] - eff_range[0])

            scatter = getattr(engine, "last_scatter_mag", 0.0)
            pos = getattr(engine, "last_pos_norm", 3.0)

            # Diversity proxy
            unique = len(set(text.split())) if text else 0
            diversity = min(1.0, unique / max(1, max_tokens * 0.6))

            # Stability: penalize extreme pos or zero scatter (dead field)
            stability = 1.0
            if pos > 5.0 or pos < 0.5:
                stability -= 0.4
            if scatter < 0.05:
                stability -= 0.35
            if scatter > 8.0:
                stability -= 0.25

            # Chirp health: we want the geodesic to experience a range of layers
            chirp_health = min(1.0, eff_sweep / 4.0)

            # Composite score (higher better)
            score = (
                0.35 * stability +
                0.30 * chirp_health +
                0.20 * diversity +
                0.15 * min(1.0, scatter / 3.0)   # "aliveness" without being crazy
            )

            return {
                "score": float(max(0.0, score)),
                "eff_layer": float(eff),
                "eff_sweep": float(eff_sweep),
                "scatter": float(scatter),
                "pos_norm": float(pos),
                "diversity": float(diversity),
                "stability": float(stability),
                "text_preview": text[:60] if text else "",
            }
        except Exception as e:
            return {"score": 0.0, "error": str(e)}

    def grid_search(
        self,
        param_grid: Dict[str, List[float]],
        n_trials: Optional[int] = None,
        max_tokens: int = 6,
        prompt: str = "In the spacetime",
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """
        Exhaustive (or limited) grid search over the provided param combinations.

        Returns the best param set + its scores.
        """
        keys = list(param_grid.keys())
        values = [param_grid[k] for k in keys]
        combos = list(itertools.product(*values))
        if n_trials is not None and n_trials < len(combos):
            combos = random.sample(combos, n_trials)

        best_score = -1.0
        best_params: Dict[str, float] = {}
        best_result: Dict[str, Any] = {}

        for combo in combos:
            params = {k: float(v) for k, v in zip(keys, combo)}
            params = validate_physics_tuning(params)  # safety

            engine = self.engine_factory()
            try:
                engine.update_physics_tuning(**params)
            except Exception:
                pass

            result = self._score_one(engine, prompt=prompt, max_tokens=max_tokens)
            score = result["score"]

            if verbose:
                print(f"[sweep] {params} -> score={score:.3f} eff_sweep={result.get('eff_sweep',0):.1f} scat={result.get('scatter',0):.2f}")

            if score > best_score:
                best_score = score
                best_params = params
                best_result = result

        return {
            "best_params": best_params,
            "best_score": best_score,
            "best_result": best_result,
            "trials": len(combos),
        }

    def random_search(
        self,
        param_space: Dict[str, tuple],  # (low, high) for each
        n_trials: int = 12,
        max_tokens: int = 6,
        prompt: str = "The geodesic",
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Random sampling in the hyper-rectangle."""
        best_score = -1.0
        best_params: Dict[str, float] = {}
        best_result: Dict[str, Any] = {}

        for _ in range(n_trials):
            params = {}
            for k, (lo, hi) in param_space.items():
                params[k] = random.uniform(lo, hi)
            params = validate_physics_tuning(params)

            engine = self.engine_factory()
            try:
                engine.update_physics_tuning(**params)
            except Exception:
                pass

            result = self._score_one(engine, prompt=prompt, max_tokens=max_tokens)
            score = result["score"]

            if verbose:
                print(f"[rand] { {k: round(v,3) for k,v in params.items()} } -> {score:.3f}")

            if score > best_score:
                best_score = score
                best_params = params
                best_result = result

        return {
            "best_params": best_params,
            "best_score": best_score,
            "best_result": best_result,
            "trials": n_trials,
        }


def auto_calibrate(
    engine: Any,
    quick: bool = True,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Convenience: run a small sweep on the given (already constructed) engine
    and immediately apply the best parameters found.

    Returns the chosen params.
    """
    def factory():
        # Return a copy-ish by resetting key physics state on the same object
        # (cheap for calibration; real use would clone weights if expensive)
        try:
            engine.physics_trace = []
            engine.last_flight_trace = None
        except Exception:
            pass
        return engine

    sweeper = TuningSweeper(factory)

    # Focused small grid around current good defaults
    grid = {
        "scatter_strength": [1.8, 2.5, 3.2],
        "h_attn_scale": [2.5, 3.0, 3.8],
        "disk_phi_scale": [0.008, 0.012, 0.018],
        "restoring_k": [0.15, 0.25, 0.35],
    }
    if not quick:
        grid["scatter_sigma_tau"] = [0.12, 0.18, 0.25]

    res = sweeper.grid_search(grid, max_tokens=5 if quick else 8, verbose=verbose)
    best = res["best_params"]

    if best:
        engine.update_physics_tuning(**best)
        if verbose:
            print(f"[auto_calibrate] Applied best params (score={res['best_score']:.3f}): {best}")

    return best
