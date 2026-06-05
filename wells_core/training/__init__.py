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
wells_core.training
Physics-first training pipeline (Phase 2).

Enables end-to-end training of the metric field and scattering nodes
using a combination of next-token language modeling loss and
physics residuals (geodesic consistency, metric coherence, manifold constraints, etc.).

Typical usage for continued pretraining:

    from wells_core import WellsLiteCore
    from wells_core.training import PhysicsTrainer, combined_loss

    model = WellsLiteCore(start_background=False)
    model.make_physics_trainable(freeze_terrain=True)

    trainer = PhysicsTrainer(model)
    trainer.train_on_texts(physics_sentences, steps=100, lr=1e-4)
"""

from .losses import lm_cross_entropy, physics_residual_loss, combined_physics_loss
from .trainer import PhysicsTrainer

__all__ = [
    "lm_cross_entropy",
    "physics_residual_loss",
    "combined_physics_loss",
    "PhysicsTrainer",
]
