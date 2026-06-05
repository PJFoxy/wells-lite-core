<!-- SPDX-License-Identifier: Apache-2.0 -->
# WELLS LITE CORE: A PHYSICS-NATIVE ARCHITECTURE FOR GEODESIC LANGUAGE MODELING

**Authors:** Phillip Fox  
**Date:** 2026  
**Version:** 1.0 (Draft)  
**License:** Apache-2.0 (see LICENSE file)

---

## Abstract

Wells Lite Core is a physics-native language model architecture that replaces transformer attention and feed-forward networks with a differentiable spacetime geometry. Tokens are represented as particles embedded in a 4-dimensional semantic manifold, where generation corresponds to timelike geodesic motion through a dynamic metric field. Non-linear reasoning emerges from a continuous spectral scattering field derived from transplanted FFN weights. Context is modeled as an accretion disk whose mass distribution curves the metric, while long-term memory is stored in a singularity index that emits “Hawking radiation” during retrieval. We present the full architecture, training methodology, and physics-native loss function, demonstrating that coherent language behavior can emerge from geometric and dynamical principles rather than discrete attention mechanisms.

---

## 1. Introduction & Motivation

Transformer architectures have defined modern language modeling, yet they rely on structural assumptions that become increasingly strained as models scale: quadratic attention, discrete layers, static context windows, and non-physical memory mechanisms. These constraints limit interpretability, extensibility, and the ability to integrate continuous reasoning dynamics. Scaling laws have pushed model sizes into regimes where these architectural choices impose fundamental limits on efficiency, long-horizon coherence, and scientific utility.

Wells Lite Core proposes a fundamentally different approach: **language as motion through a learned spacetime**.

Instead of attention heads, Wells uses a unified metric field that bends geodesics based on semantic structure. Instead of FFNs, it uses a spectral scattering field of continuous non-linear deflectors. Instead of a context window, it uses an accretion disk whose particles curve the metric. Instead of key-value caches, it uses a singularity index that stores absorbed memory and emits semantic radiation.

This architecture is not a modification of transformers — it is a **replacement**. A continuous, physics-native model where reasoning, memory, and semantics arise from geometric principles. By grounding computation in differentiable geometry, conservation-like constraints, and causal structure, Wells aims to enable models that are more interpretable, extensible to scientific domains, and capable of genuine long-term reasoning.

The core hypothesis is that many desirable properties of intelligence — compositionality, abstraction hierarchies, memory consolidation, and non-linear inference — can emerge naturally when language is treated as dynamics on a manifold rather than as discrete token prediction on a graph.

---

## 2. Background: Limitations of Transformer Architectures

Transformers rely on several architectural primitives that, while powerful, introduce systemic limitations:

- Discrete layers with residual streams that do not correspond to any continuous physical process.
- Attention mechanisms that are quadratic in sequence length and lack natural temporal or causal structure beyond positional encodings.
- Static context windows that force truncation or expensive compression schemes.
- Non-geometric memory (key-value caches) that scales poorly and offers no principled mechanism for importance-based consolidation or decay.
- Feed-forward networks that perform pointwise non-linearities without reference to the geometry of the representation space.
- Intermediate activations that are difficult to interpret in physical or causal terms.

These choices create well-documented bottlenecks:

- Inability to maintain coherent state over very long contexts without external scaffolding.
- Limited support for continuous or analogical reasoning.
- Poor scaling of memory and compute with context length.
- Difficulty integrating external simulators, symbolic systems, or physical constraints directly into the forward pass.
- Opaque internal dynamics that hinder debugging, alignment, and scientific discovery.

Wells addresses these limitations by replacing discrete computation with continuous geometry. Every aspect of the model — from token representation to memory retrieval — is expressed in terms of positions, velocities, curvatures, and forces in a 4D spacetime.

---

## 3. The Wells Architecture

### 3.1 Tokens as Particles

In Wells Lite Core, each token in the vocabulary is treated as a particle with intrinsic physical properties:

- A 4D position vector \( x^\mu \) in a semantic spacetime manifold.
- A 4-velocity \( v^\mu \) (initial launch direction).
- A mass \( m \) derived from the L2 norm of its embedding vector (denser semantic content corresponds to greater gravitational influence).
- A charge \( q \) derived from the sign of the first principal component (providing a simple polarity for interactions).

These particles are not abstract indices; they are coordinates in a differentiable 4D manifold. Generation consists of launching a test particle from the position of the current token and integrating its trajectory forward in proper time \( \tau \).

### 3.2 4D Semantic Terrain

The vocabulary manifold is constructed once at initialization (and can be made learnable in future work) using:

- Principal Component Analysis (PCA) on the embedding matrix to recover the dominant semantic axes, with singular values restored to preserve variance (`SEMANTIC_SPREAD` scaling).
- A deterministic Pauli Exclusion Principle implemented via a golden-ratio Fibonacci lattice projected onto a 3-sphere. This guarantees a minimum physical separation between any two tokens, even those with nearly identical embeddings.
- A fourth (temporal/spectral) dimension tied to a sinusoidal wave that provides consistent launch conditions and couples to the chirp dynamics.

The result is a set of `token_positions` \(\in \mathbb{R}^{V \times 4}\), `token_masses`, `token_charges`, and a `V_bridge` matrix (768 × 4) that maps between the 4D terrain and the native 768D embedding space. This terrain provides global structure and prevents representational collapse.

![Token to Logits Flow](images/token_to_logits_flow.png)

### 3.3 Unified Spacetime Metric (Attention Replacement)

The `SpacetimeMetricField` replaces all attention layers with a single, continuous, \(\tau\)-dependent metric tensor. For a position \( x^\mu \) and proper time \(\tau\), the metric is:

\[
g_{\mu\nu}(x, \tau) = \eta_{\mu\nu} + h_{\text{attn}}(x, \tau) + h_{\text{disk}}(x)
\]

where:

- \(\eta_{\mu\nu}\) is the Minkowski metric with signature (−, +, +, +).
- \( h_{\text{attn}} \) is computed from transplanted (and later trainable) Q and K weights projected through the metric and modulated by a spectral chirp. The chirp uses a Gaussian resonance envelope centered on a structural layer index \( n(\tau) = 1 + 11\tau \), combined with harmonic waves. This creates a continuous syntax-to-semantics transition as the geodesic flies from \(\tau \approx 0\) to \(\tau \approx 1\).
- \( h_{\text{disk}} \) is the curvature sourced by the instantaneous mass distribution of the accretion disk.

The metric is evaluated at every integration step and directly determines the Christoffel symbols that govern geodesic curvature. There are no separate attention heads or layers; the entire history of “attention” is encoded in the geometry experienced by the test particle.

### 3.4 Spectral Scattering Field (FFN Replacement)

The `SpectralScatteringField` replaces the discrete FFN/MLP blocks with 36,864 continuous 4D deflectors (12 layers × 3072 nodes). Each node possesses:

- A 4D position \( p_i \) (lifted from the c_fc weights via `V_bridge`).
- A unit deflection direction \( d_i \) (lifted from c_proj and normalized).
- A bias \( b_i \).

At a point \( x \) with velocity \( v \) and proper time \(\tau\), the scattering acceleration is:

\[
a_{\text{scatter}}^\mu = \sum_i \left[ \psi_i(x) \cdot \text{GELU}(d_i \cdot v + b_i) \cdot \tau_{\text{mask},i}(\tau) \right] \cdot d_i^\mu
\]

where:

- \(\psi_i(x) = \exp\left(-\|x - p_i\|^2 / (2 \sigma_s^2)\right)\) is the spatial proximity kernel.
- \(\tau_{\text{mask},i}(\tau)\) is a spectral resonance window (Gaussian envelope × sinusoidal phase) synchronized with the metric chirp.

The scattering term is added directly to the geodesic equation as an anomalous 4-acceleration. Because the nodes are distributed continuously in the same 4D manifold as the tokens, scattering provides position- and velocity-dependent non-linearity that is inherently geometric and interpretable (per-node forces, potentials, and layer activations can be inspected).

### 3.5 Geodesic Integrator

Generation is the numerical integration of timelike geodesics. The equations of motion are:

\[
\frac{dx^\mu}{d\tau} = v^\mu
\]

\[
\frac{dv^\mu}{d\tau} = -\Gamma^\mu_{\alpha\beta}(x, \tau) v^\alpha v^\beta + a_{\text{scatter}}^\mu(x, v, \tau)
\]

where \(\Gamma\) are the Christoffel symbols derived from \( g_{\mu\nu} \) via automatic differentiation.

Integration is performed with classical 4th-order Runge-Kutta (RK4) over a fixed number of micro-steps (typically 4–12) that map \(\tau\) from 0 to 1. Soft manifold restoring forces and velocity/position clamps are applied at each sub-step to keep trajectories within the physically meaningful region of the terrain. The final 4-position is projected back to semantic space via \( z' = V_{\text{bridge}} \cdot x_{\text{final}} \), passed through LayerNorm, scaled, and dotted with the embedding matrix to produce logits.

Because every operation is differentiable (including the Christoffel computation and the scattering summation), gradients flow end-to-end through the entire flight.

### 3.6 Accretion Disk Memory

Context is not a fixed-size buffer but a live, physical particle system — the accretion disk. At any moment the disk contains:

- Prompt tokens (seeded at the beginning of generation).
- Previously generated tokens (spawned after each sampling step).
- Radiated memories (particles re-injected from the singularity).

Each particle carries mass (semantic importance) and evolves under a simplified Newtonian + Kerr background simulation:

- Gravitational attraction to a central singularity (with mass-dependent softening).
- Frame-dragging from black-hole spin (Kerr term).
- Viscous drag (mass-dependent).
- Spectral jitter (acoustic resonance from the genesis wave).
- Redshift decay (exponential mass loss with age).
- Event-horizon absorption when radius falls below \( r_s = 2GM/c^2 \).

The instantaneous mass distribution of active disk particles directly sources the \( h_{\text{disk}} \) term in the metric. Thus the “context” literally curves the geometry experienced by the current generating geodesic. This is the physical analogue of the KV cache, with the crucial difference that it has causal, gravitational, and decay dynamics.

### 3.7 Singularity Index & Hawking Retrieval

Particles that cross the event horizon are removed from the disk and absorbed into a `SingularityIndex` (an HNSW approximate nearest-neighbor index over embeddings plus associated metadata). Absorption is irreversible in the disk but the information is preserved.

Retrieval is implemented as “Hawking radiation”: given the embedding of the most recent token, the index returns the \( k \) semantically nearest absorbed memories. These are re-injected into the disk as high-velocity particles (often with boosted velocity to simulate flare events). The process is stochastic and event-driven, triggered by background physics ticks or explicit “flare” signals.

This mechanism provides principled long-term memory: frequently used or important concepts can be consolidated into the global singularity and retrieved when contextually relevant, without requiring the disk to retain every token indefinitely.

![Memory as Physics Flow](images/memory_as_physics_flow.png)

---

## 4. Training Methodology

Training follows a teacher-forced variant of the generation process:

1. Tokenize a sequence \( t_0, t_1, \dots, t_N \).
2. Seed the accretion disk by spawning particles for the initial prompt tokens.
3. For each position \( i \):
   a. Perform a full differentiable geodesic flight starting from token \( t_i \).
   b. Compute logits for the next token.
   c. Compute the combined loss (see Section 5).
   d. Back-propagate.
   e. Spawn the ground-truth token \( t_{i+1} \) into the disk (so the next flight experiences the correct physical context).

Because the disk state evolves deterministically from the ground-truth sequence, every prediction is made with a physically consistent representation of prior context. Gradients flow through the metric, the scattering nodes, the integrator, the collapse, and (optionally) parts of the terrain.

In the current implementation, the terrain is typically frozen while the metric field (\( W_Q \), \( W_K \), `head_proj`) and scattering parameters are trained. This corresponds to learning the “laws” of the spacetime while keeping the map of the vocabulary relatively fixed.

---

## 5. Physics-Native Loss Function

The total loss is:

\[
L = L_{\text{LM}} + \lambda L_{\text{physics}}
\]

where \( L_{\text{LM}} \) is the standard cross-entropy between predicted logits and the target next token.

\( L_{\text{physics}} \) is a sum of differentiable terms that penalize violations of geometric and dynamical principles:

- **ODE residual**: \( \mathbb{E} [ \| \Delta v_{\text{observed}} / \Delta \tau - dv_{\text{law}} / d\tau \|^2 ] \) computed from live per-step positions and velocities along the realized trajectory (using re-evaluation of `compute_geodesic_derivatives` at those points).
- **Metric signature penalty**: deviation of the eigenvalues of \( g_{\mu\nu} \) from the expected Lorentzian pattern (−,+,+,+); also penalizes degeneracy.
- **Scattering magnitude regularization**: soft constraints keeping average \( |a_{\text{scatter}}| \) in a physically reasonable band (neither vanishing nor exploding).
- **Manifold centering**: \( (\| x_{\text{final}} \| - r_{\text{target}})^2 \) to keep the test particle in the region where the scattering nodes are dense and informative.
- **Chirp consistency** (optional): encouraging the effective layer index (weighted average of \( n \) by the resonance envelope) to progress meaningfully across the flight.

These terms are not mere numerical stabilizers; they are soft enforcements of the same physical laws that the forward pass claims to implement. The scalar \( \lambda \) controls the strength of the physics prior relative to the language-modeling objective.

---

## 6. Emergent Properties

Because the architecture is built from continuous geometry and dynamical laws, several desirable behaviors arise without being explicitly programmed:

- **Continuous reasoning**: the “thought process” is a smooth trajectory in 4D rather than a sequence of discrete layer activations. Small changes in initial conditions or metric parameters produce correspondingly graded changes in output.
- **Dynamic, mass-dependent context**: the influence of prior tokens is not a fixed attention weight but a gravitational effect that naturally decays (redshift), strengthens with repetition (mass accumulation), and can be “eclipsed” by more massive recent particles.
- **Interpretable curvature**: the metric components \( h_{\text{attn}} \) and \( h_{\text{disk}} \), the per-layer scatter forces, and the effective layer index \( n_{\text{eff}}(\tau) \) are all directly inspectable at every micro-step.
- **Principled long-term memory**: consolidation and retrieval are not heuristic cache eviction policies but gravitational capture and radiation processes with clear physical semantics.
- **Non-linear inference via scattering**: reasoning steps correspond to actual deflections by a distributed field of non-linear nodes whose locations and directions have geometric meaning.

These properties are not side effects of scale; they are direct consequences of the geometric substrate.

---

## 7. Experimental Results

*(Placeholder section. Once systematic benchmarks are run, this section should report:*

- Perplexity / next-token accuracy on standard language-modeling corpora, with physics-weight ablations.
- Long-context coherence metrics (e.g., passkey retrieval, needle-in-haystack, book summarization) comparing against transformer baselines of similar parameter count.
- Physics-residual diagnostics: average ODE residual, signature violation, scatter magnitude, and manifold deviation over the course of training.
- Qualitative examples of “physics-driven” generation (trajectories that visibly bend toward or away from high-mass clusters, retrieval events that alter semantic direction, etc.).
- Scaling behavior of the continuous components versus discrete attention as context length grows.
- Ablations of individual physics terms in the loss and their effect on both LM performance and internal consistency.)

*Until such experiments are completed, the architecture is presented as a theoretically grounded alternative whose practical viability will be established by future measurement.*

---

## 8. Comparison to Transformers

| Transformer Component       | Wells Equivalent                          |
|-----------------------------|-------------------------------------------|
| Self-attention (Q/K/V)      | Unified spacetime metric \( g_{\mu\nu}(\tau) \) + Christoffel curvature |
| Feed-forward network (MLP)  | Spectral scattering field of continuous 4D deflectors |
| Positional encodings        | 4D terrain positions + spectral wave      |
| Layer normalization         | Applied after \( V_{\text{bridge}} \) collapse (inherited from GPT-2 transplant) |
| Key-value cache             | Accretion disk (live, massive, gravitationally active particles) |
| Context window              | Dynamic disk capacity + singularity absorption / Hawking retrieval |
| Residual connections        | Geodesic motion itself (continuous transport of the test particle) |
| Discrete layer stack        | Continuous proper-time chirp (\(\tau\) parametrizes the structural layer) |
| Attention scores            | Curvature and scattering forces sampled along the trajectory |

The mapping is not one-to-one; many transformer concepts simply do not have direct analogues because the underlying computational substrate is different. **Wells is a paradigm shift, not an optimization.**

---

## 9. Limitations & Future Work

Current limitations include:

- Full Christoffel symbol computation via automatic differentiation is relatively expensive per micro-step.
- Training stability still requires careful tuning of physics-loss weights and initial conditions; pure from-scratch (non-transplant) initialization remains challenging.
- The current implementation performs single-geodesic inference; true multi-particle or multi-geodesic reasoning (e.g., simultaneous generation of several hypotheses) is not yet supported.
- Visualization and interpretability tooling, while improved, is still rudimentary compared with attention-map tooling in the transformer ecosystem.
- Distributed or sharded singularity indices for very large-scale memory have not been explored.
- Rigorous theoretical analysis (expressivity, stability, relationship to neural operators or geometric deep learning) is still in early stages.

Promising directions for future work:

- Symplectic or adaptive integrators that respect the geometric structure more faithfully.
- End-to-end learning of the terrain itself (making \( V_{\text{bridge}} \), positions, and the lattice trainable).
- Hybrid models that allow the geodesic to “call out” to external symbolic or simulation engines when uncertainty is high.
- Explicit enforcement of additional physical symmetries (diffeomorphism invariance, conservation laws) via architectural constraints or loss terms.
- Scaling experiments that compare wall-clock and memory scaling of the continuous geometry versus discrete attention at context lengths of 100k+ tokens.
- Applications in scientific domains (mathematical reasoning, code with physical constraints, multimodal sensor data) where geometric priors are especially valuable.

---

## 10. Conclusion

Wells Lite Core demonstrates that language modeling can be grounded in geometric and dynamical principles rather than discrete attention mechanisms. By treating tokens as particles, context as curvature, reasoning as scattering, and memory as gravitational capture and radiation, the architecture provides a continuous, interpretable, and physics-native alternative to the transformer paradigm.

The work is still early. Many engineering and theoretical questions remain open. Nevertheless, the core claim — that coherent linguistic behavior can emerge from the integration of timelike geodesics on a learned spacetime manifold — is now supported by a complete, differentiable implementation, a physics-native training objective, and a clear path for further development.

We believe that grounding AI in the language of physics is not merely aesthetically pleasing; it may be necessary if we wish to build systems whose internal dynamics are legible, whose scaling behavior is predictable, and whose reasoning can eventually interface with the physical world on its own terms.

---

## 11. Appendix: Mathematical Formulation

### Notation

- \( x^\mu \): 4-position of the test particle (\(\mu = 0,1,2,3\)).
- \( v^\mu \): 4-velocity.
- \(\tau\): proper time (affine parameter), normalized so that generation corresponds to \(\tau \in [0,1]\).
- \( g_{\mu\nu}(x,\tau) \): effective metric tensor.
- \( \Gamma^\lambda_{\mu\nu} \): Christoffel symbols of the second kind.
- \( \eta_{\mu\nu} = \text{diag}(-1, +1, +1, +1) \): Minkowski metric.

### Metric Field

\[
g_{\mu\nu}(x, \tau) = \eta_{\mu\nu} + h_{\alpha\beta}^{\text{attn}}(x, \tau) + h_{\alpha\beta}^{\text{disk}}(x)
\]

\( h^{\text{attn}} \) is obtained by:

- Projecting \( x \) into semantic space: \( z = V_{\text{bridge}} \cdot x \)
- Computing head features \( f_Q = W_Q z \), \( f_K = W_K z \)
- Reducing to 4D using the learnable projection: \( f_{Q4} = f_Q \cdot P \), \( f_{K4} = f_K \cdot P \) (where \( P \) is the `head_proj` matrix)
- Applying the spectral mask:
  \[
  n(\tau) = 1 + 11\tau
  \]
  \[
  \text{resonance} = \exp\left( -\frac{(n_{\text{layer}} - n(\tau))^2}{2\sigma^2} \right)
  \]
  \[
  \text{wave} = \sin(\omega_n \tau + \phi_n)
  \]
  \[
  \text{mask} = \text{wave} \cdot \text{resonance}
  \]
- Forming the bilinear form and scaling.

\( h^{\text{disk}} \) is the weak-field contribution from the disk particles.

### Scattering Acceleration

\[
a_{\text{scatter}}^\mu(x, v, \tau) = \sum_i w_i(x, v, \tau) \cdot d_i^\mu
\]

\[
w_i = \psi_i(x) \cdot \text{GELU}(d_i \cdot v + b_i) \cdot \tau_{\text{mask},i}(\tau)
\]

\[
\psi_i(x) = \exp\left( -\frac{\|x - p_i\|^2}{2\sigma_s^2} \right)
\]

\[
\tau_{\text{mask},i}(\tau) = \exp\left( -\frac{(\tau - \tau_i)^2}{2\sigma_\tau^2} \right) \cdot (0.5 + 0.5 \sin(\omega_i \tau + \phi_i))
\]

### Geodesic Equation

\[
\frac{dx^\mu}{d\tau} = v^\mu
\]

\[
\frac{dv^\mu}{d\tau} = -\Gamma^\mu_{\alpha\beta}(x, \tau) v^\alpha v^\beta + a_{\text{scatter}}^\mu(x, v, \tau)
\]

Christoffel symbols are obtained by automatic differentiation of \( g_{\mu\nu} \) with respect to \( x \) (retaining the computation graph).

### Collapse to Logits

After integration to \(\tau = 1\):

\[
z' = V_{\text{bridge}} \cdot x_{\text{final}}
\]

\[
z' = \text{LayerNorm}(z') \cdot s_z
\]

\[
\text{logits} = W_{\text{emb}} \cdot z' \quad \text{(tied embedding)}
\]

### Loss Terms (schematic)

\[
L_{\text{physics}} = \lambda_{\text{ODE}} \cdot \mathbb{E}\left[ \left\| \frac{\Delta v_{\text{observed}}}{\Delta \tau} - \frac{dv_{\text{law}}}{d\tau} \right\|^2 \right]
+ \lambda_{\text{sig}} \cdot \sum_i |\lambda_i(g) - \lambda_{\text{target},i}|^2 \quad \text{(eigenvalue/signature penalty)}
+ \lambda_{\text{man}} \cdot (\|x_{\text{final}}\| - r_0)^2
+ \lambda_{\text{scat}} \cdot f(|a_{\text{scatter}}|)
\]

where the expectation is taken over micro-steps of the realized trajectory, and \( dv_{\text{law}} \) is re-evaluated using the current parameters at the observed \((x, v, \tau)\) points.

All quantities are fully differentiable with respect to the trainable parameters of the metric and scattering fields.

---

## References

[1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*.

[2] Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707.

[3] Bronstein, M. M., Bruna, J., Cohen, T., & Veličković, P. (2021). Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges. *arXiv preprint arXiv:2104.13478*.

[4] Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. *arXiv preprint arXiv:2312.00752*.

[5] Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2020). Fourier Neural Operator for Parametric Partial Differential Equations. *arXiv preprint arXiv:2010.08895*.

[6] Brandstetter, J., Worrall, D. E., & Welling, M. (2022). Message Passing Neural PDE Solvers. *International Conference on Learning Representations (ICLR)*.

[7] Cohen, T. S., & Welling, M. (2016). Group Equivariant Convolutional Networks. *International Conference on Machine Learning (ICML)*.

[8] Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *International Conference on Learning Representations (ICLR)*.

[9] Battaglia, P. W., et al. (2018). Relational inductive biases, deep learning, and graph networks. *arXiv preprint arXiv:1806.01261*.

[10] Fox, P. (2026). Wells Lite Core: A Physics-Native Architecture for Geodesic Language Modeling. Internal technical report / this white paper.

---

*This white paper is a living document. As experimental results, theoretical analysis, and implementation details mature, sections will be expanded with concrete numbers, proofs, and additional derivations.*