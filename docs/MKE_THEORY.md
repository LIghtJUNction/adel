# Model Knowledge Extraction (MKE): Layer-Wise Cross-Architecture Distillation into Linear-Time RNNs

> **Formalized Algebra & Error Bounds**: [`lean/Adel/ModelKnowledgeExtraction.lean`](../lean/Adel/ModelKnowledgeExtraction.lean) (Lean `v4.37.1`, `0 sorry`, `0` custom axioms)

---

## 1. Problem Statement & Prior Art Positioning

When distilling a pretrained Transformer $f_\theta$ into a smaller or structurally different recurrent model $g_\phi$ (e.g., Softmax Attention $\to$ matrix-state linear RNN `Adel-DH`, with different width $D_f \ne D_g$ or depth $L_f \ne L_g$), direct weight copying does not apply and pure black-box logit KD (Hinton et al.) discards intermediate representation geometry.

MKE organizes cross-architecture distillation into a three-stage engineering pipeline combining well-known ideas from representation distillation (Gram/CKA alignment, e.g. Kornblith et al., 2019), closed-form linear projection/ridge initialization, and parallel layer-wise hidden-state matching:

$$\mathcal{K}(f) = \Big\{ \underbrace{K_f^{(m)} = H_f^{(m)} (H_f^{(m)})^\top}_{\text{Gram Similarity Matrix}},\;\; \underbrace{\mathcal{T}_f^{(m)} : h^{(m-1)} \mapsto h^{(m)}}_{\text{Per-Layer Transition}},\;\; \underbrace{p_f(\cdot \mid x)}_{\text{Output Logit Distribution}} \Big\}_{m=1}^M$$

Given a cross-dimension projection/retraction pair $(P_m, R_m)$ satisfying $R_m \circ P_m = \mathrm{id}$ (e.g., truncated SVD basis on a probe set $\mathcal{D}_p$):

1. **Stage I — Subspace Extraction**: Run a small unlabeled probe set $\mathcal{D}_p$ through the frozen teacher $f$ to obtain centered hidden-state SVD subspaces $U_f^{(m)}$ and per-layer deltas.
2. **Stage II — Closed-Form Linear Transfer + Parallel Layer-Wise Mixer Alignment**:
   - Embeddings, linear projections, and FFN readout weights are initialized analytically via $W_g^* = P_{\text{out}} W_f R_{\text{in}}$ (or empirical ridge regression $P_{\text{out}} Y X^\top P_{\text{in}}^\top (P_{\text{in}} X X^\top P_{\text{in}}^\top + \lambda I)^{-1}$).
   - Sequence-mixing layers (Attention $\to$ `Adel-DH`, i.e., Gated DeltaNet with $\beta \in (0, 2)$) are trained **independently in parallel** against the frozen teacher trajectories to minimize single-layer regression error $\varepsilon_m = \mathbb{E}\|G_m(P_{m-1} h) - P_m F_m(h)\|$.
3. **Stage III — End-to-End Logit + Gram Polishing**: Jointly optimize $D_{\text{KL}}(p_f \| p_g) + \sum_m \lambda_m \|K_g^{(m)} - K_f^{(m)}\|_F^2$.

---

## 2. Formalized Algebraic & Error-Propagation Properties (Lean 4)

> **Scope Note**: The Lean 4 theorems below verify the exact algebraic identities, Lipschitz error-accumulation bounds, and spectral contraction inequalities of the mathematical objects. They do **not** prove empirical generalization, sample efficiency, or parity with Softmax Attention on open-domain NLP benchmarks.

### Property 1: Orthogonal & Isometric Invariance of Gram Matrices (`gram_gauge_invariant`)
For any inner-product-preserving linear isometry $Q$ (including orthogonal rotations $O(D_f)$ and isometric embeddings $\mathbb{R}^{D_f} \hookrightarrow \mathbb{R}^{D_g}$):

$$K_{Q \circ H}(i, j) = \langle Q H_i, Q H_j \rangle = \langle H_i, H_j \rangle = K_H(i, j)$$

### Property 2: Closed-Form Left-Inverse Commutation & Composition (`operator_bridge_exact_commute`, `extractOperator_comp`)
For left-inverse bridges $(P_{\text{in}}, R_{\text{in}})$ and $(P_{\text{out}}, R_{\text{out}})$ with $R(P(x)) = x$, the induced linear map $W_g^* := P_{\text{out}} \circ W_f \circ R_{\text{in}}$ satisfies:

$$W_g^*(P_{\text{in}} x) = P_{\text{out}}(W_f x), \qquad (W_2)^* \circ (W_1)^* = (W_2 \circ W_1)^*$$

### Property 3: Standard Layer-to-Global Lipschitz Error Bound (`mke_global_error_bound`, `mke_contractive_linear_bound`, `mke_zero_error_exact`)
If each target layer $G_m$ is $L_m$-Lipschitz and has per-layer approximation error $d(G_m(h), F_m(h)) \le \varepsilon_m$, then by triangle inequality and induction:

$$d\big(g(x), f(x)\big) \;\le\; \sum_{m=1}^{M} \varepsilon_m \prod_{j=m+1}^{M} L_j$$

When every layer is non-expansive ($L_j \le 1$), error accumulates linearly rather than exponentially: $d(g(x), f(x)) \le \sum_{m=1}^M \varepsilon_m$.

### Property 4: Contraction of Generalized Householder / Gated DeltaNet Transitions (`generalized_householder_energy_identity`, `generalized_householder_contraction`, `generalized_householder_isometry_at_two`)
For the Gated DeltaNet transition $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ (Yang et al., 2024; with $\beta_t \in [0, 2]$ enabling negative eigenvalues for state tracking per Grazzi et al., ICLR 2025), the operator $y = (qN)x - (ps)k$ with $N = \|k\|^2, s = \langle k, x \rangle, \beta = p/q \in [0, 2]$ satisfies:

$$\|y\|^2 = (qN)^2 \|x\|^2 - N \cdot p(2q - p) \cdot s^2 \;\le\; (qN)^2 \|x\|^2$$

with equality (exact orthogonal reflection) at $\beta = 2$. Multiplying by $\alpha_t \in (0, 1)$ ensures the homogeneous state-transition spectral norm is bounded by $\alpha_t < 1$.

---

## 3. Lean 4 Verification Summary

```text
Toolchain : leanprover/lean4:v4.37.1 (zero external dependencies)
Build     : lake build
Sorry     : 0
Axioms    : Standard Lean core only ([propext, Classical.choice, Quot.sound];
            gram_gauge_invariant uses zero axioms)
```
