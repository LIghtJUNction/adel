/-
  Adel Law 36: Exact Non-Negative Cone KKT Fisher-Rao Gram
               x Depth-Invariant `mup6` Sublayer Functional Partition
               x Modular Polar Operator-Norm (`Adel-ConeModularFisher`)
  Pure Lean 4 (no Mathlib, 0 sorry). All inequalities are exact cleared-denominator
  integer identities/bounds.
-/

namespace Adel.ConeModularFisher

/-- Theorem 1 (Anti-Cancellation Energy Lower Bound on the Non-Negative Cone):
    When basis step sizes satisfy eta1, eta2 >= 0 and the cross Fisher-Rao Gram term
    satisfies c12 >= 0, the quadratic KL energy is lower-bounded by the sum of diagonal
    energies: eta1^2 * c11 + 2 * eta1 * eta2 * c12 + eta2^2 * c22 >= eta1^2 * c11 + eta2^2 * c22.
    This algebraically eliminates the signed collinear cancellation blow-up of unconstrained Gram solves. -/
theorem cone_anti_cancellation_lower_bound (eta1 eta2 c11 c12 c22 : Int)
    (he1 : 0 <= eta1) (he2 : 0 <= eta2) (hc12 : 0 <= c12) :
    eta1 * eta1 * c11 + 2 * eta1 * eta2 * c12 + eta2 * eta2 * c22 >=
      eta1 * eta1 * c11 + eta2 * eta2 * c22 := by
  have h12 : 0 <= eta1 * eta2 := Int.mul_nonneg he1 he2
  have hcross : 0 <= eta1 * eta2 * c12 := Int.mul_nonneg h12 hc12
  grind

/-- Theorem 2 (Exact Non-Negative Cone KKT Strictly Dominates Naive Clipped Unconstrained Solve):
    For a 2x2 SPD Gram matrix (c11 > 0, c22 > 0, c12 > 0, D = c11*c22 - c12^2 > 0) with
    b1 > 0, b2 < 0 (so the unconstrained coordinate 2 is negative and clipped to 0),
    the naive clipped step eta1_clip = (c22*b1 - c12*b2)/D has strictly worse quadratic
    objective than the exact cone KKT step eta1_kkt = b1/c11:
    cleared-denominator gap = c12^2 * (c12*b1 - c11*b2)^2 > 0. -/
theorem cone_kkt_strictly_dominates_naive_clip (c11 c12 c22 b1 b2 : Int)
    (hc11 : c11 > 0) (hc12 : c12 > 0) (hb1 : b1 > 0) (hb2 : b2 < 0) :
    let D := c11 * c22 - c12 * c12
    let e_clip := c22 * b1 - c12 * b2
    c11 * (c11 * e_clip * e_clip - 2 * b1 * D * e_clip) + b1 * b1 * D * D > 0 := by
  intro D e_clip
  have hid :
      c11 * (c11 * e_clip * e_clip - 2 * b1 * D * e_clip) + b1 * b1 * D * D =
      (c12 * (c12 * b1 - c11 * b2)) * (c12 * (c12 * b1 - c11 * b2)) := by
    dsimp [D, e_clip]
    grind
  have hterm1 : c12 * b1 > 0 := Int.mul_pos hc12 hb1
  have hterm2 : c11 * (-b2) > 0 := Int.mul_pos hc11 (by omega)
  have hinner : c12 * b1 - c11 * b2 > 0 := by grind
  have hprod : c12 * (c12 * b1 - c11 * b2) > 0 := Int.mul_pos hc12 hinner
  have hsq : (c12 * (c12 * b1 - c11 * b2)) * (c12 * (c12 * b1 - c11 * b2)) > 0 :=
    Int.mul_pos hprod hprod
  omega

/-- Theorem 3 (Exact Non-Negative Cone KKT Global Optimality on Boundary Active Set):
    For any SPD 2x2 Gram (c11 > 0, D = c11*c22 - c12^2 >= 0) with dual feasibility
    c12 * b1 >= c11 * b2, the boundary KKT point (b1/c11, 0) globally minimizes
    Phi(e1, e2) = (1/2)*(c11*e1^2 + 2*c12*e1*e2 + c22*e2^2) - (b1*e1 + b2*e2)
    over the entire non-negative orthant e1, e2 >= 0. -/
theorem cone_kkt_active_set_optimality (c11 c12 c22 b1 b2 e1 e2 : Int)
    (_hc11 : c11 > 0) (hdet : c11 * c22 - c12 * c12 >= 0)
    (hdual : c12 * b1 >= c11 * b2) (he2 : 0 <= e2) :
    c11 * (c11 * e1 * e1 + 2 * c12 * e1 * e2 + c22 * e2 * e2 - 2 * b1 * e1 - 2 * b2 * e2)
      + b1 * b1 >= 0 := by
  have hid :
      c11 * (c11 * e1 * e1 + 2 * c12 * e1 * e2 + c22 * e2 * e2 - 2 * b1 * e1 - 2 * b2 * e2)
        + b1 * b1 =
      (c11 * e1 + c12 * e2 - b1) * (c11 * e1 + c12 * e2 - b1)
        + (c11 * c22 - c12 * c12) * (e2 * e2)
        + 2 * ((c12 * b1 - c11 * b2) * e2) := by
    grind
  have h1 : (c11 * e1 + c12 * e2 - b1) * (c11 * e1 + c12 * e2 - b1) >= 0 := by
    by_cases h : c11 * e1 + c12 * e2 - b1 >= 0
    · exact Int.mul_nonneg h h
    · have hn : -(c11 * e1 + c12 * e2 - b1) >= 0 := by omega
      have hp : (-(c11 * e1 + c12 * e2 - b1)) * (-(c11 * e1 + c12 * e2 - b1)) >= 0 :=
        Int.mul_nonneg hn hn
      grind
  have he2sq : e2 * e2 >= 0 := Int.mul_nonneg he2 he2
  have h2 : (c11 * c22 - c12 * c12) * (e2 * e2) >= 0 := Int.mul_nonneg hdet he2sq
  have h3 : (c12 * b1 - c11 * b2) * e2 >= 0 := Int.mul_nonneg (by omega) he2
  omega

/-- Theorem 4 (Projected Coordinate Descent Monotone Decrease — Positive Branch):
    For 1D quadratic f(x) = (1/2)*c*x^2 - r*x with c > 0 and r >= 0,
    updating to x+ = r/c achieves f(x+) <= f(x) for every x (exact square residual). -/
theorem cone_pcd_monotone_pos (c r x : Int) :
    c * (c * x * x - 2 * r * x) + r * r >= 0 := by
  have hid : c * (c * x * x - 2 * r * x) + r * r = (c * x - r) * (c * x - r) := by grind
  by_cases h : c * x - r >= 0
  · have hp := Int.mul_nonneg h h; omega
  · have hn : -(c * x - r) >= 0 := by omega
    have hp := Int.mul_nonneg hn hn; grind

/-- Theorem 5 (Projected Coordinate Descent Monotone Decrease — Zero-Clamped Branch):
    For 1D quadratic f(x) = (1/2)*c*x^2 - r*x with c > 0 and r <= 0,
    clamping to x+ = 0 achieves f(0) <= f(x) for every x >= 0. -/
theorem cone_pcd_monotone_zero (c r x : Int) (hc : c > 0) (hr : r <= 0) (hx : 0 <= x) :
    c * x * x - 2 * r * x >= 0 := by
  have h1 : x * x >= 0 := Int.mul_nonneg hx hx
  have h2 : c * (x * x) >= 0 := Int.mul_nonneg (by omega) h1
  have h3 : (-r) * x >= 0 := Int.mul_nonneg (by omega) hx
  grind

/-- Theorem 6 (`mup6` Sublayer Refinement Strictly Dominates `mup4` Coarse Grouping):
    Splitting a hidden block into two curvature-distinct sublayers (c1, b1) and (c2, b2)
    with c1, c2 > 0 yields optimal quadratic gain strictly exceeding a shared scalar step
    whenever b1 * c2 != b2 * c1 (exact Cauchy-Schwarz square gap). -/
theorem mup6_refinement_dominates_mup4 (c1 c2 b1 b2 : Int)
    (_hc1 : c1 > 0) (_hc2 : c2 > 0) (hne : b1 * c2 ≠ b2 * c1) :
    (b1 * b1 * c2 + b2 * b2 * c1) * (c1 + c2) > (b1 + b2) * (b1 + b2) * c1 * c2 := by
  have hid :
      (b1 * b1 * c2 + b2 * b2 * c1) * (c1 + c2) - (b1 + b2) * (b1 + b2) * c1 * c2 =
      (b1 * c2 - b2 * c1) * (b1 * c2 - b2 * c1) := by
    grind
  by_cases h : b1 * c2 - b2 * c1 > 0
  · have hp := Int.mul_pos h h; omega
  · have hn : -(b1 * c2 - b2 * c1) > 0 := by omega
    have hp := Int.mul_pos hn hn; grind

/-- Theorem 7 (KL Trust-Region Ray-Scaling Preserves Non-Negative Cone & Cross-Group Ratio):
    Scaling any cone vector (eta1, eta2) >= 0 by a positive ray factor alpha > 0
    stays in the non-negative cone, preserves exact inter-group ratios, and scales
    KL energy quadratically by alpha^2. -/
theorem kl_ray_scaling_preserves_cone_and_ratio (eta1 eta2 alpha c11 c12 c22 : Int)
    (he1 : 0 <= eta1) (he2 : 0 <= eta2) (ha : 0 < alpha) :
    0 <= alpha * eta1 ∧
    0 <= alpha * eta2 ∧
    (alpha * eta1) * eta2 = eta1 * (alpha * eta2) ∧
    (alpha * eta1) * (alpha * eta1) * c11
      + 2 * (alpha * eta1) * (alpha * eta2) * c12
      + (alpha * eta2) * (alpha * eta2) * c22 =
    alpha * alpha * (eta1 * eta1 * c11 + 2 * eta1 * eta2 * c12 + eta2 * eta2 * c22) := by
  refine ⟨Int.mul_nonneg (by omega) he1, Int.mul_nonneg (by omega) he2, ?_, ?_⟩
  · grind
  · grind

end Adel.ConeModularFisher
