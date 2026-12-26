/-!
# Law 12 (Part B): Scale-Invariant `L₁` Geodesic Holonomy Total Variation Lower Bound

Formalizes why `Flat-L1-Holonomy-Weyl` generalizes zero-shot from `N = 8` to `N = 64` graphs
without signal dilution:

For ANY metric space `(X, d)` and ANY cycle of arbitrary length `N` equipped with isometric
parallel-transport operators `U_0, U_1, ..., U_{N-1}` (satisfying `d(U_i x, U_i y) = d(x, y)`),
the `L₁` holonomy total variation along the cycle satisfies:

    ∑_{i=0}^{N-1} d(U_i ψ_i, ψ_{i+1})  ≥  d(H_C ψ_0, ψ_0)

where `H_C = U_{N-1} ∘ ⋯ ∘ U_0` is the cycle holonomy and `ψ_N = ψ_0`.
Crucially, the lower bound `d(H_C ψ_0, ψ_0)` is **STRICTLY INDEPENDENT of cycle length `N`**!
-/

namespace Adel.HolonomyTV

/-- A discrete metric structure on `X` taking nonnegative values in `Nat`
    (equivalently scaled fixed-point / geodesic arc length). -/
structure MetricSpaceNat (X : Type) where
  dist : X → X → Nat
  dist_self : ∀ x, dist x x = 0
  dist_symm : ∀ x y, dist x y = dist y x
  dist_triangle : ∀ x y z, dist x z ≤ dist x y + dist y z

/-- An isometry of `(X, M)` preserving pairwise distances exactly. -/
structure Isometry {X : Type} (M : MetricSpaceNat X) where
  fn : X → X
  preserves : ∀ x y, M.dist (fn x) (fn y) = M.dist x y

/-- Composition of parallel-transport isometries along a list of edges `[U_0, ..., U_{k-1}]`:
    applies `U_0` first, then `U_1`, ..., then `U_{k-1}` (`U_{k-1} ∘ ⋯ ∘ U_0`). -/
def holonomy {X : Type} {M : MetricSpaceNat X} : List (Isometry M) → X → X
  | [], x => x
  | U :: rest, x => holonomy rest (U.fn x)

/-- Parallel transport along any path of isometries is itself an isometry! -/
theorem holonomy_preserves {X : Type} {M : MetricSpaceNat X} :
    ∀ (Us : List (Isometry M)) (x y : X),
      M.dist (holonomy Us x) (holonomy Us y) = M.dist x y
  | [], _, _ => rfl
  | U :: rest, x, y => by
    simp only [holonomy]
    rw [holonomy_preserves rest (U.fn x) (U.fn y), U.preserves x y]

/-- `L₁` geodesic holonomy total variation along an open chain of edges
    `[(U_0, ψ_1), (U_1, ψ_2), ..., (U_{N-1}, ψ_N)]` starting at `ψ_0`. -/
def chainTV {X : Type} (M : MetricSpaceNat X) :
    X → List (Isometry M × X) → Nat
  | _, [] => 0
  | ψ_cur, (U, ψ_next) :: rest =>
      M.dist (U.fn ψ_cur) ψ_next + chainTV M ψ_next rest

/-- Endpoints of a chain: returns the final vertex state `ψ_N`. -/
def chainEnd {X : Type} {M : MetricSpaceNat X} :
    X → List (Isometry M × X) → X
  | ψ_cur, [] => ψ_cur
  | _, (_, ψ_next) :: rest => chainEnd ψ_next rest

/-- Core Inductive Lemma (Scale-Invariant `L₁` Parallel-Transport Triangle Inequality):
    Along ANY chain of arbitrary length `N`, the `L₁` total variation bounds the geodesic
    distance between the parallel-transported start state `H(ψ_0)` and the end state `ψ_N`! -/
theorem chainTV_ge_holonomy_dist {X : Type} (M : MetricSpaceNat X) :
    ∀ (ψ0 : X) (edges : List (Isometry M × X)),
      M.dist (holonomy (edges.map Prod.fst) ψ0) (chainEnd ψ0 edges) ≤ chainTV M ψ0 edges
  | ψ0, [] => by
    simp [holonomy, chainEnd, chainTV, M.dist_self]
  | ψ0, (U, ψ1) :: rest => by
    simp only [List.map_cons, holonomy, chainEnd, chainTV]
    have ih := chainTV_ge_holonomy_dist M ψ1 rest
    have htri := M.dist_triangle
      (holonomy (rest.map Prod.fst) (U.fn ψ0))
      (holonomy (rest.map Prod.fst) ψ1)
      (chainEnd ψ1 rest)
    have hiso := holonomy_preserves (rest.map Prod.fst) (U.fn ψ0) ψ1
    rw [hiso] at htri
    omega

/-- **Law 12 Main Theorem (Scale-Invariant `L₁` Cycle Holonomy Lower Bound)**:
    For ANY closed cycle (`chainEnd ψ0 edges = ψ0`) of ANY length `N`,
    `chainTV M ψ0 edges ≥ M.dist (holonomy Us ψ0) ψ0`, strictly independent of `N`! -/
theorem cycle_holonomy_l1_lower_bound {X : Type} (M : MetricSpaceNat X)
    (ψ0 : X) (edges : List (Isometry M × X))
    (hclosed : chainEnd ψ0 edges = ψ0) :
    M.dist (holonomy (edges.map Prod.fst) ψ0) ψ0 ≤ chainTV M ψ0 edges := by
  have h := chainTV_ge_holonomy_dist M ψ0 edges
  rwa [hclosed] at h

/-- **Law 17 (Exact Flat-Gauge Zero Max-Chord Theorem for Spanning-Tree Transport)**:
    If a gauge connection `U` on any graph of arbitrary size `N` is globally flat (pure gauge:
    there exists a vertex gauge `g : V → X` with `U(u, v) (g u) = g v` on every edge), then
    evaluating edge discrepancies on `g` yields EXACTLY `0` on EVERY chord edge — hence the
    `L_∞` max-chord Wilson defect is strictly `0`, completely independent of graph size `N`! -/
def maxChordDefect {V X : Type} (M : MetricSpaceNat X) (ψ : V → X) :
    List (V × V × Isometry M) → Nat
  | [] => 0
  | (u, v, U) :: rest => max (M.dist (U.fn (ψ u)) (ψ v)) (maxChordDefect M ψ rest)

theorem flat_gauge_zero_max_chord {V X : Type} (M : MetricSpaceNat X)
    (g : V → X) :
    ∀ (chords : List (V × V × Isometry M)),
      (∀ e ∈ chords, e.2.2.fn (g e.1) = g e.2.1) →
      maxChordDefect M g chords = 0
  | [], _ => rfl
  | (u, v, U) :: rest, hflat => by
    have hhead : U.fn (g u) = g v := hflat (u, v, U) (List.mem_cons_self ..)
    have htail : ∀ e ∈ rest, e.2.2.fn (g e.1) = g e.2.1 :=
      fun e he => hflat e (List.mem_cons_of_mem _ he)
    simp [maxChordDefect, hhead, M.dist_self, flat_gauge_zero_max_chord M g rest htail]

end Adel.HolonomyTV
