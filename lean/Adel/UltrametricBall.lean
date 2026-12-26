/-!
# Law 9: Non-Archimedean Ultrametric Strong Triangle Inequality & Zero Cross-Branch Hallucination

Formalizes:
1. Prefix-tree ultrametric valuation (`lcpLen`) and discrete ultrametric distance `uDist`.
2. **Strong Triangle Inequality**: `uDist x z ≤ max (uDist x y) (uDist y z)`.
3. **Ultrametric Ball Dichotomy**: any two balls `B(x, r)` and `B(y, s)` with `r ≤ s` are
   either strictly disjoint or `B(x, r) ⊆ B(y, s)` (no partial overlap).
4. **Full-Ball Containment Zero Cross-Branch Hallucination Theorem**:
   For any query path `q` and any memory rule `m` (with wildcard `none` or concrete digit `some d`),
   if `m` disagrees with `q` at ANY concrete prefix coordinate, then the full-ball containment
   product `P_full(q, m) = ∏_l c(q_l, m_l) = 0` identically, regardless of tree depth `D`!
-/

namespace Adel.UltrametricBall

/-- Length of the longest common prefix of two digit lists. -/
def lcpLen {α : Type} [DecidableEq α] : List α → List α → Nat
  | [], _ => 0
  | _, [] => 0
  | a :: xs, b :: ys => if a = b then 1 + lcpLen xs ys else 0

/-- Key non-Archimedean valuation inequality: `lcp(x, z) ≥ min(lcp(x, y), lcp(y, z))`. -/
theorem lcpLen_ultrametric {α : Type} [DecidableEq α] :
    ∀ (x y z : List α), min (lcpLen x y) (lcpLen y z) ≤ lcpLen x z
  | [], _, _ => by simp [lcpLen]
  | x, [], _ => by cases x <;> simp [lcpLen]
  | x, y, [] => by cases x <;> cases y <;> simp [lcpLen]
  | a :: xs, b :: ys, c :: zs => by
    simp only [lcpLen]
    by_cases hab : a = b
    · by_cases hbc : b = c
      · simp only [hab, hbc, ↓reduceIte]
        have ih := lcpLen_ultrametric xs ys zs
        omega
      · simp only [hab, hbc, ↓reduceIte]
        omega
    · simp only [hab, ↓reduceIte]
      omega

theorem lcpLen_symm {α : Type} [DecidableEq α] :
    ∀ (x y : List α), lcpLen x y = lcpLen y x
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: xs, b :: ys => by
    simp only [lcpLen]
    by_cases h : a = b
    · subst h; simp [lcpLen_symm xs ys]
    · have h' : b ≠ a := Ne.symm h
      simp [h, h']

/-- Discrete ultrametric distance on depth-`D` leaves: `D - lcpLen x y`. -/
def uDist {α : Type} [DecidableEq α] (D : Nat) (x y : List α) : Nat :=
  D - lcpLen x y

/-- Law 9 (Strong Triangle Inequality): `uDist D x z ≤ max (uDist D x y) (uDist D y z)`. -/
theorem uDist_strong_triangle {α : Type} [DecidableEq α] (D : Nat) (x y z : List α) :
    uDist D x z ≤ max (uDist D x y) (uDist D y z) := by
  unfold uDist
  have h := lcpLen_ultrametric x y z
  omega

/-- Closed ultrametric ball `B(center, r) = { z | uDist D center z ≤ r }`. -/
def inBall {α : Type} [DecidableEq α] (D : Nat) (center : List α) (r : Nat) (z : List α) : Prop :=
  uDist D center z ≤ r

/-- Law 9 (Ultrametric Ball Dichotomy): If `r ≤ s` and `B(x, r) ∩ B(y, s)` is nonempty,
    then `B(x, r) ⊆ B(y, s)` (no partial overlap is possible in a non-Archimedean space!). -/
theorem ball_disjoint_or_nested {α : Type} [DecidableEq α]
    (D r s : Nat) (x y w : List α) (hrs : r ≤ s)
    (hwx : inBall D x r w) (hwy : inBall D y s w) :
    ∀ z, inBall D x r z → inBall D y s z := by
  intro z hzx
  unfold inBall at *
  have h1 : uDist D y x ≤ max (uDist D y w) (uDist D w x) := uDist_strong_triangle D y w x
  have hwx' : uDist D w x = uDist D x w := by unfold uDist; rw [lcpLen_symm]
  rw [hwx'] at h1
  have h2 : uDist D y z ≤ max (uDist D y x) (uDist D x z) := uDist_strong_triangle D y x z
  omega

/-- Learned 4-byte p-adic compatibility indicator:
    wildcard (`none`) matches any query digit (`1`); concrete digit `some d` matches iff `q = d`. -/
def compat (q : Nat) : Option Nat → Nat
  | none   => 1
  | some m => if q = m then 1 else 0

/-- Full-ball containment product `P_full(q, m) = ∏_l compat(q_l, m_l)`. -/
def fullBallProd : List Nat → List (Option Nat) → Nat
  | [], _ => 1
  | _, [] => 1
  | q :: qs, m :: ms => compat q m * fullBallProd qs ms

/-- Law 9 (Zero Cross-Branch Hallucination Theorem):
    If a sibling-trap rule `m` disagrees with query `q` at ANY concrete prefix position `l`
    (regardless of total tree depth `D`), then `P_full(q, m) = 0` identically! -/
theorem fullBallProd_zero_on_mismatch :
    ∀ (qs : List Nat) (ms : List (Option Nat)) (l : Nat) (q_l m_l : Nat),
      qs[l]? = some q_l →
      ms[l]? = some (some m_l) →
      q_l ≠ m_l →
      fullBallProd qs ms = 0
  | [], _, l, _, _, hq, _, _ => by simp at hq
  | _, [], l, _, _, _, hm, _ => by simp at hm
  | q :: qs, m :: ms, 0, q_l, m_l, hq, hm, hne => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hq hm
    subst hq; subst hm
    simp [fullBallProd, compat, hne]
  | q :: qs, m :: ms, l + 1, q_l, m_l, hq, hm, hne => by
    simp only [List.getElem?_cons_succ] at hq hm
    have ih := fullBallProd_zero_on_mismatch qs ms l q_l m_l hq hm hne
    simp [fullBallProd, ih]

/-- Conversely, any true ancestor rule (every concrete coordinate matches `q`) has `P_full = 1`. -/
theorem fullBallProd_one_on_ancestor :
    ∀ (qs : List Nat) (ms : List (Option Nat)),
      (∀ (l : Nat) (q_l m_l : Nat), qs[l]? = some q_l → ms[l]? = some (some m_l) → q_l = m_l) →
      fullBallProd qs ms = 1
  | [], _, _ => rfl
  | _ :: _, [], _ => rfl
  | q :: qs, m :: ms, hall => by
    have hhead : compat q m = 1 := by
      cases m with
      | none => rfl
      | some d =>
        have hEq := hall 0 q d rfl rfl
        simp [compat, hEq]
    have htail : fullBallProd qs ms = 1 := by
      apply fullBallProd_one_on_ancestor
      intro l q_l m_l hq hm
      exact hall (l + 1) q_l m_l hq hm
    simp [fullBallProd, hhead, htail]

end Adel.UltrametricBall
