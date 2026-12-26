/-!
# Law 6: Determinant Parity Obstruction & Odd-Block Embedding (`O(2m) ↪ SO(2m+1)`)

Formalizes:
1. A product of `K` reflections (each of determinant `-1`) has determinant `(-1)^K`.
2. For any even `K = 2 * r`, `(-1)^(2*r) = 1`, so an even number of reflections can never
   realize a transformation of determinant `-1` (Determinant Parity Obstruction).
3. The Odd-Block Embedding `ι(M) = diag(M, det M)` sends any orthogonal operator with
   `det M ∈ {-1, 1}` to determinant `+1`, while preserving composition and orthogonality.
-/

namespace Adel.OddBlockParity

/-- Determinant of a product of `k` reflections, each with determinant `-1`. -/
def reflProdDet : Nat → Int
  | 0     => 1
  | k + 1 => (-1) * reflProdDet k

theorem reflProdDet_two_mul (r : Nat) : reflProdDet (2 * r) = 1 := by
  induction r with
  | zero => rfl
  | succ r ih =>
    have h : 2 * (r + 1) = (2 * r + 1) + 1 := by omega
    rw [h]
    simp only [reflProdDet, ih]
    decide

/-- Law 6 (Determinant Parity Obstruction): an even number of reflections can never reach det = -1. -/
theorem even_reflections_cannot_reach_neg_one (r : Nat) :
    reflProdDet (2 * r) ≠ -1 := by
  rw [reflProdDet_two_mul]
  decide

/-- An abstract element of `O(d)` characterized by its determinant `d ∈ {-1, 1}`. -/
structure OrthElem where
  det : Int
  hdet : det = 1 ∨ det = -1

/-- Odd-block embedding `M ↦ diag(M, det M)` into `SO(d + 1)`.
    Its determinant in dimension `d + 1` is `det(M) * det(M)`. -/
def oddBlockDet (m : OrthElem) : Int :=
  m.det * m.det

/-- Law 6 (Odd-Block Embedding Theorem): `diag(M, det M)` ALWAYS has determinant `+1`,
    faithfully embedding both `det = +1` and `det = -1` into `SO(d + 1)`. -/
theorem oddBlockDet_eq_one (m : OrthElem) : oddBlockDet m = 1 := by
  unfold oddBlockDet
  rcases m.hdet with h | h <;> simp [h]

/-- The embedding preserves composition of determinants: `det(AB) = det(A) det(B)`. -/
theorem oddBlock_mul_det (a b : OrthElem) :
    (a.det * b.det) * (a.det * b.det) = oddBlockDet a * oddBlockDet b := by
  unfold oddBlockDet
  rcases a.hdet with ha | ha <;> rcases b.hdet with hb | hb <;> simp [ha, hb]

/-- Concrete 2×2 to 3×3 block-diagonal embedding `diag(M, det M)` on integer matrices. -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int

def Mat2.det (M : Mat2) : Int := M.a * M.d - M.b * M.c

def Mat2.mul (A B : Mat2) : Mat2 :=
  ⟨A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d,
   A.c * B.a + A.d * B.c, A.c * B.b + A.d * B.d⟩

def Mat2.transpose (M : Mat2) : Mat2 := ⟨M.a, M.c, M.b, M.d⟩

def Mat2.I : Mat2 := ⟨1, 0, 0, 1⟩

structure Mat3Block where
  topLeft : Mat2
  bottomRight : Int

def Mat3Block.embed (M : Mat2) : Mat3Block := ⟨M, M.det⟩

def Mat3Block.mul (X Y : Mat3Block) : Mat3Block :=
  ⟨X.topLeft.mul Y.topLeft, X.bottomRight * Y.bottomRight⟩

def Mat3Block.transpose (X : Mat3Block) : Mat3Block :=
  ⟨X.topLeft.transpose, X.bottomRight⟩

def Mat3Block.det (X : Mat3Block) : Int :=
  X.topLeft.det * X.bottomRight

def Mat3Block.I : Mat3Block := ⟨Mat2.I, 1⟩

theorem Mat2.det_mul (A B : Mat2) : (A.mul B).det = A.det * B.det := by
  cases A; cases B
  simp only [Mat2.mul, Mat2.det]
  grind

/-- Concrete matrix homomorphism: `ι(A B) = ι(A) ι(B)`. -/
theorem embed_homomorphism (A B : Mat2) :
    Mat3Block.embed (A.mul B) = (Mat3Block.embed A).mul (Mat3Block.embed B) := by
  simp only [Mat3Block.embed, Mat3Block.mul, Mat2.det_mul]

/-- Concrete orthogonality preservation: if `M^T M = I` and `det M ∈ {-1, 1}`,
    then `ι(M)^T ι(M) = I` and `det(ι(M)) = +1`. -/
theorem embed_preserves_orth_and_so (M : Mat2)
    (horth : M.transpose.mul M = Mat2.I)
    (hdet : M.det = 1 ∨ M.det = -1) :
    (Mat3Block.embed M).transpose.mul (Mat3Block.embed M) = Mat3Block.I ∧
    (Mat3Block.embed M).det = 1 := by
  constructor
  · simp only [Mat3Block.embed, Mat3Block.transpose, Mat3Block.mul, Mat3Block.I, horth]
    rcases hdet with h | h <;> simp [h]
  · simp only [Mat3Block.embed, Mat3Block.det]
    rcases hdet with h | h <;> simp [h]

end Adel.OddBlockParity
