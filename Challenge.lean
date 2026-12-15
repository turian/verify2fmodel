import Std

-- Frozen without importing the scanner. Five signed PCM16 magnitudes
-- fit in 163840 counts, including five copies of the signed minimum.
namespace FirstSlice.PcmBounds

def fiveMagnitudeSum (a b c d e : Int) : Nat :=
  a.natAbs + b.natAbs + c.natAbs + d.natAbs + e.natAbs

theorem fiveMagnitudeSum_le (a b c d e : Int)
    (ha : -32768 ≤ a ∧ a ≤ 32767) (hb : -32768 ≤ b ∧ b ≤ 32767)
    (hc : -32768 ≤ c ∧ c ≤ 32767) (hd : -32768 ≤ d ∧ d ≤ 32767)
    (he : -32768 ≤ e ∧ e ≤ 32767) :
    fiveMagnitudeSum a b c d e ≤ 163840 := by
  have bound (x : Int) (h : -32768 ≤ x ∧ x ≤ 32767) : x.natAbs ≤ 32768 := by
    cases x <;> simp_all [Int.natAbs] <;> omega
  unfold fiveMagnitudeSum
  have := bound a ha
  have := bound b hb
  have := bound c hc
  have := bound d hd
  have := bound e he
  omega

end FirstSlice.PcmBounds

-- We specify the upper endpoint on a shared prefix [0, n) of two aligned
-- PCM16 channels. A complete window ends at e and starts at e - 4.
namespace FirstSlice.Historical

abbrev Channel := Nat → Int16

def mass (x : Channel) (i : Nat) : Nat :=
  (x i).toInt.natAbs + (x (i + 1)).toInt.natAbs + (x (i + 2)).toInt.natAbs +
    (x (i + 3)).toInt.natAbs + (x (i + 4)).toInt.natAbs

def Eligible (l r : Channel) (n e : Nat) : Prop :=
  4 ≤ e ∧ e < n ∧ (200 < mass l (e - 4) ∨ 200 < mass r (e - 4))

def Correct (l r : Channel) (n : Nat) (result : Option Nat) : Prop :=
  match result with
  | none => ∀ e, ¬ Eligible l r n e
  | some u => Eligible l r n u ∧ ∀ e, Eligible l r n e → e ≤ u

-- We freeze the scan as well. Its cursor counts from the last sample.
def hit (l r : Channel) (i : Nat) : Bool :=
  decide (200 < mass l i ∨ 200 < mass r i)

def rev (n : Nat) (x : Channel) : Channel := fun j => x (n - 1 - j)

def scan (l r : Channel) (n : Nat) : Nat → Nat → Option Nat
  | _, 0 => none
  | d, k + 1 =>
    if hit (rev n l) (rev n r) d then some (n - 1 - d)
    else scan l r n (d + 1) k

def upper (l r : Channel) (n : Nat) : Option Nat := scan l r n 0 (n - 4)

-- Every returned end is eligible. Every eligible end still in range
-- forces the scan to return an end at least as large.
private theorem covers (l r : Channel) (n d k : Nat) (span : d + k + 4 = n) :
    (∀ u, scan l r n d k = some u → Eligible l r n u) ∧
    (∀ e, Eligible l r n e → e < n - d → ∃ u, scan l r n d k = some u ∧ e ≤ u) := by
  induction k generalizing d with
  | zero =>
    constructor
    · intro u found
      simp [scan] at found
    · rintro e ⟨lo, _, _⟩ lt
      omega
  | succ k ih =>
    have reflect (x : Channel) : mass (rev n x) d = mass x k := by
      unfold mass rev
      rw [show n - 1 - d = k + 4 by omega,
          show n - 1 - (d + 1) = k + 3 by omega,
          show n - 1 - (d + 2) = k + 2 by omega,
          show n - 1 - (d + 3) = k + 1 by omega,
          show n - 1 - (d + 4) = k by omega]
      ac_rfl
    have cursor : hit (rev n l) (rev n r) d = true ↔ Eligible l r n (n - 1 - d) := by
      simp only [hit, decide_eq_true_eq, reflect, Eligible, show n - 1 - d - 4 = k by omega]
      exact ⟨fun h => ⟨by omega, by omega, h⟩, fun h => h.2.2⟩
    by_cases active : hit (rev n l) (rev n r) d = true
    · rw [scan, ite_eq_left active]
      constructor
      · intro u found
        rw [← Option.some.inj found]
        exact cursor.mp active
      · intro e _ lt
        exact ⟨_, rfl, by omega⟩
    · rw [scan, ite_eq_right active]
      have rest := ih (d + 1) (by omega)
      refine ⟨rest.1, ?_⟩
      intro e he lt
      have ne : e ≠ n - 1 - d := fun eq => active (cursor.mpr (eq ▸ he))
      exact rest.2 e he (by omega)

theorem reverse_correct (l r : Channel) (n : Nat) (h : 5 ≤ n) :
    Correct l r n (upper l r n) := by
  obtain ⟨sound, cover⟩ := covers l r n 0 (n - 4) (by omega)
  unfold upper
  cases result : scan l r n 0 (n - 4) with
  | none =>
    intro e he
    obtain ⟨_, found, _⟩ := cover e he he.2.1
    rw [result] at found
    contradiction
  | some u =>
    refine ⟨sound u result, ?_⟩
    intro e he
    obtain ⟨v, found, le⟩ := cover e he he.2.1
    exact (Option.some.inj (found.symm.trans result)) ▸ le

end FirstSlice.Historical
