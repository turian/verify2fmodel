import Std

/-!
We model the historical upper sample on aligned, decoded PCM16 stereo.
We read only the common prefix `[0, n)` of two original-time channels.
Coordinates count samples from zero. Short files with `n ≤ 4` have no
complete five-sample window and return `none`. We prove correctness for all
lengths and channel-exchange symmetry here. Equivalence to McGill block
traversal, extracted Rust and Torch remains separate.
-/
namespace FirstSlice.Historical

abbrev Channel := Nat → Int16

/-- We widen before taking magnitudes, including at the signed minimum. -/
def mass (x : Channel) (i : Nat) : Nat :=
  (x i).toInt.natAbs + (x (i + 1)).toInt.natAbs + (x (i + 2)).toInt.natAbs +
    (x (i + 3)).toInt.natAbs + (x (i + 4)).toInt.natAbs

/-- An inclusive end in original time, independent of traversal order. -/
def Eligible (l r : Channel) (n e : Nat) : Prop :=
  4 ≤ e ∧ e < n ∧ (200 < mass l (e - 4) ∨ 200 < mass r (e - 4))

def Correct (l r : Channel) (n : Nat) (result : Option Nat) : Prop :=
  match result with
  | none => ∀ e, ¬ Eligible l r n e
  | some u => Eligible l r n u ∧ ∀ e, Eligible l r n e → e ≤ u

def hit (l r : Channel) (i : Nat) : Bool :=
  decide (200 < mass l i ∨ 200 < mass r i)

def rev (n : Nat) (x : Channel) : Channel := fun j => x (n - 1 - j)

/-- At reversed cursor d we still have k + 1 complete windows to try.
The first sample in reversed order is the inclusive end in original time. -/
def scan (l r : Channel) (n : Nat) : Nat → Nat → Option Nat
  | _, 0 => none
  | d, k + 1 =>
    if hit (rev n l) (rev n r) d then some (n - 1 - d)
    else scan l r n (d + 1) k

def upper (l r : Channel) (n : Nat) : Option Nat := scan l r n 0 (n - 4)

/-- The complete window starting at d in reverse starts at i in original time. -/
private theorem reverse_mass (x : Channel) (n d i : Nat) (align : d + i + 5 = n) :
    mass (rev n x) d = mass x i := by
  unfold mass rev
  rw [show n - 1 - d = i + 4 by omega,
      show n - 1 - (d + 1) = i + 3 by omega,
      show n - 1 - (d + 2) = i + 2 by omega,
      show n - 1 - (d + 3) = i + 1 by omega,
      show n - 1 - (d + 4) = i by omega]
  ac_rfl

private theorem extend_miss (l r : Channel) (n : Nat) (result : Option Nat)
    (miss : ¬ (200 < mass l (n - 4) ∨ 200 < mass r (n - 4)))
    (ok : Correct l r n result) : Correct l r (n + 1) result := by
  have older (e : Nat) (he : Eligible l r (n + 1) e) : Eligible l r n e := by
    obtain ⟨lo, hi, active⟩ := he
    have different : e ≠ n := by
      intro eq
      subst e
      exact miss active
    exact ⟨lo, by omega, active⟩
  cases result with
  | none => exact fun e he => ok e (older e he)
  | some u =>
    obtain ⟨⟨lo, hi, active⟩, greatest⟩ := ok
    exact ⟨⟨lo, Nat.lt_succ_of_lt hi, active⟩, fun e he => greatest e (older e he)⟩

/-- With k windows left, the remaining original prefix has k + 4 samples.
At k = 0 the four overlapping samples cannot form another complete window. -/
private theorem scan_correct (l r : Channel) (n d k : Nat) (width : d + k + 4 = n) :
    Correct l r (k + 4) (scan l r n d k) := by
  induction k generalizing d with
  | zero =>
    rw [scan]
    intro e he
    obtain ⟨lo, hi, _⟩ := he
    omega
  | succ k ih =>
    have active : hit (rev n l) (rev n r) d = true ↔
        (200 < mass l (k + 4 - 4) ∨ 200 < mass r (k + 4 - 4)) := by
      have align : d + (k + 4 - 4) + 5 = n := by omega
      simp only [hit, decide_eq_true_eq, reverse_mass l n d _ align, reverse_mass r n d _ align]
    rw [scan]
    by_cases found : hit (rev n l) (rev n r) d = true
    · rw [ite_eq_left found, show n - 1 - d = k + 4 by omega]
      refine ⟨⟨by omega, by omega, active.mp found⟩, ?_⟩
      intro e he
      have := he.2.1
      omega
    · rw [ite_eq_right found, show k.succ + 4 = (k + 4) + 1 by omega]
      exact extend_miss l r (k + 4) _ (fun h => found (active.mpr h))
        (ih (d + 1) (by omega))

/-- We return the greatest qualifying original-time inclusive end, or none
exactly when no complete window on either channel exceeds 200 PCM counts. -/
theorem reverse_correct (l r : Channel) (n : Nat) (h : 5 ≤ n) :
    Correct l r n (upper l r n) := by
  have ok := scan_correct l r n 0 (n - 4) (by omega)
  rw [show n - 4 + 4 = n by omega] at ok
  exact ok

/-- The reverse scan is correct for every prefix length `n`, including `n ≤ 4`
where no complete five-sample window exists and `upper` returns `none`. -/
theorem reverse_correct_any_length (l r : Channel) (n : Nat) :
    Correct l r n (upper l r n) := by
  by_cases h : 5 ≤ n
  · have ok := scan_correct l r n 0 (n - 4) (by omega)
    rw [show n - 4 + 4 = n by omega] at ok
    exact ok
  · unfold upper
    cases hsub : n - 4 with
    | zero =>
      rw [scan]
      intro e he
      obtain ⟨lo, hi, _⟩ := he
      omega
    | succ k => omega

/-- Swapping stereo channels preserves single-window qualification. -/
theorem hit_comm (l r : Channel) (i : Nat) : hit l r i = hit r l i := by
  unfold hit
  by_cases hl : 200 < mass l i <;> by_cases hr : 200 < mass r i <;> simp [hl, hr]

/-- Swapping stereo channels preserves every step of the reverse scan. -/
theorem scan_exchange (l r : Channel) (n d k : Nat) :
    scan l r n d k = scan r l n d k := by
  induction k generalizing d with
  | zero => rfl
  | succ k ih =>
    rw [scan, scan, hit_comm, ih]

/-- Swapping stereo channels preserves the historical upper endpoint. -/
theorem upper_exchange (l r : Channel) (n : Nat) :
    upper l r n = upper r l n :=
  scan_exchange l r n 0 (n - 4)

/-- Swapping stereo channels preserves window eligibility. -/
theorem eligible_exchange (l r : Channel) (n e : Nat) :
    Eligible l r n e ↔ Eligible r l n e := by
  unfold Eligible
  constructor
  · rintro ⟨lo, hi, h | h⟩
    · exact ⟨lo, hi, Or.inr h⟩
    · exact ⟨lo, hi, Or.inl h⟩
  · rintro ⟨lo, hi, h | h⟩
    · exact ⟨lo, hi, Or.inr h⟩
    · exact ⟨lo, hi, Or.inl h⟩

/-- Swapping stereo channels preserves the `Correct` endpoint specification. -/
theorem correct_exchange (l r : Channel) (n : Nat) (result : Option Nat) :
    Correct l r n result ↔ Correct r l n result := by
  have elig := eligible_exchange l r n
  cases result with
  | none =>
    constructor
    · exact fun h e he => h e ((elig e).2 he)
    · exact fun h e he => h e ((elig e).1 he)
  | some u =>
    constructor
    · rintro ⟨hu, greatest⟩
      exact ⟨(elig u).1 hu, fun e he => greatest e ((elig e).2 he)⟩
    · rintro ⟨hu, greatest⟩
      exact ⟨(elig u).2 hu, fun e he => greatest e ((elig e).1 he)⟩

/-- The right impulse at 8 wins despite the left impulse at 0. -/
theorem nineSample :
    upper (fun i => if i = 0 then 400 else 0)
      (fun i => if i = 8 then 400 else 0) 9 = some 8 := by decide

theorem lastCursor :
    upper (fun i => if i = 0 then -32768 else 0) (fun _ => 0) 9 = some 4 := by decide

theorem thresholdEquality :
    upper (fun _ => 40) (fun _ => -40) 5 = none := by decide

#print axioms reverse_correct
#print axioms reverse_correct_any_length
#print axioms hit_comm
#print axioms scan_exchange
#print axioms upper_exchange
#print axioms eligible_exchange
#print axioms correct_exchange
#print axioms nineSample
#print axioms lastCursor
#print axioms thresholdEquality

end FirstSlice.Historical
