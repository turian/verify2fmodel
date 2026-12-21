import Std

namespace FirstSlice.Frame

/-- Frame `n` on the zero-origin grid spans `[1024*n, 1024*n + 2048)`. -/
def Covers (n i : Nat) : Prop := 1024 * n ≤ i ∧ i < 1024 * n + 2048

instance (n i : Nat) : Decidable (Covers n i) := by unfold Covers; infer_instance

/-- Zero-origin frame index. Natural subtraction saturates at zero. -/
def earliest (i : Nat) : Nat := i / 1024 - 1

theorem earliest_covers (i : Nat) : Covers (earliest i) i := by
  unfold Covers earliest
  constructor <;> omega

theorem earliest_le_of_covers {n i : Nat} (h : Covers n i) : earliest i ≤ n := by
  unfold Covers at h
  unfold earliest
  omega

end FirstSlice.Frame
