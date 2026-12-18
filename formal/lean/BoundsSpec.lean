import Std

/-! The input to each block is the absolute start of each channel's first
qualifying five-sample window, or none when that channel has no hit.
Computing those hits from PCM is outside this specification. -/
namespace TwoF.Bounds

def blockStart (a b : Option Nat) : Option Nat :=
  Option.casesOn a b (fun x => Option.casesOn b (some x) (fun y => some (max x y)))

def firstActive : List (Option Nat) → Option Nat
  | [] => none
  | head :: rest => Option.casesOn head (firstActive rest) some

theorem firstActive_append (xs ys : List (Option Nat)) :
    firstActive (xs ++ ys) =
      Option.casesOn (motive := fun _ => Option Nat) (firstActive xs) (firstActive ys) some := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | none => exact ih
    | some _ => rfl

theorem laterBlocksPreserveStart (pre rest : List (Option Nat)) (s : Nat)
    (hit : firstActive pre = some s) :
    firstActive (pre ++ rest) = some s := by
  rw [firstActive_append, hit]

/-- The known stereo counterexample at the block-candidate interface.
A channel hit in the first block fixes the start for every possible suffix. -/
theorem delayedRightChannel (later : List (Option Nat)) :
    firstActive (blockStart (some 0) none :: later) = some 0 := rfl

#print axioms firstActive_append
#print axioms laterBlocksPreserveStart
#print axioms delayedRightChannel

end TwoF.Bounds
