import Std

/-! Each list entry is one block's candidate start in absolute samples, or none
when neither channel has a hit in that block. Computing the candidates from PCM
is outside this specification. -/
namespace TwoF.Bounds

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

#print axioms firstActive_append
#print axioms laterBlocksPreserveStart

end TwoF.Bounds
