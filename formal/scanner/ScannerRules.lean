import Std

-- Freeze the pure definitions under the same standard-library environment
-- as the mathematical model. Mathlib also supplies a List.sum instance.
namespace PaperBounds

abbrev PCM16 := Fin 65536
abbrev Stereo := PCM16 × PCM16
abbrev Reference := List Stereo

def magnitude (s : PCM16) : Nat :=
  (Int.ofNat s.val - 32768).natAbs

def channelSum (window : Reference) (ch : Stereo → PCM16) : Nat :=
  (window.map (fun x => magnitude (ch x))).sum

def channelHit (window : Reference) (ch : Stereo → PCM16) : Bool :=
  decide (200 < channelSum window ch)

def stereoHit (window : Reference) : Bool :=
  channelHit window Prod.fst || channelHit window Prod.snd

/-- In-file windows only. For length below five, saturated Nat subtraction yields no starts. -/
def starts (r : Reference) : List Nat :=
  (List.range (r.length - 4)).filter (fun i => stereoHit ((r.drop i).take 5))

/-- Kabal §5.1 interpretation. Some (lo,hi) uses inclusive sample coordinates.
    none denotes an absent bound. It does not define a score. -/
def bounds (r : Reference) : Option (Nat × Nat) := do
  let hits := starts r
  let first ← hits.head?
  let last ← hits.getLast?
  return (first, last + 4)

end PaperBounds

namespace FirstSlice.Frame
def earliest (i : Nat) : Nat := i / 1024 - 1
end FirstSlice.Frame

namespace McGillBlock
def block (start : Nat) : Nat := start / 2044

def combine (f : Nat → Nat → Nat) (a b : Option Nat) : Option Nat :=
  Option.casesOn a b (fun x => Option.casesOn b (some x) (fun y => some (f x y)))

def fromBoth (left right : Nat) : Nat :=
  if block left = block right then max left right else min left right

def onset : Option Nat → Option Nat → Option Nat := combine fromBoth
def paperOnset : Option Nat → Option Nat → Option Nat := combine min

def First (p : Nat → Prop) (o : Option Nat) : Prop :=
  Option.casesOn o (∀ j, ¬ p j) (fun i => p i ∧ ∀ j, p j → i ≤ j)

end McGillBlock
