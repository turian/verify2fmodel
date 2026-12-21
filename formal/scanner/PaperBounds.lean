import Std

/- Publication interpretation frozen on 2026-12-14.
   A coordinate is a sample instant shared by the stereo channels.
   Fin 65536 is an offset-binary mathematical representation of signed PCM16.
   A byte decoder must preserve the signed value before converting to this representation. -/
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
