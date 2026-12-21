import PcmStart

-- Frozen low and high endpoints. No dependency on the scanner proof modules.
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

open Aeneas Aeneas.Std Result

namespace FirstSlice.Frame
def earliest (i : Nat) : Nat := i / 1024 - 1
end FirstSlice.Frame

namespace FirstSlice.Window
def Success (P : Option pcm_start.Start → Prop) :
    core.result.Result (Option pcm_start.Start) pcm_start.LengthMismatch → Prop
  | .Ok ans => P ans
  | .Err _ => False
end FirstSlice.Window

namespace FirstSlice.PaperRepresentation

def encode (x : I16) : PaperBounds.PCM16 :=
  ⟨(x.val + 32768).toNat, by
    have hi : x.val ≤ 32767 := by scalar_tac
    omega⟩

def reference (left right : Slice I16) : PaperBounds.Reference :=
  List.zipWith (fun l r => (encode l, encode r)) left.val right.val

def reverseSlice (s : Slice I16) : Slice I16 :=
  Slice.from s.val.reverse (by simpa only [List.length_reverse] using s.property)

def PaperResult (ref : PaperBounds.Reference) : Option pcm_start.Start → Prop
  | none => PaperBounds.bounds ref = none
  | some s => (PaperBounds.bounds ref).map Prod.fst = some s.sample.val ∧
      s.frame.val = Frame.earliest s.sample.val

def EndResult (r : PaperBounds.Reference) :
    core.result.Result (Option Usize) pcm_start.LengthMismatch → Prop
  | .Err _ => False
  | .Ok answer => (PaperBounds.bounds r).map Prod.snd = answer.map (fun s => s.val)

theorem public_agrees (left right : Slice I16) (aligned : left.len = right.len) :
    pcm_start.publications_start left right ⦃ out =>
      Window.Success (PaperResult (reference left right)) out ⦄ := by sorry

theorem public_end_agrees (left right : Slice I16) (aligned : left.len = right.len) :
    pcm_start.publications_end_from_reversed (reverseSlice left) (reverseSlice right)
      ⦃ out => EndResult (reference left right) out ⦄ := by sorry

end FirstSlice.PaperRepresentation
