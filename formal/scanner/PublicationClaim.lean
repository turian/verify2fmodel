import ScannerRules
import PcmStart

open Aeneas Aeneas.Std Result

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
