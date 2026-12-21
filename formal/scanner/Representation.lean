import Public
import PaperBounds

open Aeneas Aeneas.Std Result

namespace FirstSlice.PaperRepresentation

/-- Change signed PCM amplitude to the offset-binary coordinate used by PaperBounds. -/
def encode (x : I16) : PaperBounds.PCM16 :=
  ⟨(x.val + 32768).toNat, by
    have hi : x.val ≤ 32767 := by scalar_tac
    omega⟩

theorem decode_encode (x : I16) : Int.ofNat (encode x).val - 32768 = x.val := by
  have lo : -32768 ≤ x.val := by scalar_tac
  have cast : Int.ofNat (x.val + 32768).toNat = x.val + 32768 :=
    Int.toNat_of_nonneg (by omega)
  change Int.ofNat (x.val + 32768).toNat - 32768 = x.val
  rw [cast]
  omega

@[simp] theorem magnitude_encode (x : I16) : PaperBounds.magnitude (encode x) = x.val.natAbs :=
  congrArg Int.natAbs (decode_encode x)

/-- Zip corresponding sample instants. All comparisons with the public scanner require alignment. -/
def reference (left right : Slice I16) : PaperBounds.Reference :=
  List.zipWith (fun l r => (encode l, encode r)) left.val right.val

theorem reference_length (left right : Slice I16) (aligned : left.val.length = right.val.length) :
    (reference left right).length = left.val.length := by
  simp [reference, aligned]

private theorem take_five {α : Type} (xs : List α) (i : Nat) (full : i + 5 ≤ xs.length) :
    (xs.drop i).take 5 =
      [xs[i]'(by omega), xs[i+1]'(by omega), xs[i+2]'(by omega),
       xs[i+3]'(by omega), xs[i+4]'(by omega)] := by
  rw [List.drop_eq_getElem_cons (l := xs) (i := i) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+1) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+2) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+3) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+4) (by omega)]
  rfl

/-- For every complete window, the frozen pairs-of-samples rule equals the planar gate. -/
theorem window_agrees (left right : Slice I16) (i : Nat)
    (hl : i+5 ≤ left.val.length) (hr : i+5 ≤ right.val.length) :
    PaperBounds.stereoHit (((reference left right).drop i).take 5) =
      Window.stereoHits left right i := by
  rw [reference, List.drop_zipWith, List.take_zipWith, take_five left.val i hl,
    take_five right.val i hr]
  simp [PaperBounds.stereoHit, PaperBounds.channelHit, PaperBounds.channelSum,
    Window.stereoHits, Window.hits, PcmBounds.fiveSampleHit, PcmBounds.fiveMagnitudeSum,
    hl, hr, List.zipWith, Nat.add_assoc]

/-- The published finite search discards tails even when their individual samples are loud. -/
theorem mem_starts_iff (left right : Slice I16) (aligned : left.val.length = right.val.length)
    (i : Nat) : i ∈ PaperBounds.starts (reference left right) ↔ Window.stereoHits left right i = true := by
  have len := reference_length left right aligned
  by_cases full : i+5 ≤ left.val.length
  · have inRange : i < (reference left right).length - 4 := by omega
    simp [PaperBounds.starts, inRange, window_agrees left right i full (by omega)]
  · have outOfRange : ¬i < (reference left right).length - 4 := by omega
    have tail : ¬i+5 ≤ right.val.length := by omega
    simp [PaperBounds.starts, outOfRange, Window.stereoHits, Window.hits, full, tail]

end FirstSlice.PaperRepresentation
