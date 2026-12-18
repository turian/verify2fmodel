import PcmBounds

/-!
Formal PCM16 full-scale saturation and signed-16-bit two's-complement wrapping
theorems for the `verify2fmodel` slice of `turian/verifyzimtohrli#366`.

We prove that clamping scaled integer counts to `[-32768, 32767]` makes
`Int16.ofInt` exact (preventing `+1.0 * 32768 = 32768` from wrapping to
`-32768`), and we explicitly model two's-complement signed-16-bit wrapping
`abs` on `Int16` to prove that `-32768` is the unique value whose wrapping
absolute value stays negative, causing an unguarded five-sample sum of
`-32768` samples to report false silence (`-163840 ≤ 200`).
-/
namespace FirstSlice.PcmSaturation

/-- Clamp scaled integer PCM counts to the signed 16-bit range `[-32768, 32767]`. -/
def saturatePcm16 (scaled : Int) : Int :=
  min 32767 (max (-32768) scaled)

theorem saturatePcm16_bounds (scaled : Int) :
    -32768 ≤ saturatePcm16 scaled ∧ saturatePcm16 scaled ≤ 32767 := by
  unfold saturatePcm16
  omega

/-- Clamping to `[-32768, 32767]` makes `Int16.ofInt` exact (zero wrap-around)
for every integer-scaled sample. -/
theorem saturatePcm16_roundtrip_int16 (scaled : Int) :
    (Int16.ofInt (saturatePcm16 scaled)).toInt = saturatePcm16 scaled := by
  have hb := saturatePcm16_bounds scaled
  rw [Int16.toInt_ofInt]
  change (saturatePcm16 scaled).bmod 65536 = saturatePcm16 scaled
  rw [Int.bmod_eq_of_le (by omega) (by omega)]

/-- Full-scale `+1.0` (`scaled = 32768`) saturates to `+32767` in `Int16`. -/
theorem saturatePcm16_pos_full_scale :
    saturatePcm16 32768 = 32767 ∧ (Int16.ofInt (saturatePcm16 32768)).toInt = 32767 := by
  decide

/-- Negative control: without clamping, `32768` wraps to `-32768` in `Int16`. -/
theorem unclamped_pos_full_scale_wraps : (Int16.ofInt 32768).toInt = -32768 := by
  decide

/-- Full-scale `-1.0` (`scaled = -32768`) maps exactly to `-32768` in `Int16`. -/
theorem saturatePcm16_neg_full_scale :
    saturatePcm16 (-32768) = -32768 ∧ (Int16.ofInt (saturatePcm16 (-32768))).toInt = -32768 := by
  decide

/-- Widened `magnitude (-32768 : Int16)` equals `32768` (strictly exceeding `i16::MAX`)
and activates the five-sample threshold without signed-16-bit overflow. -/
theorem signedMinimum_widened_magnitude_and_hit :
    PcmBounds.magnitude (-32768 : Int16) = 32768 ∧ 32767 < PcmBounds.magnitude (-32768 : Int16) ∧
      PcmBounds.fiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = true := by
  decide

/-- Explicit signed 16-bit two's-complement wrapping `abs` directly in `Int16`:
negating a negative value wraps modulo `2^16`, so `-(-32768 : Int16) = -32768`. -/
def wrappingInt16Abs (x : Int16) : Int16 :=
  if x < 0 then -x else x

/-- In two's-complement signed 16-bit arithmetic, `wrappingInt16Abs (-32768)`
wraps back to `-32768`. -/
theorem wrappingInt16Abs_min :
    wrappingInt16Abs (-32768 : Int16) = (-32768 : Int16) ∧
      (wrappingInt16Abs (-32768 : Int16)).toInt = -32768 := by
  decide

/-- For every `Int16` other than `-32768`, `wrappingInt16Abs` is nonnegative. -/
theorem wrappingInt16Abs_nonneg_except_min (x : Int16) (hne : x ≠ -32768) :
    0 ≤ (wrappingInt16Abs x).toInt := by
  unfold wrappingInt16Abs
  have hlo : (-32768 : Int) ≤ x.toInt := x.le_toInt
  have hhi : x.toInt ≤ (32767 : Int) := x.toInt_le
  have hne_int : x.toInt ≠ -32768 := by
    intro h
    apply hne
    rw [← Int16.ofInt_toInt x, h]
    rfl
  split
  · rename_i hlt
    have hxlt : x.toInt < 0 := Int16.lt_iff_toInt_lt.mp hlt
    rw [Int16.toInt_neg]
    change (-x.toInt).bmod 65536 ≥ 0
    rw [Int.bmod_eq_of_le (by omega) (by omega)]
    omega
  · rename_i hge
    have hxge : 0 ≤ x.toInt := by
      have : ¬ (x.toInt < 0) := fun h => hge (Int16.lt_iff_toInt_lt.mpr h)
      omega
    exact hxge

def wrappingFiveSampleSum (a b c d e : Int16) : Int :=
  (wrappingInt16Abs a).toInt + (wrappingInt16Abs b).toInt + (wrappingInt16Abs c).toInt +
    (wrappingInt16Abs d).toInt + (wrappingInt16Abs e).toInt

def wrappingFiveSampleHit (a b c d e : Int16) : Bool :=
  decide (200 < wrappingFiveSampleSum a b c d e)

/-- Negative control: summing five `wrappingInt16Abs (-32768)` values yields
`-163840 ≤ 200` and falsely reports silence, whereas widened `fiveSampleHit`
reports active (`true`). -/
theorem wrapping_i16_abs_of_min_fails_activity :
    wrappingFiveSampleSum (-32768) (-32768) (-32768) (-32768) (-32768) = -163840 ∧
      wrappingFiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = false ∧
      PcmBounds.fiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = true := by
  decide

#print axioms saturatePcm16_bounds
#print axioms saturatePcm16_roundtrip_int16
#print axioms saturatePcm16_pos_full_scale
#print axioms unclamped_pos_full_scale_wraps
#print axioms saturatePcm16_neg_full_scale
#print axioms signedMinimum_widened_magnitude_and_hit
#print axioms wrappingInt16Abs_min
#print axioms wrappingInt16Abs_nonneg_except_min
#print axioms wrapping_i16_abs_of_min_fails_activity

end FirstSlice.PcmSaturation
