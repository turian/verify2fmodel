import Std

-- Frozen without importing the scanner. Five signed PCM16 magnitudes
-- fit in 163840 counts, including five copies of the signed minimum.
namespace FirstSlice.PcmBounds

def fiveMagnitudeSum (a b c d e : Int) : Nat :=
  a.natAbs + b.natAbs + c.natAbs + d.natAbs + e.natAbs

theorem fiveMagnitudeSum_le (a b c d e : Int)
    (ha : -32768 ≤ a ∧ a ≤ 32767) (hb : -32768 ≤ b ∧ b ≤ 32767)
    (hc : -32768 ≤ c ∧ c ≤ 32767) (hd : -32768 ≤ d ∧ d ≤ 32767)
    (he : -32768 ≤ e ∧ e ≤ 32767) :
    fiveMagnitudeSum a b c d e ≤ 163840 := by
  have bound (x : Int) (h : -32768 ≤ x ∧ x ≤ 32767) : x.natAbs ≤ 32768 := by
    cases x <;> simp_all [Int.natAbs] <;> omega
  unfold fiveMagnitudeSum
  have := bound a ha
  have := bound b hb
  have := bound c hc
  have := bound d hd
  have := bound e he
  omega

end FirstSlice.PcmBounds
