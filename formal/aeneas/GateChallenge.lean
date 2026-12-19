import GateRules
import PcmStart

-- Comparator uses only the challenge types. The solution imports neither
-- this file nor GateRules and must prove both statements.
namespace FirstSlice.Extracted

open Aeneas Aeneas.Std Result

theorem pcm_magnitude_refines (sample : I16) :
    pcm_start.pcm_magnitude sample ⦃ r =>
      r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val ∧ r.val ≤ 32768 ⦄ := by sorry

theorem five_sample_hit_refines (a b c d e : I16) :
    pcm_start.five_sample_hit a b c d e ⦃ hit =>
      hit = PcmBounds.fiveSampleHit a.val b.val c.val d.val e.val ⦄ := by sorry

end FirstSlice.Extracted
