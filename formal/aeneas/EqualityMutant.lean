import MagnitudeRefinement
import PcmBounds

open Aeneas Aeneas.Std Result

/-- The regenerated non-strict gate returns success and true at exactly 200. -/
theorem inclusive_equality_hit : pcm_start.five_sample_hit 40#i16 40#i16 40#i16 40#i16 40#i16
    ⦃ hit => hit = true ⦄ := by
  unfold pcm_start.five_sample_hit pcm_start.THRESHOLD
  step*

theorem independent_equality_miss :
    FirstSlice.PcmBounds.fiveSampleHit 40 40 40 40 40 = false := by decide

#print axioms inclusive_equality_hit
#print axioms independent_equality_miss
