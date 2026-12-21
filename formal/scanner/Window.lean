import WindowSpec
import GateRefinement

open Aeneas Aeneas.Std Result

namespace FirstSlice.Window

attribute [local step] Extracted.five_sample_hit_refines

/-- A complete mathematical window suffices for every Rust read and checked offset to succeed. -/
theorem full_window_hit_refines (ch : Slice I16) (i : Usize)
    (complete : i.val + 5 ≤ ch.val.length) :
    pcm_start.full_window_hit ch i ⦃ r => r = hits ch i.val ⦄ := by
  have bound := ch.property
  unfold pcm_start.full_window_hit
  simp [hits, complete]
  step*

#print axioms full_window_hit_refines

end FirstSlice.Window
