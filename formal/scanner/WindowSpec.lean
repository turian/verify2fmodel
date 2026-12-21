import Aeneas
import PcmBounds

open Aeneas Aeneas.Std

namespace FirstSlice.Window

/-- Interpret complete windows by mathematical list indices and unbounded PCM counts. -/
def hits (ch : Slice I16) (i : Nat) : Bool :=
  if h : i + 5 ≤ ch.val.length then
    PcmBounds.fiveSampleHit (ch.val[i]'(by omega)).val (ch.val[i + 1]'(by omega)).val
      (ch.val[i + 2]'(by omega)).val (ch.val[i + 3]'(by omega)).val (ch.val[i + 4]'(by omega)).val
  else false

end FirstSlice.Window
