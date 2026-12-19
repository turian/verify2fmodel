import Std

-- Frozen fragment of the PCM16 activity contract used only in the independent challenge.
namespace FirstSlice.PcmBounds

def fiveMagnitudeSum (a b c d e : Int) : Nat :=
  a.natAbs + b.natAbs + c.natAbs + d.natAbs + e.natAbs

def fiveSampleHit (a b c d e : Int) : Bool :=
  decide (200 < fiveMagnitudeSum a b c d e)

end FirstSlice.PcmBounds
