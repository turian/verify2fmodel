-- We export the boundary, saturation, historical block-selection, critical-band
-- overlap geometry, block-list stability, weighted-mean derivative and
-- metric-state checked-addition models together for one independent comparison.
import PcmBounds
import ReverseEndpoint
import EndpointBridge
import PcmSaturation
import McGillBlock
import McGillWinning
import BandGeometry
import BoundsSpec
import WeightedMean
import MetricState

namespace SpectralPower

/-- For a bin whose real and imaginary parts both change sign under
polarity reversal, its squared magnitude is unchanged. We use just the
three real sign laws, so this holds for any arithmetic satisfying them.
We assume sign reversal at the bin, without claiming FFT roundoff bounds. -/
theorem polarity_invariant {R : Type} [Neg R] [Mul R] [Add R]
    (left : ∀ x y : R, (-x) * y = -(x * y))
    (right : ∀ x y : R, x * (-y) = -(x * y))
    (cancel : ∀ x : R, -(-x) = x) (re im : R) :
    (-re) * (-re) + (-im) * (-im) = re * re + im * im := by
  rw [left re (-re), right re re, cancel, left im (-im), right im im, cancel]

#print axioms polarity_invariant

end SpectralPower
