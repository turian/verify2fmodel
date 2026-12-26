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

namespace Verification

def halfEnd (k : Nat) := 1024 * k + 1023
def intersects (l u k : Nat) := 1024 * k ≤ u ∧ l < 1024 * k + 2048

theorem retained_frames (l u k : Nat) (_valid : l ≤ u) :
    (l / 1024 ≤ k ∧ k < (u + 1) / 1024 ↔ l ≤ halfEnd k ∧ halfEnd k ≤ u) ∧
    (l ≤ halfEnd k ∧ halfEnd k ≤ u → intersects l u k) ∧
    ((¬ ∃ j, l ≤ halfEnd j ∧ halfEnd j ≤ u) ↔ u < halfEnd (l / 1024)) ∧
    (intersects l u k ↔ l / 1024 - 1 ≤ k ∧ k < u / 1024 + 1) := by
  unfold halfEnd intersects
  have first : l ≤ 1024 * (l / 1024) + 1023 := by omega
  have empty : (¬ ∃ j, l ≤ 1024 * j + 1023 ∧ 1024 * j + 1023 ≤ u) ↔
      u < 1024 * (l / 1024) + 1023 := by
    constructor
    · intro h
      exact Nat.lt_of_not_ge (fun ge => h ⟨_, first, ge⟩)
    · rintro h ⟨i, left, right⟩
      have le : l / 1024 ≤ i := by omega
      omega
  exact ⟨by omega, by omega, empty, by omega⟩

theorem full_clip_schedule (samples frame : Nat) (enough : 1024 ≤ samples) :
    (frame < samples / 1024 ↔ halfEnd frame < samples) ∧
    0 < samples / 1024 ∧
    ∀ i, i < samples → ∃ j, j < samples / 1024 ∧ 1024 * j ≤ i ∧ i < 1024 * j + 2048 := by
  unfold halfEnd
  refine ⟨by omega, by omega, ?_⟩
  intro i hi
  -- The last partial hop lies in the second half of the preceding window.
  refine ⟨min (i / 1024) (samples / 1024 - 1), ?_⟩
  omega

theorem frame_displacement (left right : Option Nat) (hist paper upper : Nat)
    (h : McGillBlock.onset left right = some hist)
    (p : McGillBlock.paperOnset left right = some paper) (_valid : hist ≤ upper) :
    paper / 1024 - 1 ≤ hist / 1024 ∧
    hist / 1024 ≤ (paper / 1024 - 1) + 3 ∧
    (upper + 1) / 1024 ≤ upper / 1024 + 1 ∧
    upper / 1024 + 1 ≤ (upper + 1) / 1024 + 1 ∧
    (∀ k, hist ≤ halfEnd k ∧ halfEnd k ≤ upper → intersects paper upper k) := by
  obtain ⟨early, late⟩ := McGillBlock.onset_delay left right hist paper h p
  have hopDelay : hist / 1024 ≤ paper / 1024 + 2 := by omega
  unfold halfEnd intersects
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro k cond
  omega

/-- Scaled probabilities and error radii in a shared integer unit, with half
the common denominator as threshold. Equality is a miss. -/
def classify (lo hi half : Int) : Option Bool :=
  if half < lo then some true else if hi ≤ half then some false else none

theorem detection_margin (exactValue binary error half : Int)
    (err : exactValue - error ≤ binary ∧ binary ≤ exactValue + error) :
    (half < exactValue - error ∨ exactValue + error ≤ half →
      (half < exactValue ↔ half < binary)) ∧
    (classify (exactValue - error) (exactValue + error) half = none ↔
      exactValue - error ≤ half ∧ half < exactValue + error) ∧
    (classify (exactValue - error) (exactValue + error) half = some (decide (half < binary)) ∨
      classify (exactValue - error) (exactValue + error) half = none) := by
  unfold classify
  by_cases hit : half < exactValue - error
  · simp [hit]; omega
  · by_cases miss : exactValue + error ≤ half <;> simp [hit, miss] <;> omega

/-- A finite encoding has a sign and a magnitude below the sign bit.
The signed rank counts negative encodings backwards, including -0. -/
def signedRank (negative : Bool) (mag : Int) : Int :=
  if negative then -1 - mag else mag

def biasedRank (sign : Int) (negative : Bool) (mag : Int) : Int :=
  if negative then 2 * sign - 1 - (sign + mag) else sign + mag

def earlier (a b : Bool) (x y : Int) : Prop :=
  if a then (if b then y < x else True) else (if b then False else x < y)

theorem ulp_order (sign x y : Int) (a b : Bool)
    (hx : 0 ≤ x ∧ x < sign) (hy : 0 ≤ y ∧ y < sign) :
    (earlier a b x y ↔ signedRank a x < signedRank b y) ∧
    (earlier a b x y ↔ biasedRank sign a x < biasedRank sign b y) ∧
    biasedRank sign a x - biasedRank sign b y = signedRank a x - signedRank b y ∧
    signedRank true 1 + 1 = signedRank true 0 ∧
    signedRank true 0 + 1 = signedRank false 0 ∧
    signedRank false 0 + 1 = signedRank false 1 := by
  have shift (neg : Bool) (m : Int) : biasedRank sign neg m = sign + signedRank neg m := by
    cases neg <;> simp [biasedRank, signedRank] <;> omega
  rw [shift, shift]
  cases a <;> cases b <;> simp [signedRank, earlier] <;> omega

theorem int64_span (low high : Int)
    (bounds : -9223372036854775808 ≤ low ∧ low ≤ high ∧ high ≤ 9223372036854775807) :
    0 ≤ high - low ∧ high - low ≤ 18446744073709551615 ∧
    (high - low = 18446744073709551615 ↔
      low = -9223372036854775808 ∧ high = 9223372036854775807) ∧
    (9223372036854775807 : Int) - (-9223372036854775808) = 2 ^ 64 - 1 := by
  have span : (9223372036854775807 : Int) - (-9223372036854775808) = 2 ^ 64 - 1 := by decide
  exact ⟨by omega, by omega, by omega, span⟩

theorem accumulator_range (a b : Int)
    (ha : -1074 ≤ a ∧ a ≤ 1023) (hb : -1074 ≤ b ∧ b ≤ 1023) :
    -2148 ≤ a + b ∧ a + b + 1 < 2048 ∧
    a + b + 1 + 155 < -2148 + 68 * 64 - 1 ∧
    (-2148 : Int) + 68 * 64 - 1 = 2203 := by
  have product : -2148 ≤ a + b ∧ a + b ≤ 2046 := by omega
  exact ⟨product.1, by omega, by omega, by decide⟩


/-- Each pair gives closed lower and upper endpoints. The series variable
is (x-1)/(x+1) after inversion of arguments below one. -/
abbrev Box := Rat × Rat

def refines (inner outer : Box) : Prop :=
  outer.1 ≤ inner.1 ∧ inner.1 ≤ inner.2 ∧ inner.2 ≤ outer.2

def oddIndex (n : Nat) : Rat := ((2*n+1 : Nat) : Rat)
def term (t : Rat) (n : Nat) := 2 * t ^ (2*n+1) / oddIndex n
def series (t : Rat) (n : Nat) :=
  (List.range n).foldl (fun total j => total + term t j) 0
def lnBox (t : Rat) (n : Nat) : Box :=
  (series t n, series t n + 2 * t ^ (2*n+1) / (oddIndex n * (1 - t*t)))

theorem quotient_order (a b c d : Rat)
    (ha : 0 ≤ a) (hab : a ≤ b) (hc : 0 < c) (hcd : c ≤ d) :
    a / d ≤ b / c := by
  have hd : 0 < d := Rat.not_le.mp (fun h => Rat.not_le.mpr hc (Rat.le_trans hcd h))
  have hap : 0 ≤ a / d := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg ha (Rat.le_of_lt (Rat.inv_pos.mpr hd))
  apply Rat.le_of_mul_le_mul_right _ hc
  rw [Rat.div_mul_cancel (Rat.ne_of_gt hc)]
  have bound := Rat.mul_le_mul_of_nonneg_left hcd hap
  rw [Rat.div_mul_cancel (Rat.ne_of_gt hd)] at bound
  exact Rat.le_trans bound hab

theorem series_step (t : Rat) (n : Nat) (ht : 0 ≤ t) (lt : t < 1) :
    0 ≤ (lnBox t n).1 ∧ (lnBox t n).1 ≤ (lnBox t n).2 ∧
    (lnBox t n).1 ≤ (lnBox t (n+1)).1 ∧ (lnBox t (n+1)).2 ≤ (lnBox t n).2 := by
  have sq : t*t < 1 := by
    have m := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt lt) ht
    rw [Rat.mul_one] at m
    grind
  have rem : 0 < 1 - t*t := (Rat.lt_iff_sub_pos _ _).mp sq
  have pos (i : Nat) : 0 < oddIndex i := Rat.natCast_lt_natCast.mpr (show 0 < 2*i+1 by omega)
  have num (i : Nat) : 0 ≤ 2 * t ^ (2*i+1) :=
    Rat.mul_nonneg (by decide) (Rat.pow_nonneg ht)
  have tpos (i : Nat) : 0 ≤ term t i := by
    unfold term
    rw [Rat.div_def]
    exact Rat.mul_nonneg (num i) (Rat.le_of_lt (Rat.inv_pos.mpr (pos i)))
  have succ (i : Nat) : series t (i+1) = series t i + term t i := by
    simp [series, List.range_succ]
  have sumpos (i : Nat) : 0 ≤ series t i := by
    induction i with
    | zero => exact Rat.le_refl
    | succ j ih =>
      rw [succ]
      exact Rat.le_trans ih (by simpa only [Rat.add_zero] using (Rat.add_le_add_left (c := series t j)).mpr (tpos j))
  unfold lnBox
  dsimp only
  rw [succ, Rat.add_assoc]
  refine ⟨sumpos n, ?_, ?_, Rat.add_le_add_left.mpr ?_⟩
  · rw [Rat.div_def]
    have tail := Rat.mul_nonneg (num n) (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.mul_pos (pos n) rem)))
    simpa only [Rat.add_zero] using (Rat.add_le_add_left (c := series t n)).mpr tail
  · simpa only [Rat.add_zero] using (Rat.add_le_add_left (c := series t n)).mpr (tpos n)
  · have denom := Rat.mul_pos (pos n) rem
    have shift := quotient_order _ _ _ _ (num (n+1)) Rat.le_refl denom
      (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr
        (show 2*n+1 ≤ 2*(n+1)+1 by omega)) (Rat.le_of_lt rem))
    apply Rat.le_of_mul_le_mul_right _ denom
    rw [Rat.add_mul, Rat.div_mul_cancel (Rat.ne_of_gt denom), ← Rat.mul_assoc,
        term, Rat.div_mul_cancel (Rat.ne_of_gt (pos n))]
    have rel := Rat.mul_le_mul_of_nonneg_right shift (Rat.le_of_lt denom)
    rw [Rat.div_mul_cancel (Rat.ne_of_gt denom)] at rel
    have raisePow : 2 * t ^ (2*(n+1)+1) = 2 * t ^ (2*n+1) * (t*t) := by
      rw [show 2*(n+1)+1 = (2*n+1)+1+1 by omega, Rat.pow_succ, Rat.pow_succ,
        Rat.mul_assoc, Rat.mul_assoc]
    have bound : 2 * t ^ (2*(n+1)+1) / (oddIndex (n+1) * (1 - t*t)) *
        (oddIndex n * (1 - t*t)) ≤ 2 * t ^ (2*n+1) * (t*t) := by
      rw [← raisePow]
      exact rel
    rw [Rat.sub_eq_add_neg] at bound
    rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_one, Rat.mul_neg]
    exact Rat.le_trans (Rat.add_le_add_left.mpr bound) (by
      rw [Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero]; exact Rat.le_refl)

theorem series_bounds (t : Rat) (n m : Nat) (h : n ≤ m) (ht : 0 ≤ t) (lt : t < 1) :
    0 ≤ (lnBox t n).1 ∧ refines (lnBox t m) (lnBox t n) := by
  refine ⟨(series_step t n ht lt).1, ?_⟩
  induction h with
  | refl => exact ⟨Rat.le_refl, (series_step t n ht lt).2.1, Rat.le_refl⟩
  | @step i _ ih =>
    obtain ⟨_, _, lower, upper⟩ := series_step t i ht lt
    exact ⟨Rat.le_trans ih.1 lower, (series_step t (i+1) ht lt).2.1,
           Rat.le_trans upper ih.2.2⟩

def variableOf (x : Rat) : Rat :=
  let y := if x < 1 then 1 / x else x
  (y - 1) / (y + 1)

theorem variable_range (x : Rat) (hx : 0 < x) :
    0 ≤ variableOf x ∧ variableOf x < 1 := by
  let y := if x < 1 then 1 / x else x
  have h : 1 ≤ y := by
    unfold y
    split
    · apply Rat.le_of_mul_le_mul_right _ hx
      rw [Rat.div_mul_cancel (Rat.ne_of_gt hx), Rat.one_mul]
      grind
    · grind
  have hp : 0 < y + 1 := by grind
  change 0 ≤ (y - 1) / (y + 1) ∧ (y - 1) / (y + 1) < 1
  constructor
  · rw [Rat.div_def]
    exact Rat.mul_nonneg (by grind) (Rat.le_of_lt (Rat.inv_pos.mpr hp))
  · rw [Rat.div_lt_iff hp, Rat.one_mul]
    grind

def ratioBox (invert : Bool) (a b : Box) : Box :=
  if invert then (-(a.2 / b.1), -(a.1 / b.2)) else (a.1 / b.2, a.2 / b.1)

def log10Bounds (x : Rat) (extra : Nat) : Box :=
  ratioBox (decide (x < 1)) (lnBox (variableOf x) (extra+1)) (lnBox (variableOf 10) (extra+1))

def logApprox (x : Rat) (extra : Nat) : Rat :=
  let q := series (variableOf x) (extra+1) / series (variableOf 10) (extra+1)
  if x < 1 then -q else q

theorem log_refines (x : Rat) (n m : Nat) (hx : 0 < x) (hm : n ≤ m) :
    refines (log10Bounds x m) (log10Bounds x n) ∧
    (log10Bounds x m).1 ≤ logApprox x m ∧ logApprox x m ≤ (log10Bounds x m).2 := by
  have tx := variable_range x hx
  have b := variable_range 10 (by decide)
  have hx' := series_bounds (variableOf x) (n+1) (m+1) (by omega) tx.1 tx.2
  have hb := (series_bounds (variableOf 10) (n+1) (m+1) (by omega) b.1 b.2).2
  have first := (series_bounds (variableOf 10) 1 (n+1) (by omega) b.1 b.2).2.1
  have pos : 0 < (lnBox (variableOf 10) (n+1)).1 := by
    have f : 0 < (lnBox (variableOf 10) 1).1 := by decide +kernel
    exact Rat.not_le.mp (fun no => (Rat.not_le.mpr f) (Rat.le_trans first no))
  have pos' := Rat.not_le.mp (fun no => (Rat.not_le.mpr pos) (Rat.le_trans hb.1 no))
  have nonneg := Rat.le_trans hx'.1 hx'.2.1
  have nonneg' := Rat.le_trans nonneg hx'.2.2.1
  have low := quotient_order _ _ _ _ hx'.1 hx'.2.1
    (Rat.not_le.mp (fun no => (Rat.not_le.mpr pos') (Rat.le_trans hb.2.1 no))) hb.2.2
  have high := quotient_order _ _ _ _ nonneg' hx'.2.2.2 pos hb.1
  have above := quotient_order _ _ _ _ nonneg Rat.le_refl pos' hb.2.1
  have below := quotient_order _ _ _ _ nonneg hx'.2.2.1 pos' Rat.le_refl
  have mid := Rat.le_trans above below
  by_cases inv : x < 1
  · simp only [log10Bounds, ratioBox, logApprox, inv, decide_true, ite_true]
    exact ⟨⟨Rat.neg_le_neg high, Rat.neg_le_neg mid, Rat.neg_le_neg low⟩,
           Rat.neg_le_neg below, Rat.neg_le_neg above⟩
  · simp only [log10Bounds, ratioBox, logApprox, inv, decide_false, Bool.false_eq_true, ite_false]
    exact ⟨⟨low, mid, high⟩, above, below⟩

def rawScore (x d : Rat) : Rat :=
  let t := -282/10000 * x - 8628/10000
  561345/10000 / (1+t*t) - 271451/10000*d + 863515/10000

def clip (x : Rat) : Rat := if x < 0 then 0 else if 100 < x then 100 else x
def rawBox (x : Rat) (d : Box) : Box := (rawScore x d.2, rawScore x d.1)
def clipBox (b : Box) : Box := (clip b.1, clip b.2)

theorem score_order (x a b : Rat) (h : a ≤ b) :
    rawScore x b ≤ rawScore x a ∧ clip a ≤ clip b := by
  constructor
  · unfold rawScore
    dsimp only
    apply Rat.add_le_add_right.mpr
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg _ (271451/10000*a)]
    exact Rat.add_le_add_left.mpr (Rat.neg_le_neg
      (Rat.mul_le_mul_of_nonneg_left h (by decide +kernel)))
  · unfold clip
    split <;> split <;> grind

theorem score_refines (x : Rat) (a b : Box) (h : refines a b) :
    refines (rawBox x a) (rawBox x b) ∧
    refines (clipBox (rawBox x a)) (clipBox (rawBox x b)) := by
  obtain ⟨lo, valid, hi⟩ := h
  have l := (score_order x _ _ hi).1
  have m := (score_order x _ _ valid).1
  have u := (score_order x _ _ lo).1
  exact ⟨⟨l,m,u⟩, (score_order x _ _ l).2, (score_order x _ _ m).2, (score_order x _ _ u).2⟩

/-- One scalar convention for a real limit, expressed by strict separation
from rational test points. We need neither decidable equality nor a rounded
evaluator on the target type. -/
def Limit {R : Type} [LE R] (embed : Rat → R) (a : Nat → Rat) (v : R) : Prop :=
  (∀ q, ¬ embed q ≤ v → ∃ n, ∀ i, n ≤ i → a i < q) ∧
  (∀ q, ¬ v ≤ embed q → ∃ n, ∀ i, n ≤ i → q < a i)

theorem closed_limit {R : Type} [LE R] (embed : Rat → R) (a : Nat → Rat) (v : R) (b : Box)
    (limit : Limit embed a v) (n : Nat) (late : ∀ i, n ≤ i → b.1 ≤ a i ∧ a i ≤ b.2) :
    embed b.1 ≤ v ∧ v ≤ embed b.2 := by
  constructor
  · apply Classical.byContradiction
    intro h
    obtain ⟨j, below⟩ := limit.1 b.1 h
    exact (Rat.not_lt.mpr (late (max j n) (Nat.le_max_right j n)).1)
      (below _ (Nat.le_max_left j n))
  · apply Classical.byContradiction
    intro h
    obtain ⟨j, above⟩ := limit.2 b.2 h
    exact (Rat.not_lt.mpr (late (max j n) (Nat.le_max_right j n)).2)
      (above _ (Nat.le_max_left j n))

/-- The real interpretation supplies convergence of the signed quotient
of the two atanh series, and continuity of calibration and clipping.
No hypothesis states any error estimate or interval membership. -/
theorem score_bounds {R : Type} [LE R] (embed : Rat → R) (arg x : Rat) (extra : Nat)
    (logValue raw clipped : R) (positive : 0 < arg)
    (logLaw : Limit embed (logApprox arg) logValue)
    (rawLaw : Limit embed (fun i => rawScore x (logApprox arg i)) raw)
    (clipLaw : Limit embed (fun i => clip (rawScore x (logApprox arg i))) clipped) :
    let d := log10Bounds arg extra
    let b := rawBox x d
    (embed d.1 ≤ logValue ∧ logValue ≤ embed d.2) ∧
    (embed b.1 ≤ raw ∧ raw ≤ embed b.2) ∧
    (embed (clip b.1) ≤ clipped ∧ clipped ≤ embed (clip b.2)) := by
  have enclosure (i : Nat) (hi : extra ≤ i) :
      (log10Bounds arg extra).1 ≤ logApprox arg i ∧ logApprox arg i ≤ (log10Bounds arg extra).2 := by
    have r := log_refines arg extra i positive hi
    exact ⟨Rat.le_trans r.1.1 r.2.1, Rat.le_trans r.2.2 r.1.2.2⟩
  have scores (i : Nat) (hi : extra ≤ i) :=
    score_refines x (logApprox arg i, logApprox arg i) (log10Bounds arg extra)
      ⟨(enclosure i hi).1, Rat.le_refl, (enclosure i hi).2⟩
  exact ⟨closed_limit _ _ _ _ logLaw extra enclosure,
         closed_limit _ _ _ (rawBox x (log10Bounds arg extra)) rawLaw extra
           (fun i h => ⟨(scores i h).1.1, (scores i h).1.2.2⟩),
         closed_limit _ _ _ (clipBox (rawBox x (log10Bounds arg extra))) clipLaw extra
           (fun i h => ⟨(scores i h).2.1, (scores i h).2.2.2⟩)⟩

theorem rounding_bin {R : Type} [LE R] (embed : Rat → R) (round : R → Int)
    (v : R) (answer : Int) (lo hi l u : Rat)
    (trans : ∀ a b c : R, a ≤ b → b ≤ c → a ≤ c)
    (mono : ∀ a b, a ≤ b → embed a ≤ embed b)
    (bin : ∀ z, embed lo ≤ z → z ≤ embed hi → round z = answer)
    (inside : lo ≤ l ∧ u ≤ hi) (enclosed : embed l ≤ v ∧ v ≤ embed u) :
    round v = answer :=
  by
    apply bin
    · exact trans _ _ _ (mono _ _ inside.1) enclosed.1
    · exact trans _ _ _ enclosed.2 (mono _ _ inside.2)

/-- We require the usual full-turn cosine and arithmetic laws at the two
Hann endpoints of the archived spectrum interface. -/
theorem window_endpoints {R : Type} (zero one scale : R) (mul sub : R → R → R)
    (cosTurns : Nat → Nat → R) (cosZero : cosTurns 0 2047 = one)
    (cancel : sub one one = zero) (left : ∀ x, mul zero x = zero)
    (right : ∀ x, mul x zero = zero) (x : Nat → R) (n k : Nat)
    (endpt : k = 0 ∨ k = 2047) :
    mul (mul scale (sub one (cosTurns (k % 2047) 2047))) (x (1024*n+k)) = zero := by
  rcases endpt with rfl | rfl <;> simp [cosZero, cancel, right, left]

#print axioms retained_frames
#print axioms full_clip_schedule
#print axioms frame_displacement
#print axioms detection_margin
#print axioms ulp_order
#print axioms int64_span
#print axioms accumulator_range
#print axioms quotient_order
#print axioms series_step
#print axioms series_bounds
#print axioms variable_range
#print axioms log_refines
#print axioms score_order
#print axioms score_refines
#print axioms closed_limit
#print axioms score_bounds
#print axioms rounding_bin
#print axioms window_endpoints

end Verification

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

namespace ScoreDistance

/-- Expand vᵀDv for v = (1, -2, 1) and symmetric zero-diagonal D.
We take integer entries in common units, e.g. the sums of the two
directed distances in 10⁻⁸ points represent their means in half-units.
We make no claim about floating-point evaluation. -/
theorem symmetric_quadratic_form (d01 d02 d12 : Int) :
    1 * (0 * 1 + d01 * (-2) + d02 * 1) +
    (-2) * (d01 * 1 + 0 * (-2) + d12 * 1) +
    1 * (d02 * 1 + d12 * (-2) + 0 * 1) =
    2 * d02 - 4 * d01 - 4 * d12 := by
  omega

#print axioms symmetric_quadratic_form

end ScoreDistance

namespace GradientBranch

/-- The spectral difference identity and invariance under conjugation
followed by a unit rotation. The sign of the rotation may be flipped to
include a polarity reversal. No floating-point FFT is assumed exact. -/
theorem spectral_power (ar ai br bi u v : Rat) (unit : u*u + v*v = 1) :
    (ar + br)*(ar - br) + (ai + bi)*(ai - bi) =
      (ar*ar + ai*ai) - (br*br + bi*bi) ∧
    (u*ar + v*ai)*(u*ar + v*ai) + (v*ar - u*ai)*(v*ar - u*ai) =
      ar*ar + ai*ai := by
  constructor
  · grind
  · calc
      _ = (u*u + v*v)*(ar*ar + ai*ai) := by grind
      _ = _ := by rw [unit, Rat.one_mul]

/-- The gap between filtered and current excitation depends on the
previous gap and the change in excitation. Positive retention preserves
a strictly negative gap across a repeated excitation. -/
theorem temporal_gap (r f previous current : Rat) (pos : 0 < r) :
    r*f + (1-r)*current - current = r*((f-previous) - (current-previous)) ∧
    (f < previous → current = previous → r*f + (1-r)*current < current) := by
  constructor
  · grind
  · intro lt same
    have strict := Rat.mul_lt_mul_of_pos_left lt pos
    grind

/-- Modulation is k*C/(k+A) with k = 3/10 in the scorer. We use the
positive denominators x = k+A_ref and y = k+A_test, so ΔA = y-x. -/
theorem modulation_difference (k c d x y : Rat) (hx : 0 < x) (hy : 0 < y) :
    (k*d/y - k*c/x)*(x*y) = k*((d-c)*x - c*(y-x)) := by
  calc
    _ = (k*d/y*y)*x - (k*c/x*x)*y := by grind
    _ = _ := by
      rw [Rat.div_mul_cancel (Rat.ne_of_gt hy), Rat.div_mul_cancel (Rat.ne_of_gt hx)]
      grind

/-- The derivative of |d| under our tie rule. It is zero when |d| ≤ cut. -/
def slope (cut d : Rat) : Rat := if cut < d then 1 else if d < -cut then -1 else 0

/-- Two devices compute the same difference within `error`. They never choose opposite
slopes exactly when the cut is at least that error. They agree when the exact difference
lies further than the error above the cut, and both slopes are zero at an exact tie.
Between those cases one slope can be zero and the other one. -/
theorem tie_rule (cut error : Rat) (nonneg : 0 ≤ cut) :
    (error ≤ cut ↔ ∀ exact a b : Rat, -error ≤ a - exact → a - exact ≤ error →
      -error ≤ b - exact → b - exact ≤ error → 0 ≤ slope cut a * slope cut b) ∧
    (∀ exact a b : Rat, -error ≤ a - exact → a - exact ≤ error →
      -error ≤ b - exact → b - exact ≤ error → cut + error < exact →
      slope cut a = 1 ∧ slope cut b = 1 ∧ slope cut (-a) = -1 ∧ slope cut (-b) = -1) ∧
    (error ≤ cut → ∀ a : Rat, -error ≤ a → a ≤ error → slope cut a = 0) := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · intro enough exact a b _ _ _ _
    unfold slope
    split <;> split <;> (try split) <;> (try split) <;> grind
  · intro never
    refine Classical.byContradiction fun small => ?_
    have opposite := never 0 error (-error) (by grind) (by grind) (by grind) (by grind)
    have up : slope cut error = 1 := by unfold slope; grind
    have down : slope cut (-error) = -1 := by unfold slope; grind
    rw [up, down] at opposite
    grind
  · intro exact a b _ _ _ _ far
    unfold slope
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  · intro enough a _ _
    unfold slope
    grind

#print axioms spectral_power
#print axioms temporal_gap
#print axioms modulation_difference
#print axioms tie_rule

end GradientBranch
