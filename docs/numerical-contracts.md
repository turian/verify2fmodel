# Which decisions survive an approximation?

We ask when an approximation or a change of rule can alter which frames we
retain, whether a detector crosses its threshold or how we round a score.
We compare the contracts in [Challenge.lean](../Challenge.lean) with
[Model.lean](../formal/lean/Model.lean). We use the
[executable witnesses](../verification/numerical_claims.rs) to exercise
representations outside the arithmetic proofs.

## Forward score limits for 1.x

We check the [torch2fmodel contract](https://github.com/turian/torch2fmodel/blob/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1/COMPATIBILITY.md)
against McGill Basic v1r0 with the April 2020 AudioLabs calibration. For
aligned 48 kHz PCM16 comparisons we use matching channel order and frame
selection. We check the installed CPU and CUDA paths separately. We count
a missing observation as unmeasured.

| Comparison | Acceptance criterion |
| --- | --- |
| Full-precision features | Absolute difference at most `1e-8` for `AvgModDiff1B` and `1e-9` for `ADBB` |
| Raw and clipped scores | Absolute difference at most `4e-8` points for each score |
| Published [SASSEC table](comparison.md#what-the-182-comparisons-measure) | At most `0.0005` points for each of 168 interior scores and exactly 100 for all 14 identity pairs |

The [ODAQ comparator](../adapters/odaq/checks.rs) checks individual rows.
We require the same clipping branch and check the calibration to `1e-12` points.
The [boundary tests](../adapters/odaq/checks_tests.rs) exercise equality
at both feature limits, the next representable value, recalibration and
clipping. We keep the raw score because clipping can hide a discrepancy.
We report zero retained frames separately. Under the historical rule the
clipped score then equals 100 regardless of the prediction.

A discrete mismatch still fails the corresponding trace check. We record
the first differing decision and measure how far it propagates through the
features and scores. We report [directional and samplewise gradient results](waveform-gradient.md)
separately. On [0.9.5](../results/torch2fmodel/0.9.5/README.md) both
fixed-branch finite differences passed on all eight GPU models, including
the advisory B300. All eight failed the sustained samplewise gradient
comparison. In frozen cases A, B and C the signed decibel decision first
differed at frame 85, band 101.

## Frames

We index file-origin frames from zero. Their sample ranges are inclusive,
from `1024k` to `1024k + 2047`. In the historical rule used by
[the adapter](../verification/observe.rs), frame `k` is retained exactly when
the last sample of its first half, `1024k + 1023`, lies in the activity
interval `[L,U]`. The result is empty exactly when the first such point
at or after `L` exceeds `U`.

We compare with the [paper overlap rule](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperBounds.lean#L37-L45)
on the same grid with zero extension and a common upper endpoint.
For a paper onset `P` the first overlapping frame is
`max(0, floor(P / 1024) - 1)`. By
[the block delay theorem](../formal/lean/McGillBlock.lean), historical
onset can lag by 2,043 samples. The historical first index then lags by at
most three frames, and its exclusive stop falls short by at most one.
Onsets 2,044 and 4,087 with upper endpoint 4,096 attain both differences.
These are bounds on indices before any independent complete-file filter.
We require a present onset in each model.

## Detection and score

We represent two probabilities and an absolute error radius in common
integer units with an even denominator. The strict decision agrees throughout
an enclosure when its lower endpoint exceeds half or its upper endpoint is
at most half. Otherwise the interval cannot decide. With probabilities
`1/2` and `2^-53`, the exact pooled value is `1/2 + 2^-54`. Binary64 rounds
to the even endpoint `1/2`. The Rust test observes this tie. The Lean
theorem requires a supplied error radius. It does not estimate floating-point
error for an arbitrary product.

We use the equations in [the archived feature specification](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperFeatures.lean#L281-L319)
on the positive logarithm domain. For the argument or its reciprocal
`y ≥ 1`, we set `t = (y - 1)/(y + 1)`. We sum the first `n` terms
`2t^(2j+1)/(2j+1)`. We bound the omitted terms by the first omitted
term divided by `1 - t²`. In Lean we prove that adding a term increases
the lower bound and cannot increase this upper bound, since the next
denominator is larger. We prove refinement after division by the positive
enclosure of ln(10), including sign reversal for arguments below one.
Every later signed ratio of partial sums lies inside the earlier bounds.

Our standard-library model expresses the real interpretation by a limit
law. We supply the usual facts that the signed ratio converges to the real
base-ten logarithm by the atanh expansion, and that calibration and clipping
are continuous. We formalize these hypotheses by eventual strict separation
from rational test points in `Limit`. We prove containment from those laws
without assuming a truncation error. We leave the analytic identities and
existence of those real limits outside this proof. We check the exact
rational arithmetic separately from the archived source, with no formal
compiler or source-equivalence claim.

The negative coefficient of ADB reverses the endpoints, and clipping
preserves their order. We recover a numeric ADB input with a point
interval. For rounding, `rounding_bin` carries a supplied bin rule over to
an enclosure that lies inside the bin. The bin rule, the rounding function
and its treatment of boundaries are hypotheses. We have not discharged them
for a compiled rounding function, so this theorem certifies no computed score.
For the [spectrum interface](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperSpectrum.lean#L80-L99),
we show that real zero and cosine laws make both Hann endpoint samples
vanish, regardless of frame or input. We make no claim about a rounded FFT.

## Encoded distances and projections

The [multi-GPU audit](https://github.com/turian/torch2fmodel/blob/9858270789f7cff30d86d3b5c92ea7db92f8bb88/tools/multigpu_audit.py#L151-L208)
orders negative finite magnitudes backwards. The signed rank of negative
magnitude bits `m` is `-1-m`. For the unsigned mapping, we reflect the
negative word or set the positive sign bit. The two ranks differ by a
constant bias. Negative minimum subnormal, negative zero, positive zero
and positive minimum subnormal are consecutive. We prove these facts
and the full signed 64-bit span. We reject prefix-only scans, truth-value
comparisons and wrapping subtraction with separate Rust witnesses.

For [the waveform projection](../verification/waveform_gradient.rs),
we take the leading-bit exponent range of nonzero finite binary64 numbers
as input. Products begin at exponent −2,148 and stay below 2^2048. We
reserve one sign bit in 68 limbs of 64 bits. The resulting top exclusive
exponent is 2,203, leaving 155 carry bits above the product range. The
Rust implementation separately checks accumulator overflow.

The exact scaled difference can prove a mismatch even when the displayed
projection overflows. A missing diagnostic still prevents agreement.
The centered projection cannot detect identical offsets in both one-sided
predictions. In the `sep_agree` control both carry an offset of −1 that
cancels in the centered slope. We inspect both reported changes separately.

## Rounded ties in waveform derivatives

In the [sustained stereo study](https://github.com/turian/torch2fmodel/issues/250#issuecomment-7890562127)
and [750 Hz study](https://github.com/turian/torch2fmodel/issues/335#issuecomment-7890562193),
small changes in intermediate values affect the gradients. We ask which
comparisons are exact ties in a mathematical model. We check three
identities used by the [experimental derivative probe](https://github.com/turian/torch2fmodel/blob/0360728437ae1adf2643cdc0000360edd6381553/experiments/batch/paired-differences.md).
Our [Rust tests](../verification/numerical_claims.rs) use the input recipes and
three separate synthetic examples. We prove the corresponding algebra over
rational numbers in [`GradientBranch`](../formal/lean/Model.lean).

- In the [degraded stereo fixture](https://github.com/turian/torch2fmodel/blob/6830614105cc1230b4f368b114d4532ec558499a/experiments/first-slice/temporal/fixture.py)
  we find exactly three complete frames that equal the negated time reversal
  of the preceding frame. They occur at left frames 18 and 55 and right
  frame 26, counting from zero. Changing one sample by one PCM unit breaks
  each equality. For a symmetric Hann window and an exact Fourier transform
  of a real signal, reversing time conjugates a bin and multiplies it by a
  unit phase. A sign change can be absorbed into the phase. We assume this
  transform law and prove the squared magnitude unchanged under that map.
- For bins (1 + 2⁻²⁷, 0) and (1, 2⁻¹³) the rounded powers are equal.
  Multiplying each component sum by its difference and adding recovers the
  exact power difference 2⁻⁵⁴. Integer arithmetic supplies the expected value.
- At 48 kHz the 750 Hz tone repeats every 64 samples. We check all 31 complete
  2048-sample frames and the distinct zero-padded frame. With constant
  excitation and positive retention, a strictly negative gap between
  filtered and current excitation stays negative. For unit excitation from
  zero and retention ¼, the exact gap after 27 updates is −2⁻⁵⁴. Comparing
  the filtered value with one gives a tie. Updating the gap retains its sign.
- For modulation *kC/(k+A)* we multiply the difference by both positive
  denominators. The result is `k × (ΔC × (k + A_ref) − C_ref × ΔA)`,
  where each change is test minus reference. At fixed change *C* = ½,
  increasing the average *A* by one binary64 step above *k* = 0.3 strictly
  lowers modulation. Dividing the two patterns separately gives equal
  values. Applying the correction to the reference gives a difference of
  −2⁻⁵⁵ after rounding.

These examples establish neither a general error bound for rearranged
expressions nor a unique derivative at an absolute-value kink. We do not
model FFT rounding or certify an end-to-end gradient on either device.

## When does a quiet input look like a digital rest?

We [generate](../formal/rust/tests/digital_rest.rs) 65,536 samples whose mean
is 0.25 PCM16 step, following [the shared recipe](https://github.com/turian/verify2fmodel/issues/112).
Our caller's rule keeps a source zero that has a zero neighbor and subtracts
the whole-recording mean from every other sample. It is a preparation policy of
this experiment, taken from neither a paper nor McGill.

The first distinguishing witness is sample 8197. With the pair ±2⁻³⁰ step,
binary64 subtraction leaves a value 2⁻³⁰ away from −0.25, while binary32 gives
exactly −0.25, the value of a centered zero. A rest mask read back from
centered binary32 values therefore calls the pair two original zeros. A full
step, ±1, stays distinct in both widths. Deciding rests after cropping also
fails: a crop that ends just after 8197 or starts at 8198 loses the zero
neighbor. PCM16 rounding turns the tiny pair into a true rest, and the
five-sample activity windows are the same with a rest or with ±1.

Separately, 0.75 doubled, saturated at 1 and halved equals an untouched 0.5.
Only a count taken at the saturation records it.

We call no scorer here. Retained frames, raw and clipped scores, the effect of
added leakage and the installed wheel's preparation remain unmeasured.
