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
differed at frame 85, band 101. On [0.9.8](../results/torch2fmodel/0.9.8/README.md),
[0.9.9](../results/torch2fmodel/0.9.9/README.md) and [0.9.10](../results/torch2fmodel/0.9.10/README.md) all eight pass these comparisons.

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

torch2fmodel now [treats two values as tied](reference-bugs.md#torch2fmodel-lets-rounding-choose-a-gradient)
when they differ by at most 2⁻⁴⁰ of their size. We ask how large that cut must be.
In `GradientBranch.tie_rule` we prove that two devices never choose opposite slopes
exactly when the cut is at least their error. We have no general bound on that error.
Noise of two rounding units in every power value moved the compared differences by at
most 1.0 × 10⁻¹⁴, about 90 times below the cut. Replacing the FFT by another accurate
one moved a difference of one tone by 232 rounding units, about 18 times below it. On loud
high tones it moved some differences by more than the cut, but those were far from a tie.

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

## Stereo starts, lengths and waveform invariants

We ask where four scorers start on one stereo recording, what happens when the
two recordings differ in length, and which waveform changes leave a score
alone. Indices are zero-based, amplitudes are PCM16 counts and the sample rate
is 48 kHz.

### Four start rules

With 33,792 samples per channel, the left channel is 400 at sample 1,504 and on
[8192, 32768), the right is 400 on [4096, 32768) and every other sample is zero.
We predicted the starts and first retained frames in
[the study's statement](https://github.com/turian/verify2fmodel/issues/126)
before measuring, and each held in both channel orders.

| Rule | Start sample | First retained frame | How we observed it |
| --- | ---: | ---: | --- |
| Publication reading | 1,500 | 0 | Our [Rust scanner](../formal/rust/src/lib.rs) |
| McGill v1r0 | 1,500 | 1 | The driver under GNU Octave 9.4.0, our Rust scanner and torch2fmodel 0.9.6's read plan |
| [audioeval-rs `bc70c427`](https://github.com/valadaptive/audioeval-rs/tree/bc70c427edd30b88ae4ff166aed37781fc072e0b) | 4,092 | 3 | The crate with print statements at its bounds and retained frames |
| [PyEvalAudio `f6850b20`](https://github.com/peladeaucome/PyEvalAudio/tree/f6850b207a15d5722ae988b1eb169e2f8a7ba68e) | 8,188 | 7 | Its `compute_2fmodel_from_waveform` log, with `Amax=1` |

The publication reading has its own overlap rule: keep the first frame whose
2,048 samples hold the onset. Frames 0 and 1 both hold sample 1,500.

A square wave of 600 counts added to the estimate's first 1,024 samples shows
why the rules matter. McGill and torch2fmodel score it 49.79, audioeval-rs
scores it 69.01 and PyEvalAudio scores it 100, as it does the unchanged pair.
The same wave over the whole file scores 29.34, 29.35 and 29.38.

With 32,773 samples, a left channel at 400 throughout and a right channel
silent but for its last sample, McGill and torch2fmodel retain frames 0 to 31
whether that sample is 200 or 201. audioeval-rs returns the identity result at
200 and `TooFewSamples` at 201. PyEvalAudio raises `ValueError` at both, because
it starts after its own last frame. The shortest length that keeps a delayed
modulation average, 25,605 samples, shows the same outcomes with frames 0 to 24.

We measured audioeval-rs and PyEvalAudio once. No check here replays them, and
we did not record their ear-model warm-up, feature arrays per frame or
absolute reads.

### Unequal lengths and offsets

McGill prints that it uses the shorter length. It takes the length of the
reference. It reads the estimate past the reference's end to fill the last
frame, and reads zeros where the estimate is shorter. On a 32,768-sample pair
whose raw score is 62.46, appending 1,024 samples of noise to the estimate
alone gives 51.28, and cutting its last 768 samples gives 40.13. Appending
zeros instead of noise changes nothing. torch2fmodel 0.9.6 rejects unequal
lengths with `ValueError`. Zero-extending both signals by hand reproduces
McGill's values.

`StartS` shifts each file's frames. Its features equal those of the trimmed,
zero-extended signals for offsets of 1,024 in both files and 512 in either.
`EndS` has no effect: `[16000, 16000]` and `[32767, 100]` give the result
without it, because the driver passes the argument to `PQ_Bounds` and never
reads it. torch2fmodel has neither argument.

### Waveform relations

Through torch2fmodel 0.9.6's scalar call on CPU, these leave both features and
the raw score within 1e-9: exchanging channels in both signals, negating one or
all channels of both, negating one channel of the estimate alone, duplicating a
mono pair into stereo and appending 1,024 zeros to both signals. Estimate
samples past the last read leave identical bits. A, B, A calls repeat
identically, and four batch lanes match the scalar calls with tiles of 1, 3, 16
and 64 frames and in a second order. `TwoFModel` returns the mean of two
updates and, after `reset`, the next score alone.

These change the raw score on our pair, so we assume none of them: swapping
reference and estimate, halving both signals, 512 samples of leading silence,
downmixing to mono and estimate changes after the reference falls silent but
within its last read.

[`invariant-claims`](../verification/waveform_invariants.rs) checks each of
these relations and the McGill values, and rejects a planted mistake in each.
The McGill values are recorded numbers. We replay them against the pinned
archive on request:

```sh
cargo run --locked --bin invariant-claims -- mcgill PQevalAudio-v1r0.tar.gz
```

The relations hold for one pair of noise signals and a few constructed ones.
They are no proof for other audio, CUDA, derivatives or listeners.
