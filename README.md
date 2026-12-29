# verify2fmodel

verify2fmodel checks McGill’s reference code and
[torch2fmodel](https://github.com/turian/torch2fmodel) against the 2f-model
specification. Rust tests compare implementations field by field, and Lean
proofs check selected rules.

Two recordings that differed by one PCM16 count at every sample scored 100
against each other. As references, they [ranked the same two predictions in
opposite orders](#perfect-scores-can-hide-differences). All four scores fell
below 100, so clipping cannot explain the reversal.

Any implementation can submit its observations as JSONL to `portable-check`.
The checker names the first differing field in each failing case and exits 0
only when every requested case passes.

[Use the verifier with Rust or Lean](#use-the-verifier) · [0.9.5 technical report (draft, unpublished)](docs/report/report.md) ([HTML](docs/report/index.html)) · [Scientific findings & benchmarks](docs/scientific-findings.md) · [Reference bugs](docs/reference-bugs.md)

[How we choose between proofs, executable tests and listening studies](docs/choosing-evidence.md)

## Background

The [2f-model](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS)
([Kastner & Herre, 2019](https://doi.org/10.1109/WASPAA.2019.8937179))
estimates subjective perceptual quality on a 0–100 scale. The estimate is
directional. It rates a test recording against an aligned reference recording,
and its authors do not claim it is a mathematical distance.
Activity in the reference determines which frames count toward the score.

## Key Findings

A scorer can follow its specification and still reverse a ranking. We check
the distance properties that users often assume separately from the rules
each implementation is meant to follow.

### Mathematical expectations

Kastner & Herre define a directional 0–100 perceptual quality estimator. They
do not claim to define a mathematical metric or distance. We still check metric
properties, as practitioner guardrails. Machine-learning and audio engineers
routinely plug perceptual scores (or `100 - score`) into training losses,
nearest-neighbor retrieval and benchmarks that assume symmetry. In those
pipelines, non-symmetry, ranking cycles and non-monotonic error scaling
silently break downstream assumptions.

We test the explicit inverted-score transform $d(x,y) = 100 - S(x,y)$, where
$S$ is the clipped 0–100 quality score and $x$ is the reference. We distinguish
normalized floating-point inputs from samples on the PCM16 grid.

#### Premetric and edge-case hazards

| Property or hazard | [torch2fmodel 0.9.0 on CPU](https://github.com/turian/verify2fmodel/issues/162) · 48 kHz mono waveforms |
| --- | --- |
| Nonnegativity $d(x,y) \ge 0$ | 🟢 Clipping bounds every finite score between 0 and 100. |
| Reflexivity $d(x,x) = 0$ on normalized float inputs | 🔴 [Identical normalized inputs scored 96.84](#identical-normalized-inputs-can-score-below-100) (`two_f_model(x, x) = 96.84 < 100`) because the normalized interface rounds only the reference to PCM16 to preserve gradients on the prediction—a normalized-API differentiability tradeoff rather than a defect in Kastner & Herre’s 2f-model. PCM16 is a separate domain. |
| Silent-reference ceiling (zero retained frames) | 🔴 [With a silent reference, a loud square wave scored 100](#silence-can-yield-a-perfect-score) because zero frames qualify and both features default to zero; documented by [Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2). |

🟢 Reflexivity ($d(x,x) = 0$, i.e. $S(x,x) = 100$) holds on the PCM16 grid for
the clipped score. Identical inputs give zero difference in every band, so both
features are zero and the raw score of 118.53
[clips to 100](docs/reference-bugs.md#a-changed-prediction-can-score-above-the-reference-itself).
This is an argument from the code, not a search or a formal proof. The
normalized interface has a separate rounding rule.

#### Expected non-metricity for directional quality models (practitioner guardrails)

| Property | [torch2fmodel 0.9.0 on CPU](https://github.com/turian/verify2fmodel/issues/162) · 48 kHz mono waveforms |
| --- | --- |
| Separation $d(x,y) = 0 \Rightarrow x = y$ | ℹ️ Not satisfied — expected for directional quality models; downstream guardrail. [Distinct clips differing by 1 PCM16 count (≈ −90.31 dBFS peak) scored 100 both ways](#perfect-scores-can-hide-differences) after clipping (that amplitude difference alone does not establish a human just-noticeable difference). |
| Substitution | ℹ️ Not satisfied — expected for directional quality models; downstream guardrail. [Two references scoring 100 against each other](#perfect-scores-can-hide-differences) ranked two predictions in opposite orders. |
| Symmetry $d(x,y) = d(y,x)$ | ℹ️ Not satisfied — expected for PEAQ/psychoacoustic models; downstream guardrail. PEAQ anchors excitation, masking, and disturbance weighting to the reference channel, so reference-vs-test scores are directional by design; [swapping two clips](#no-symmetric-score-preserves-all-three-rankings) changed $d$ from 35.83 to 17.27. |
| Can a symmetric score preserve all rankings? | ℹ️ Not satisfied — expected for directional quality models; downstream guardrail. [Ranking cycles occurred in 322 of 32,509 speech triples](#no-symmetric-score-preserves-all-three-rankings) (non-independent overlapping triples from 59 clips of one speaker). |
| Triangle inequality $d(x,z) \le d(x,y) + d(y,z)$ | ℹ️ Not satisfied — expected for directional quality models; downstream guardrail. [On three active clips](#averaging-directions-still-violates-the-triangle-inequality), directed $d(8,16) = 16.73$ and even the smaller direct value $d(16,8) = 14.54$ exceed $4.95 + 4.07$; this counterexample establishes non-subadditivity (even after any symmetrization) without isolating a single perceptual cause. |
| Metric or pseudometric | ℹ️ Neither — expected for directional quality models; downstream guardrail. Both require symmetry and the triangle inequality. |
| Does halving every sample error improve the score? | ℹ️ Not satisfied — expected for directional quality models; downstream guardrail. Halving every time-domain sample error lowered the predicted quality score [from 52.66 to 43.46](#halving-every-sample-error-can-worsen-the-score) on a one-second example; listener preference remains unmeasured. |

For downstream pipelines that assume distance geometry, violations of the
triangle inequality rule out a directed metric, and a score of 100 ($d = 0$)
between distinct clips rules out a strict divergence.

### Discrepancies and verified rules

To explain differences in final scores, we trace which frames each
implementation selects and how it processes them.

- **Silent-reference boundary edge case.** [ITU-R BS.1387-1 §5.2.4.4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf)
  defines reference-activity boundary exclusion. McGill `PQevalAudio` Basic v1r0
  implements it with a block-stride scanner (`PQdataBoundary.m`). We found
  [no general rule](https://github.com/turian/torch2fmodel/blob/main/research/publications-only/spec.md#initialization-and-temporal-averaging)
  for scoring a clip when zero frames qualify. The historical reducer then
  leaves both features at zero, so with a silent reference
  [a loud square wave scored 100](#silence-can-yield-a-perfect-score).
  [Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2)
  identified this silent-reference failure and proposed a boundary-disabled variant.
- **Implementation differences.** McGill’s PQevalAudio and audioeval-rs matched
  [all 182 published SASSEC scores](docs/comparison.md#what-the-182-comparisons-measure).
  On a separate stereo test, they began scoring
  [4,092 samples apart](#matching-scores-can-hide-different-start-rules).
- **Device differences.** Across five synthetic pairs, torch2fmodel 0.9.0 on
  CPU and an NVIDIA A100 [disagreed on 141 detector decisions](#cpu-and-gpu-can-make-different-detector-decisions).
  Both assigned zero detection probability at all 141 positions.
- **Verified rule.** We [proved in Lean](formal/aeneas/GateRefinement.lean)
  that the extracted [Rust activity test](formal/rust/src/lib.rs#L51-L55)
  accepts a five-sample window exactly when the magnitudes sum to more than 200.
  The proof covers all 2⁸⁰ PCM16 windows. Changing `>` to `>=`
  [broke the proof](docs/omnibus.md#the-extracted-five-sample-gate).
  This covers one window's decision. [Which windows a scan visits](docs/scanner.md)
  and which frames are retained need separate evidence.

### Known limitations of torch2fmodel

- **A changed prediction can beat the reference itself.** On PCM16 noise, turning
  the level down by 5% raised the [raw score from 118.53 to 131.93](docs/reference-bugs.md#a-changed-prediction-can-score-above-the-reference-itself),
  in McGill and in torch2fmodel at development commit [`1fe53a1`](https://github.com/turian/torch2fmodel/commit/1fe53a14e04835ba45b3d10b383b2ff60a33f5c4). Both clip to 100.
  Off the PCM16 grid the normalized interface rounds only the reference, so
  identical inputs scored 96.84 and rounding the prediction raised the clipped
  score to 100.
- **Gradients near a tie can still differ between devices.** On a sustained
  stereo signal in torch2fmodel 0.9.0,
  [batched gradients exceeded tolerance](https://github.com/turian/verify2fmodel/blob/main/docs/comparison.md#what-failed-on-our-wheel)
  at 29,165 of 131,072 samples on CPU and 59,804 on an A100 compared with
  [individual CPU gradients](https://github.com/turian/torch2fmodel/issues/250).
  In [0.9.7](results/torch2fmodel/0.9.7/README.md) all eight GPUs still differed from
  the CPU at 41,954 or 46,720 samples. In 0.9.8 the same signal passed with
  0 failed samples on [CPU](results/torch2fmodel/0.9.8/evidence.json) and on
  [all eight GPUs](results/torch2fmodel/0.9.8/cuda.json), and it does so again in
  [0.9.9](results/torch2fmodel/0.9.9/README.md) and [0.9.10](results/torch2fmodel/0.9.10/README.md), because
  [rounding no longer chooses a gradient at a tie](docs/reference-bugs.md#torch2fmodel-lets-rounding-choose-a-gradient).
  A real difference close to the limit for a tie can still give two devices
  different gradients. We tested three gradient cases, not every signal.
- **Batching can slow CPU scoring.** In a [single-thread benchmark](https://github.com/turian/torch2fmodel/blob/main/docs/performance.md),
  we scored eight 1.37-second stereo pairs. Throughput fell from 28.1 pairs
  per second with individual calls to 26.6 with one batch.

**Open work.** An independent McGill replay of the
[halved-error example](https://github.com/turian/verify2fmodel/issues/166) remains open.

[Evidence](#evidence) · [Scientific findings & benchmarks](docs/scientific-findings.md) · [What we have tested](#what-we-have-tested) · [Use the verifier](#use-the-verifier)

## Evidence

We check ports against [182 published SASSEC scores](docs/comparison.md#what-the-182-comparisons-measure)
and [210 ODAQ trials](results/torch2fmodel/0.9.0/odaq.json).
The [ODAQ collection](https://zenodo.org/records/10405774) includes music and
dialogue mixed with music and effects. On CPU, torch2fmodel 0.9.0 matched
McGill within 2.85 × 10⁻¹⁴ points across those trials.

### Perfect scores can hide differences

Two [5,120-sample clips](https://github.com/turian/verify2fmodel/issues/164)
differed by one PCM16 count at every sample. Comparing them in either order
gave exactly the same two features as comparing each clip with itself.
Both features were zero. The raw score was 118.53 and the clipped score was 100.

As references, the same clips ranked two predictions in opposite orders.
The first scored C below D (87.91 versus 88.41). The second scored C above D
(90.58 versus 89.55). None of these four scores clipped. The reversal also
held with the argument roles exchanged. An independent replay using McGill
features agreed within $10^{-12}$ across 25 comparisons.

In a [separate test](https://github.com/turian/verify2fmodel/issues/167),
raising a pulse from 200 to 201 counts moved the first retained frame
from 23 to 0. The two references still matched each other perfectly.
An early error that scored 100 against the first scored 39.43 against the second.

### No symmetric score preserves all three rankings

For [three 5,120-sample generated clips](https://github.com/turian/verify2fmodel/issues/165),
the model ranked B above C with A as reference, C above A with B as reference
and A above B with C as reference. A symmetric score would have to satisfy
$d(A,B) < d(A,C) < d(B,C) < d(A,B)$. All six cross-scores fell strictly between
0 and 100, and independent replay through McGill PQevalAudio v1r0 reproduced
the raw-score cycle with a minimum margin of 4.85 points.

On [59 one-second speech excerpts](https://github.com/turian/verify2fmodel/issues/165#recorded-speech)
from one [EARS speaker](https://github.com/turian/verifyzimtohrli/issues/214),
torch2fmodel produced 322 cycles among 32,509 unordered triples of PCM16 clips
(non-independent overlapping triples from 59 clips of one speaker).
In 312 cycles, all six scores lay strictly between 0 and 100.

The triangle violation also rules out a directed metric. Distinct clips with
$d = 0$ (score 100) rule out a strict divergence, which vanishes only on identical
inputs.

We [checked two implications in Lean](https://github.com/turian/verifyzimtohrli/blob/8dfa7eeef616025d033af3d5f5e14b42cdeb5bb1/VerifyZimtohrli.lean#L10-L39).
The directed triangle inequality makes clips with $d = 0$ in both directions
interchangeable in either argument. A strict ranking cycle rules out every
symmetric score that preserves those rankings. These proofs concern abstract
functions. The waveform results are empirical. [Lean Comparator and independent
kernels accepted both proofs](https://github.com/turian/verifyzimtohrli/actions/runs/49709196641).

### Averaging directions still violates the triangle inequality

On [three generated clips](https://github.com/turian/verify2fmodel/issues/162),
all 64 frames counted. The smaller of the two direct inverted scores $d$ (14.54)
exceeded the sum of the larger values on each leg (4.95 and 4.07).
Even choosing any value between the two directions for each pair cannot
restore the triangle inequality here.

The arithmetic mean of the two directions also fails the
[squared Euclidean distance test](https://github.com/turian/verify2fmodel/issues/162#findings-by-property).
For a matrix $D$ of squared Euclidean distances, vᵀDv must be nonpositive
whenever the entries of $v$ sum to zero. We obtained +0.41723 for $v = (1,-2,1)$.

### Identical normalized inputs can score below 100

The [normalized interface](https://github.com/turian/verify2fmodel/issues/167)
rounds only the reference to PCM16. In torch2fmodel 0.9.0, one waveform
scored **96.84247 against itself**. Rounding just prediction sample 25,600
raised the score to 96.84923. Rounding every prediction sample gave 100.
This counterexample depends on inputs between PCM16 levels. On the grid, a
changed prediction can still win on the [raw score](docs/reference-bugs.md#a-changed-prediction-can-score-above-the-reference-itself),
though not on the clipped one.

### Halving every sample error can worsen the score

On [one second of generated audio](https://github.com/turian/verify2fmodel/issues/166), halving every
sample error reduced mean squared error by 75%. With all 46 frames retained,
torch2fmodel 0.9.0 quality fell from 52.66 to 43.46. Neither score clipped.
On the same samples, [Google’s Zimtohrli dissimilarity](https://github.com/turian/verifyzimtohrli/issues/221)
rose from 0.00347 to 0.01246.
Forcing Google’s scorer to align frames at matching times gave the same result.
We did not test listener preferences.

### Silence can yield a perfect score

With a silent reference, the
[historical scorer](https://github.com/turian/verify2fmodel/issues/99#issuecomment-7743702110)
gave both silence and a loud square wave 100. [ITU-R BS.1387-1 §5.2.4.4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf)
defines reference-activity boundary exclusion, which McGill implements in
`PQdataBoundary.m`. When zero frames qualify, the historical reducer defaults
both features to zero and the raw score of 118.53 clips to 100.
[Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2)
documented this failure mode and described a boundary-disabled variant. For
evaluation, we recommend
[excluding pairs with no retained frames](https://github.com/turian/torch2fmodel#check-coverage-before-averaging)
and reporting their count separately.

### Rounding can change which frames count

The normalized PyTorch interface
[rounds the reference to PCM16](https://github.com/turian/torch2fmodel#score-normalized-model-outputs).
A constant reference of 40.5 counts rounds to 40, so five magnitudes sum to
exactly 200 and fail the strict activity test. The next larger float64 value
rounds to 41 and passes. With the same loud output,
[the score fell from 100 to 14.93](https://github.com/turian/verify2fmodel/issues/99#issuecomment-7743702110).

### Matching scores can hide different start rules

McGill’s PQevalAudio and audioeval-rs each reproduced
[all 182 published 2f-model scores](docs/comparison.md#what-the-182-comparisons-measure)
on SASSEC. On a
[stereo signal with staggered onsets](docs/comparison.md#which-frame-first-differs),
McGill selected sample 0 and audioeval-rs selected sample 4,092. McGill searched
the first active block. audioeval-rs took the later onset across both complete
channels. The first retained frame changed from 0 to 3. We have not measured the
score difference on this signal.

### Implementations select different frames

We [read the specification](https://github.com/turian/torch2fmodel/blob/main/research/publications-only/spec.md#reference-samples-and-frame-coordinates)
(clause 3) as retaining every candidate frame on the chosen zero-origin grid
that overlaps the active interval. Clause 4 leaves the end-padding policy for
finite files underspecified. Our Rust scanner in
[`formal/rust/src/lib.rs`](formal/rust/src/lib.rs#L67-L70) allows right padding
for all frame starts before EOF. We [prove the extracted five-sample gate](formal/aeneas/GateRefinement.lean)
for one complete PCM16 window on one channel. We [check the extracted scanners](docs/scanner.md) and [test the scanner and frame selection](formal/rust/tests/differential.rs)
separately. For a signal with late activity, both the
complete-frame and right-padded zero-origin grids selected frames 6–12.
[McGill, audioeval-rs and PyEvalAudio retained 7–11, and Seabass retained 7–10](https://github.com/turian/torch2fmodel/tree/main/experiments/upstream-paper#results-on-four-pinned-implementations).
All seven frames fit physically inside the recording, which rules out end
padding as the explanation.

### A one-sample delay can move the start earlier

Delaying the right channel by one sample moved the scoring start
[2,043 samples earlier](https://github.com/turian/torch2fmodel/issues/69#issuecomment-7698822242)
in McGill and torch2fmodel. The delay moved the right onset outside the first
active search block, leaving the earlier left onset to determine the start. We
[proved in Lean](formal/lean/McGillBlock.lean)
that 2,043 samples is the largest gap between the block rule and the earliest
qualifying window in our model.

### Published scores differ across ports

McGill, audioeval-rs and torch2fmodel each matched
[all 182 published SASSEC scores](docs/comparison.md#what-the-182-comparisons-measure)
at the published precision. Fifteen of
[Seabass’s archived predictions](https://github.com/turian/torch2fmodel/blob/main/research/implementation-comparison.md#evidence-from-the-seabass-export)
matched, including all 14 identical pairs. Its largest absolute difference was
0.72 points on the 0–100 scale.

### Individual and batched gradients can disagree

On a sustained stereo signal, we compared
[batched waveform gradients](docs/comparison.md#what-failed-on-our-wheel) with
individual CPU gradients in historical torch2fmodel 0.9.0. Of 131,072 sample
positions, 29,165 exceeded tolerance on CPU and 59,804 on an NVIDIA A100.
Separate directional derivative checks with fixed branch decisions passed.
From 0.9.3 through [0.9.7](results/torch2fmodel/0.9.7/README.md) all eight GPUs
still differed from the CPU, at 41,954 or 46,720 positions. We traced this to
[rounding that chose a gradient](docs/reference-bugs.md#torch2fmodel-lets-rounding-choose-a-gradient)
where two values are almost equal. 0.9.8 treats such values as tied. Its sustained
and asymmetric gradients pass with zero failed coordinates on
[CPU](results/torch2fmodel/0.9.8/evidence.json) and on
[all eight GPUs](results/torch2fmodel/0.9.8/cuda.json), and so do those of
[0.9.9](results/torch2fmodel/0.9.9/README.md) and [0.9.10](results/torch2fmodel/0.9.10/README.md). A real difference close to
the limit for a tie can still fall on either side of it on two devices.

### CPU and GPU can make different detector decisions

Across five synthetic pairs, torch2fmodel 0.9.0 on CPU and an NVIDIA A100
[disagreed on 141 detector decisions](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7734396333).
At every affected position, both devices assigned zero detection probability and
zero disturbance steps. From 0.9.8 on a level difference below about 10⁻¹¹ dB has no
sign. All five frozen cases then
[agree on eight GPUs](results/torch2fmodel/0.9.10/README.md#did-the-gpus-agree-with-the-cpu).
In 0.9.7 three of them did not.

### Four Table 6 frequencies differ from the standard

Four entries in McGill’s `PQCB.m` (and `AFsp-v9r0` `CB/PQCB.h`) differ from
[ITU-R BS.1387-1, Table 6](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=37)
and [ITU-R BS.1387-2, Table 6](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-2-202305-I%21%21PDF-E.pdf#page=38)
(zero differences between `-1` and `-2`): three band edges (`fu[28]`, `fl[66]`,
`fu[70]`) and band 100’s center frequency (`fc[100]`: `13294.850` vs
`13296.850 Hz`). Fixing the three band edges jointly shifts 168 of 182 SASSEC
scores by up to 0.080375 points, with zero within-reference (`0/1,092`) or global
(`0/16,471`) rank flips. On the 16 official ITU conformance pairs, the same fix
shifts 2f scores by up to 0.3327 clipped / 0.9016 raw points. Fixing `fc[100]`
alone shifts 2f by at most `2.947 × 10⁻⁷`
([details](docs/reference-bugs.md#four-mcgill-pqcbm-table-6-frequencies-differ-from-itu-r-bs1387-1-and-bs1387-2)).
Pinned McGill `PQevalAudio-v1r0` itself passes only `1/16` official ITU-R BS.1387
Basic conformance items (`0/16` after patching Table 6), corroborating AudioLabs’
April 2020 recalibration to McGill features
([details](docs/reference-bugs.md#mcgill-pqevalaudio-v1r0-and-afsp-v9r0-pass-only-116-official-itu-r-bs1387-basic-conformance-items)).

## What we have tested

We compared the [torch2fmodel 0.9.10 wheel](https://pypi.org/project/torch2fmodel/0.9.10/)
with McGill on CPU and tested the same wheel on eight GPU models. **The CPU
score and gradient checks passed. All eight GPUs passed the score, frozen-case
and gradient comparisons, as in 0.9.8 and 0.9.9.** This covers the signals
that we tested. The separate tests on two L40S GPUs passed. We kept the original
activity boundaries.
For silent or very short inputs we check how many frames contributed before
interpreting a score.

The [torch2fmodel 0.9.10 qualification record](results/torch2fmodel/0.9.10/README.md)
links the source, both distribution hashes, test environments, numerical
differences and failures (earlier records remain at
[0.9.0](results/torch2fmodel/0.9.0/README.md),
[0.9.1](results/torch2fmodel/0.9.1/README.md),
[0.9.2](results/torch2fmodel/0.9.2/README.md),
[0.9.3](results/torch2fmodel/0.9.3/README.md),
[0.9.4](results/torch2fmodel/0.9.4/README.md),
[0.9.5](results/torch2fmodel/0.9.5/README.md),
[0.9.6](results/torch2fmodel/0.9.6/README.md),
[0.9.7](results/torch2fmodel/0.9.7/README.md),
[0.9.8](results/torch2fmodel/0.9.8/README.md) and
[0.9.9](results/torch2fmodel/0.9.9/README.md)). We checked the two features used by the April 2020
AudioLabs regression against McGill PQevalAudio Basic v1r0. The remaining PEAQ
features, neural network, Objective Difference Grade and Advanced model fall
outside this study.

| Check | Evidence and limits |
| --- | --- |
| [Installed wheel](results/torch2fmodel/0.9.10/matrix.json) | Seven Linux environments each passed 49 quickstart examples and checked 16 module origins. With the metrics extra we ran 637 tests in each environment. Python 3.11–3.13 passed 578 and skipped 56. Python 3.14 passed 576 and skipped 58. Python 3.15 passed 566 and skipped 68. Each run had three expected failures. |
| [CPU scoring](results/torch2fmodel/0.9.10/evidence.json) | Both scalar and batch calls matched 182/182 SASSEC targets across 14 references. The maximum absolute error in raw and clipped scores against McGill was below 2.14 × 10⁻¹⁴ points. Feature errors have different units and bounds. We checked 2,748 retained frames on six pairs, five mono cases with a duplicated stereo control, five frozen-challenge cases (763 retained frames) and full sustained and asymmetric CPU gradients (all passed with zero failed coordinates). |
| [Independent wheel replay](results/torch2fmodel/0.9.10/independent.json) | A synthetic stereo pair gave 64 reads, 63 retained frames and the expected features and score. An altered scorer failed. Restoring the original installation restored agreement. |
| [ODAQ v1 and BSU](results/torch2fmodel/0.9.10/odaq.json) | We compared 210 trials across 22 references and 121,191 retained frames. The scalar and batch CPU scores agreed exactly. Four of the 194 distinct pairs ran fresh through McGill's program, and the others reused the answers of [an earlier full run](results/mcgill-answers/odaq.json). The largest absolute score difference was about 2.1316 × 10⁻¹⁴ points. We used no listener ratings. |
| [CUDA comparisons](results/torch2fmodel/0.9.10/cuda.json) | All eight GPUs passed 182 SASSEC pairs, six traces, five frozen cases, and the sustained and both asymmetric gradient checks with zero failed coordinates. We did not measure how close the differences on these signals come to the limit for a tie. All 18 tests on two L40S GPUs passed. |
| [Rust and Lean](docs/omnibus.md#independent-statement-check) | Six kernel checks accepted the model statements for the five-sample magnitude bound and [reverse endpoint](formal/lean/ReverseEndpoint.lean). The [extracted Rust proof](docs/omnibus.md#the-extracted-five-sample-gate) covers the scalar gate. Regenerating a non-strict comparison changed the result at 200 and broke that proof. |

The [earlier ODAQ research study](https://github.com/turian/verify2fmodel/actions/runs/49491634987/attempts/1)
also passed against McGill v1r0 on a development wheel. Its CPU inventory
records the 22 references. The [product evidence record](https://github.com/turian/torch2fmodel/issues/141)
and [0.9.1 qualification](https://github.com/turian/torch2fmodel/issues/277)
connect the complete release checks to the tested archives.

## Why intermediate values matter

A frame can initialize filter memory even when it contributes nothing directly
to the final averages. Dropping it before filtering changes the state seen by
later frames. Our comparisons distinguish reads, state updates, retained frames
and averaging eligibility.

| Source | What we check |
| --- | --- |
| [Kastner & Herre (WASPAA 2019)](https://doi.org/10.1109/WASPAA.2019.8937179) and [ITU-R BS.1387-1](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=37) / [BS.1387-2 (2023)](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-2-202305-I%21%21PDF-E.pdf#page=38) (Table 6, §5.2.4.4, 16 conformance pairs; [audit](docs/reference-bugs.md#mcgill-pqevalaudio-v1r0-and-afsp-v9r0-pass-only-116-official-itu-r-bs1387-basic-conformance-items)) | Published framing, activity-boundary rules, critical-band frequencies (`0/109` differences between `-1` and `-2`), official conformance vectors, and our [publications-only reading](https://github.com/turian/torch2fmodel/blob/main/research/publications-only/spec.md#reference-samples-and-frame-coordinates). |
| [April 2020 AudioLabs supplement](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams) and [Kabal (2002)](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf) (`PQevalAudio` Basic v1r0) | Recalibration of the 2f regression for McGill `PQevalAudio` Basic v1r0 features, activity bounds, and the published [182 SASSEC targets](docs/comparison.md#what-the-182-comparisons-measure) (verifying numerical parity against the published calibration table rather than unseen generalization; Kastner 2024 primary-text audit tracked in [#294](https://github.com/turian/verify2fmodel/issues/294)). |
| [Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2) | Silent-reference 2f failure mode and boundary-disabled variant. |
| Independent ports ([audioeval-rs](https://github.com/valadaptive/audioeval-rs), [Seabass](https://github.com/kwatcharasupat/2f-model), [PyEvalAudio](https://github.com/turian/torch2fmodel/tree/main/experiments/upstream-paper#results-on-four-pinned-implementations)) | Start-rule, frame-count, and [published score differences](docs/comparison.md). |
| [torch2fmodel 0.9.10](https://github.com/turian/torch2fmodel) (and historical [0.9.0](results/torch2fmodel/0.9.0/README.md)) | SASSEC scores on CPU and eight CUDA GPUs, [ODAQ scores on CPU](results/torch2fmodel/0.9.10/odaq.json), detector decisions, and waveform gradients ([0.9.10 CPU](results/torch2fmodel/0.9.10/evidence.json) and [CUDA](results/torch2fmodel/0.9.10/cuda.json)). |

In our [formal model](formal/lean/PcmBounds.lean), we proved that swapping
stereo channels preserves the activity boundaries. We check the PyTorch
implementation separately on audio recordings. The
[PyTorch package](https://github.com/turian/torch2fmodel/issues/138) has its own
release process and keeps its scoring runtime independent of this suite. A proof
about selected Rust semantics does not verify the PyTorch kernels. Numerical
replication and local derivatives establish no claim about listener preference
or training effectiveness.

The [portable kit](verification/README.md) accepts JSONL from other
implementations. Its Rust comparator reports the first differing field, with
separate results for calibration, complete windows and historical framing.
Omitted stages remain unmeasured. The
[implementation comparison](docs/comparison.md) explains how matching rounded
scores can hide different decisions. We document
[input provenance and reuse](docs/provenance.md) separately.

## Use the verifier

For audio scoring, use [torch2fmodel](https://github.com/turian/torch2fmodel#score-normalized-model-outputs).

### Rust

The commands below target v0.9.10. Earlier releases have their own
[v0.9.0 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.0/docs/release-0.9.0.md#use-the-verifier),
[v0.9.1 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.1/docs/release-0.9.1.md#use-the-verifier),
[v0.9.2 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.2/docs/release-0.9.2.md#use-the-verifier),
[v0.9.3 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.3/docs/release-0.9.3.md#use-the-verifier),
[v0.9.4 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.4/docs/release-0.9.4.md#use-the-verifier),
[v0.9.5 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.5/docs/release-0.9.5.md#use-the-verifier),
[v0.9.6 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.6/docs/release-0.9.6.md#use-the-verifier),
[v0.9.7 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.7/docs/release-0.9.7.md#use-the-verifier),
[v0.9.8 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.8/docs/release-0.9.8.md#use-the-verifier)
and [v0.9.9 instructions](https://github.com/turian/verify2fmodel/blob/v0.9.9/docs/release-0.9.9.md#use-the-verifier).
With Rust 1.100.1 we save the [passing example](docs/omnibus.md#try-a-window-submission)
as `results.jsonl`, install the checker and run it.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.10 --locked --bin portable-check verify2fmodel
portable-check --results results.jsonl
```

The checker embeds its expectations, so a submission supplies observations only.
It prints a PASS or FAIL line for each case and names the first differing field.
It exits 0 when every requested case passes, 1 on a mismatch and 2 on an
incomplete or invalid submission. Omitted stages are reported as `NOT MEASURED`.
To check another implementation, we build its inputs from the matching
[input recipes](verification/fixtures.json)
and write its observations in the [JSONL format](verification/README.md#submit-observations).

### Lean

For Lean 4.36.0 we put `leanprover/lean4:v4.36.0` in `lean-toolchain` and
use this package configuration in `lakefile.toml`. Existing projects need only the `[[require]]` table.

```toml
name = "consumer"

[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.10"

[[lean_lib]]
name = "Check"
```

The [Check.lean examples](docs/omnibus.md#check-the-threshold-in-lean) use
`import Model` to evaluate the Lean specification at sums of 200 and 201.
We run `lake --keep-toolchain update` and `lake build Check`.

### Maintainer checks

With Rust, `bakery` and GitHub access, `make verify` reads the hosted
[boundary result](.github/workflows/boundaries.yml) for a clean checkout.
See the [release runbook](docs/release.md) and [research guide](docs/omnibus.md).

### Read the sources together

For a private audit we run [`./context --all`](context). It prints the reference
material first, then the verifier under review, with explicit boundaries, the
Git revision and file names. We can pipe stdout to `pbcopy` on macOS. The
character count goes to stderr.

`--repo` adds every regular text file in the local Git HEAD archive, so new
paths and extensions appear automatically. For a file containing a NUL byte or
invalid UTF-8, it prints the path and byte count in place of the content. It
omits symlinks, uncommitted edits and untracked files. We can add individual
references or use `--sources` for all of them.

```sh
./context --model --reference   # April 2020 calibration and McGill MATLAB
./context --study --comparisons # 2021 paper, audioeval-rs 2f and PyEvalAudio
./context --paper --standard    # Kabal v2 and ITU-R BS.1387-1
./context --repo --model --mcgill # Full verifier and selected sources
./context --pdf paper.pdf --all # Include our local copy of a paper
```

We transcribed the [adapted model](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
For [Kastner and Herre (2019)](https://doi.org/10.1109/WASPAA.2019.8937179)
we supply our own PDF. The [2021 study](https://arxiv.org/abs/2110.11438v1)
is a separate paper. For the [comparisons](docs/comparison.md) we include
the Rust 2f crate and its table generators. We include the eight modules
behind PyEvalAudio’s 2f entry point and its SASSEC notebook cells. We omit
saved outputs and audio. We check formulas against the typeset originals.

We compile the reader on first use with Make and the pinned Rust compiler.
We use Git, curl, tar, jq, shasum and, for PDF text, Poppler’s `pdftotext`. We check
SHA-256 on every read and cache downloads in `$XDG_CACHE_HOME/verify2fmodel`
(default `~/.cache/verify2fmodel`). We keep the output local and
respect each source’s terms.

[0.9.5 technical report (draft)](docs/report/report.md) · [Scientific findings](docs/scientific-findings.md) · [Research guide](docs/omnibus.md) · [Reference bugs](docs/reference-bugs.md) · [All issues](https://github.com/turian/verify2fmodel/issues) · [Product evidence record](https://github.com/turian/torch2fmodel/issues/141)

## Citation and license

We cite the [verification suite](CITATION.cff) separately from the scorer we evaluate.
For an exact revision, run `make cite`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_verify2fmodel,
  author = {Turian, Joseph},
  title = {{verify2fmodel}},
  version = {0.9.10},
  year = {2026},
  url = {https://github.com/turian/verify2fmodel}
}
```
<!-- citation:end -->

Our original code uses [Apache-2.0](LICENSE). Vendored verification code retains
its own license. See [third-party notices](THIRD_PARTY_NOTICES.md).
