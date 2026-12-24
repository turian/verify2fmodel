# Where do 2f implementations agree?

McGill Basic v1r0, audioeval-rs and our PyTorch scorer each reproduced
**182 of 182** published SASSEC scores. A staggered stereo onset still
separated the Rust and McGill frame choices. Our PyTorch scorer also
passed the forward comparison while failing a waveform gradient check.

## What the 182 comparisons measure

We compare clipped scores from [Kastner and Herre’s 2f-model](https://doi.org/10.1109/WASPAA.2019.8937179)
with the [April 2020 AudioLabs supplement](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
(which recalibrated the 2f regression for McGill `PQevalAudio` Basic v1r0). The
[archive and CSV digests](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/sassec-182-79007e9.jsonl#L1)
identify 182 ordered reference/test pairs of aligned 48 kHz stereo PCM16
sharing 14 references. These 182 SASSEC pairs are the published
April 2020 AudioLabs calibration targets. Matching them verifies numerical
parity with the historical reference and does not test perceptual
generalization to unseen audio. A primary-text audit of Kastner 2024 is tracked in
[verify2fmodel#294](https://github.com/turian/verify2fmodel/issues/294).
In McGill `PQevalAudio` Basic v1r0 ([Kabal, 2002](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf))
and [torch2fmodel (`v0.9.3` `power.py#L26`)](https://github.com/turian/torch2fmodel/blob/151f26571a025bab0f99623c0cbd24ce830db983/torch2fmodel/power.py#L26),
the default playback-level scaling assumes `Lp = 92 dB SPL` for a full-scale
sine wave. We accept an absolute difference
of at most 0.0005 points for each of 168 three-decimal interior targets and
require exactly 100 on all 14 identities. The [six development pairs](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/inputs.json)
share five references and are included in the 182. We expanded the Rust
comparison [after it passed those six](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/README.md#full-audioeval-rs-comparison).

| Implementation and evidence | AudioLabs matches | Comparison with unrounded McGill results |
| --- | ---: | --- |
| [Original McGill v1r0, Octave 8.4.0](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/original-mcgill-182/README.md#measured-results) | 182/182 | Historical reference with WAV and filename adapters. We recovered both features with the original reducer. |
| [audioeval-rs `bc70c427`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/sassec-182-79007e9.jsonl) | 182/182 | No full McGill comparison in this run. The [separate feature comparison](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/research/implementation-comparison.md#beyond-the-six-pairs) used Seabass’s reference columns. |
| [torch2fmodel 0.9.0, CPU scalar and batch](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7734228079) | 182/182 each | Maximum absolute error below 2.85 × 10⁻¹⁴ points for both raw and clipped scores. |
| [Same wheel, A100 batch](https://github.com/turian/torch2fmodel/issues/136#issuecomment-7733995254) | 182/182 | Both score errors below 2.85 × 10⁻¹⁴ points. Strict detector branch comparison failed on separate synthetic inputs. |
| [Seabass predictions archived at `1e4623ed`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/research/implementation-comparison.md#evidence-from-the-seabass-export) | 15/182 | We joined published predictions by both file paths. The 15 include 14 identities. No full waveform replay or direct McGill comparison. |

The original implementation also shows small differences between runs.
With [OMP and OpenBLAS each limited to one thread](https://github.com/turian/torch2fmodel/blob/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f/experiments/original-mcgill-182/README.md#L17),
the two Algo7 features differed from their archived values by one and ten
binary64 steps. The rounded score agreed. Our 6-sandbox GNU Octave 8.4.0
bisect ([verify2fmodel#268#issuecomment-7823611582](https://github.com/turian/verify2fmodel/issues/268#issuecomment-7823611582))
explains the one-step `AvgModDiff1B` shift. Octave uses `fftw("threads") = min(nproc, 3)`
with `OMP_NUM_THREADS` unset and `1` with `OMP_NUM_THREADS=1`. The
ten-step shift remains unexplained (`cause UNMEASURED, not reproduced by the bisect`).

### What failed on our wheel

We ran the A100 comparison on the [same wheel](../results/torch2fmodel/0.9.0/README.md) built at [commit `7d41aac`](https://github.com/turian/torch2fmodel/commit/7d41aacdf1c23d6891f7e429d2929910298824c2),
wheel SHA-256 `391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3`,
in float64 with Torch 2.13.0 on CPU and CUDA 12.6. Fixed-branch directional
checks passed. On a sustained stereo input, we compared batch raw-score
gradients with scalar CPU using [absolute tolerance 10⁻¹⁰ plus relative tolerance 10⁻⁶](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7730741885).
The check failed at **29,165 of 131,072** coordinates on CPU and **59,804**
on A100. The [earlier CPU run at `ed77c07`](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7731723827)
recorded 41,495. These counts belong to individual runs.

Across five frozen pairs, scalar CPU and A100 differed in sign at 189 cells.
They [disagreed at 141 cells](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7734396333)
on the detector test `signed_db > 0`. In cases A–C the first mismatch was positive
on CPU and zero on A100 at frame 84, channel 0, band 107. Both paths gave
zero probability and zero disturbance steps at every affected coordinate.
An [earlier private-format wheel](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7732519366)
gave 180 sign differences and 138 such detector decisions. We report those
counts separately.

## Six historical development pairs

We used the same score criterion on ten files. For programs returning
features we applied the [AudioLabs mapping and clipping](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/alternatives.py#L102-L131)
to ADBB and AvgModDiff1B. Printed features limit the precision available.
Each row links to six completed observations. We retain the [source pins](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/alternatives.py#L16-L29)
and [blocked and failed attempts](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/rust-and-c-0871665.jsonl#L26-L35).

| Measured path | Inputs to the comparison | Matches |
| --- | --- | ---: |
| [McGill v1r0, Octave](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/native-retry-ef65456.jsonl#L22-L27) | Original reducer with WAV compatibility adapters | 6/6 |
| [McGill audioread fork `362996fd`, Octave](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/native-14b776b.jsonl#L30-L35) | Returned features | 6/6 |
| [audioeval-rs `bc70c427`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/rust-and-c-0871665.jsonl#L2-L7) | Rust stereo score on normalized float32 samples | 6/6 |
| [PyEvalAudio `f6850b20`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/pyeval-e724b49.jsonl) | Python waveform score on normalized float32 samples | 3/6 |
| [Seabass 0.1.0](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/seabass-0871665.jsonl#L2-L7) | Python wheel, direct file calls | 1/6 |
| [Sori Metrics `ef86c13e`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/rust-and-c-0871665.jsonl#L14-L19) | Rust stereo score | 1/6 |
| [McGill AFsp C v9r0](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/rust-and-c-0871665.jsonl#L27-L32) | Final printed features | 4/6 |
| [GstPEAQ Basic `7397e49f`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/native-14b776b.jsonl#L23-L28) | Final printed features | 1/6 |
| [EAQUAL `82713068`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/native-retry-ef65456.jsonl#L16-L21) | Final printed features | 1/6 |
| [peaqb 1.0 beta](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/native-retry-ef65456.jsonl#L3-L8) | Final printed features | 0/6 |
| [peaqb-fast `2fa1c8dd`](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/rust-and-c-0871665.jsonl#L20-L25) | Mean of each running printed feature | 0/6 |

Our peaqb-fast adapter gave 74.600002 on identical inputs. Direct execution
of [Google’s external wrapper](https://github.com/turian/verify2fmodel/issues/15)
remains unmeasured. Zimtohrli’s native distance and Advanced PEAQ are
separate computations.

## Which frame first differs?

**Historical compatibility.** We used 32,768 samples per channel at 48 kHz
with zero-based indexing. We held the left channel at 400 PCM counts and
stepped the right from zero to 400 at sample 4,096. [McGill](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/first-slice/mcgill/README.md)
searches the first active block and starts at 0.
[The Rust scanner](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/six-pairs/results/sassec-182-79007e9.jsonl#L184)
takes the later whole-channel onset, 4,092. Both end at 32,767 inclusive.
With a 1,024-sample hop the first retained frames are 0 and 3 respectively.
The [score effect on this input](https://github.com/turian/verify2fmodel/issues/12)
remains unmeasured.

**Publication interpretation.** [Clause 3 of our frozen reading](https://github.com/turian/torch2fmodel/blob/68a921c33b9aa064972b028e36e310fc595cde0e/research/publications-only/spec.md#reference-samples-and-frame-coordinates)
retains every candidate frame on the chosen grid that intersects the active
bound. Clause 4 leaves the choice between complete-frame and right-padded end
policies underspecified. Our Rust scanner in
[`formal/rust/src/lib.rs`](../formal/rust/src/lib.rs#L67-L70) treats all
zero-origin frame starts before EOF as candidates, allowing right padding.
We [prove the gate on one complete five-sample window](../formal/aeneas/GateRefinement.lean)
and [three extracted scan entry points](scanner.md) separately. The gate proof
alone says nothing about which windows a scan visits. We
[test the native scanner](../formal/rust/tests/differential.rs) and compare
retained frames on finite inputs, without a proof of the final frame list.
On a separate late-tail fixture, both the complete-frame and right-padded
zero-origin candidate grids keep frames 6–12, whereas [McGill, audioeval-rs
and PyEvalAudio kept 7–11, and Seabass kept 7–10](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/experiments/upstream-paper/README.md#results-on-four-pinned-implementations).
Frames 6, 11 and 12 fit physically inside the file, so end padding cannot
explain this difference.

## What does the reverse scan establish?

For fewer than five samples per channel, McGill v1r0 behavior remains
**unmeasured**. The shortest [helper observation](https://github.com/turian/torch2fmodel/blob/caae23d0e2046f1e86032c62e6b5f87d99bfbe46/experiments/first-slice/results/blacksmith-49215899305.json#L305-L327)
has eight samples and the shortest [pilot case](https://github.com/turian/torch2fmodel/blob/caae23d0e2046f1e86032c62e6b5f87d99bfbe46/experiments/frame-pilot/reference.jsonl) has 4,093.

In our [synthetic Rust examples](../formal/rust/tests/reverse.rs#L93-L104),
we reject unequal lengths and return no hit for two empty channels. For
lengths 1–4 we adopt a convention: each whole channel is one window. With a silent left
channel and right PCM16 samples `[201, 0]`, the inclusive end is 1 even
though the impulse is at 0. Two channels of four 50s give no hit because
neither magnitude sum exceeds 200 counts.

For nine samples, the McGill helper recorded inclusive bounds `[4, 8]`.
Reflecting the forward rule gives `[4, 4]`. Both retain zero frames, so we
compare the upper sample directly. The [post-merge run](https://github.com/turian/verify2fmodel/actions/runs/49541470646/job/152531497259)
at [`dd16a0c`](https://github.com/turian/verify2fmodel/commit/dd16a0cd87759bd3c31034a2a7d5f907393aae28)
also rejected the exclusive end 9. The [complete-window theorem](../formal/lean/ReverseEndpoint.lean#L97-L113)
`reverse_correct_any_length` covers every length. It gives the greatest
qualifying complete window end, or no hit when none qualifies. For lengths
1–4 it always gives no hit. McGill can use a partial window there.
The theorem concerns a Lean model. Its correspondence with the backward
Rust block scan for lengths of at least five is tested and remains unproved.

We curated these historical records by hand. [Generating and checking the
table](https://github.com/turian/verify2fmodel/issues/9) remains open. We welcome
corrections and newer results there with the revision, input hashes and
[adapter details](https://github.com/turian/verify2fmodel/issues/6).
Unreported stages remain unmeasured.

[Research guide](omnibus.md)
