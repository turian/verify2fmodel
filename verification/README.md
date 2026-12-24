# Which decision differs?

Any 2f-model implementation can check its decisions on the supplied features
and synthetic reference signals in the [portable fixtures](fixtures.json).
A caller can submit only the stages it exposes, and the checker names the first
differing field. We check the unrounded score before clipping, distinguish an absent
window from a start at sample zero and compare every retained frame in order.
This covers part of [the compatibility study](https://github.com/turian/verify2fmodel/issues/6).
The [installed Torch adapter](../adapters/release/README.md#compare-portable-results-from-the-installed-wheel)
submits calibration and historical boundaries. Read plans, detection masks
and end-to-end waveforms still use separate checks outside this format.

We pin the fixture manifest with the checker revision. The v1 format is
unchanged. A submission covering only the earlier two calibration cases,
two window cases or five historical cases is incomplete for that stage with this manifest.

## Replay the released scorer

On a worker we run `cargo build --locked --bin score-laws` and install the
[0.9.6 wheel](https://github.com/turian/torch2fmodel/releases/tag/v0.9.6)
in an isolated environment. The wheel SHA-256 is
`7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f`.
We point `verifier` at the binary, `wheel` at
that archive and `observer` at [the tagged observer](https://github.com/turian/torch2fmodel/blob/v0.9.6/experiments/verification/score_laws.py)
in a separate checkout. The historical observer runs on CPU.

```sh
set -o pipefail
export TORCH2FMODEL_EXPECTED_VERSION=0.9.6
"$verifier" inputs | python -IB "$observer" "$wheel" | "$verifier" check
```

## Compare the historical and full-clip schedules

This research comparison requires an **unreleased prototype**. Both wheels
reported 0.9.6, so we distinguish them by SHA-256. The public wheel lacks `torch2fmodel.experimental`, and its
observer emits only the historical row for each `full-clip-inputs` pair. The [original measurement](https://github.com/turian/verify2fmodel/issues/412#issuecomment-7896312895)
records the prototype wheel SHA-256 as
`59a148e7826edf33dee0bb5c1252458e9f4249a97bb2cd740fbebe4bca832e37`.

For a new comparison we use the [prototype source](https://github.com/turian/torch2fmodel/tree/1308af7cd1cd0a7480cff69e4ccb654d7b380506)
and [two-schedule observer](https://github.com/turian/torch2fmodel/blob/1308af7cd1cd0a7480cff69e4ccb654d7b380506/experiments/verification/score_laws.py)
together in a separate environment. We record the new wheel digest, point
`wheel` and `observer` at those artifacts and run once per `device`
(`cpu` or `cuda`) with the same version and pipeline settings.

```sh
set -o pipefail
export TORCH2FMODEL_EXPECTED_VERSION=0.9.6
"$verifier" full-clip-inputs | python -IB "$observer" "$wheel" "$device" | "$verifier" full-clip-check
```

We check the [two McGill runs](../docs/reference-bugs.md#what-changes-when-we-include-silence)
in order, including the input hashes, retained counts, profile name, both
features and both scores. We reject an unchanged zero-frame ceiling even
if we replace its count with the expected 46.

## Replay on a worker

We use the [pinned Rust compiler](../rust-toolchain.toml).
From the repository root on a hosted runner we can generate
a passing submission, exercise the controls and check our own JSONL file with
the same command the controls use.

```sh
work=$(mktemp -d)
cargo build --locked --bin portable-controls --bin observe
cargo install --locked --offline --debug --path . --bin portable-check --root "$work"
target/debug/portable-controls "$work/bin/portable-check" --example "$work/results.jsonl"
"$work/bin/portable-check" --results "$work/results.jsonl"
```

The [JSON reader](check.rs) checks identity, order, types, input digests and
completeness. The [Rust comparator](compare.rs) receives the two sets of
operands and reports the first differing field in each failing row. Exit 0
requires all requested cases to pass. A mismatch exits 1. An incomplete or
invalid submission exits 2 before numerical comparison. We report each omitted
stage's cases as `NOT MEASURED`. The installed checker embeds the fixtures and
comparator. We run the positive, changed and restored cases outside the checkout.
The submission supplies data only.

## Input limits and the sign of zero

We count bytes before parsing. A valid prefix of a longer stream cannot
qualify on its own.

| Input | Limit |
| --- | --- |
| Portable JSONL | 64 KiB per row including any CR/LF. The selected fixtures fix the row count. |
| [Detection and autograd](detection_and_autograd.rs) and [metric-state](metric_state.rs) observations | 8 MiB per JSON document. We stream the hashes of wheels and observer files, allowing 128 MiB per file. |
| [Waveform gradients](waveform_gradient.rs) | 64 MiB per JSON document to accommodate both batch and standalone gradient vectors in hexadecimal. We use the same 128 MiB per-file limit for streaming hashes. |
| [Release evidence](../scripts/release.rs) from GitHub or local CUDA files | 8 MiB per JSON document or 32 MiB per log, with at most 1 MiB per log line including any LF. |

We require unsigned JSON integer indices, including `0` for the first index.
We reject `-0` even though its magnitude is zero. We require positive zero
(`0x0000000000000000` in IEEE 754 binary64) for nonnegative evidence.
This includes clipped scores, modulation differences, weights, detection
probabilities and steps, absolute and relative error maxima, tolerances
and ODAQ timings. We check the sign before aggregating or comparing within
a tolerance. We reject `-0.0` (`0x8000000000000000`) and negative values that
round to it.
Signed quantities, including raw scores, audio samples and derivatives,
retain their own comparison rules. For example, we can observe a raw
score of `-0.0` and require a clipped score of `+0.0`.

For [strict WAV decoding](wav.rs) we give FFmpeg 120 seconds, for the decode
and again for its `-version` probe, and capture
at most 64 KiB on each output stream. On Unix we stop the decoder's process
group on timeout or overflow, including descendants holding a pipe after
the leader exits. We allow one second for the pipes to close and report a
cleanup failure if they remain open. We require success and empty stdout
and stderr, including no whitespace. Before replacing the destination we
validate the staged WAV and check the requested codec, sample rate and any
requested channel count. We never ask FFmpeg to resample, so `wav-guard
decode-strict` refuses an input that is not 48 kHz, including one that changes
rate or layout partway. With `--odaq` we also require
stereo without asking FFmpeg to upmix mono. The same guard runs in
[verifyzimtohrli](https://github.com/turian/verifyzimtohrli/pull/433).

The decoding receipt records the FFmpeg executable's SHA-256 and its full
`-version` output. The digest does not cover shared libraries or anything a
wrapper script launches, and we assume the file does not change between hashing
and running it.

## Construct the inputs

We use `verify2fmodel-fixtures-v1`. Each stage lists its cases in order.
Look up the recipe by case `id` in `inputs`. We encode `input_sha256` as the
64 lowercase hexadecimal digits of SHA-256 over the following bytes.

- For calibration we concatenate AvgModDiff1B and ADBB as little-endian
  IEEE 754 binary64 values. We round decimal inputs to nearest, ties to even.
- For the other stages we start with `samples` zeros per channel at 48 kHz.
  A triple `[start, stop, count]` sets the half-open range `[start, stop)`.
  We interleave left then right at each instant, using signed little-endian
  PCM16 counts without normalization, padding or a WAV header.

## Submit observations

We use UTF-8 JSONL with one object per line. The first line has exactly these
four fields. The two identifying strings describe the producer and its revision.

```json
{"schema":"verify2fmodel-results-v1","implementation":"example","revision":"v1","stages":["window"]}
```

Select at least one distinct stage. In fixture order, skipping unrequested
stages, emit one object per case with `stage`, `id`, `profile`, `input_sha256`
and the fields inside that case's `expected` object at the top level. Use the
actual observations. The example header therefore requires all six window
cases in fixture order, from `sum-200` to `signed-minimum`, each with a `start`
field. Duplicate keys, extra fields, skipped or repeated rows, booleans as numbers and nonfinite values
are invalid. We use zero-based integer coordinates below 2⁵³, inclusive sample
endpoints and ordered arrays of absolute frame IDs. We compare them exactly.

| Stage and profile | Decision and budget |
| --- | --- |
| `calibration` · `audiolabs-2020` | We read `raw` and `clipped` as finite binary64 score points rounded to nearest, ties to even. Each must be within 5.1 × 10⁻¹⁰ of its nine-decimal prediction. The submitted clipped score must also equal the submitted raw score clamped to [0, 100] exactly, including the sign of zero. |
| `window` · `publication-complete-window` | We report the first complete five-sample window whose magnitude sum exceeds 200 on either channel. Only `start: null` means absence. |
| `boundary` · `mcgill-basic-v1r0` | We take the later qualifying channel start in the first active 2,048-sample block, advancing by 2,044. For these lengths `end` is the latest qualifying complete-window end. We use `[0,0]` for no hit. We retain frames from ⌊start/1024⌋ up to but excluding ⌊(end+1)/1024⌋. |

## Evidence for the expected fields

The `source` on each case applies to every expected field in that row.
We use the following records from one pinned source revision.

- **decimal** uses the [independent decimal evaluations](https://github.com/turian/torch2fmodel/blob/bf981afc7336bdd32d0acafd50b7644786ef12f1/experiments/first-slice/torch_smoke.py#L75-L88)
  of the April 2020 mapping and the associated raw-score budget.
- **april-2020-decimal** evaluates
  `56.1345 / (1 + (0.0282 M + 0.8628)²) − 27.1451 A + 86.3515`
  on the decimal feature pairs as rationals, then rounds to nine places.
  For M = 23.6545 and A = 1.92561 we predict 50.8850353968181151…
  before rounding. Both saturated examples alone could miss a scorer that
  reports only 0 or 100. We also probe both sides of each clipping point.
- **predicate** uses the [publication interpretation](https://github.com/turian/torch2fmodel/blob/bf981afc7336bdd32d0acafd50b7644786ef12f1/research/publications-only/spec.md).
  Both channel sums equal 200. Changing the last right count from −40 to
  −41 raises that sum to 201. In `left-201` the left channel has that sum instead.
  In `later-201` and its swap only the window starting at sample 3 reaches 201,
  so reading one channel, only the first window or disjoint windows misses it.
  In `signed-minimum` one sample of −32768 qualifies, and a 16-bit magnitude that
  wraps misses it. **prediction** applies the historical rule
  above to these inputs and to the [stereo cases](https://github.com/turian/verify2fmodel/issues/126)
  in both channel orders. These rows express predictions for the historical
  profile. They do not assert an original-driver run.
  The [regenerated threshold mutation](https://github.com/turian/verify2fmodel/issues/4)
  uses a separate positive equality witness.
- In `four-way` the first qualifying block starts the interval at sample
  1500. A whole-file maximum would choose 4092. In `last-200` and
  `last-201` the other channel already qualifies in the first block.
  In `reverse-hop` reflecting the forward start rule would lose frame 30.
  In `reverse-nine` the endpoints are 4 and 8 despite an empty frame list.
- **staggered-driver** uses the [measured McGill interval and relative frames](https://github.com/turian/torch2fmodel/blob/bf981afc7336bdd32d0acafd50b7644786ef12f1/experiments/first-slice/results/blacksmith-49215899305.json)
  for `later-block-4096`. The first absolute frame is zero. A whole-file
  maximum gives 4092 while the first block already qualifies at zero.
- **block-driver** uses the [two original-driver comparisons](https://github.com/turian/torch2fmodel/blob/bf981afc7336bdd32d0acafd50b7644786ef12f1/experiments/frame-pilot/README.md#a-one-sample-change-at-the-historical-block-boundary).
  Delaying the right onset one sample moves its first qualifying window from
  4087 to 4088, outside the winning block. The selected start jumps back to
  2044. Both inclusive upper endpoints remain 12291.

Our [example submitter](observe.rs) receives only stage and input bytes. It
uses the [existing scanner](../formal/rust/src/lib.rs) and a binary64
calibration formula. The [controls](controls.rs) share the recipe decoder
with the checker and independently check the staggered WAV against its
archived hash. We change the raw score while leaving clipping unchanged,
substitute the whole-file maximum and repeat a frame without changing the
array length. We require each failure at its expected field and then replay
the original. This checks compatibility on these cases only.

## CUDA graph replay after table eviction

We check [the two-GPU capture record](cuda_capture.json) with
`cargo test --locked --bin multigpu-receipt-claims cuda_capture`. We extracted
`cuda1_capturing_current0.process_cold` and `replay_after_eviction` from
the capture cell of [the installed-wheel audit](https://modal.com/apps/turian/main/ap-pe8di8xhxvAnUjak1M9rfn)
at [the recorded commit](https://github.com/turian/torch2fmodel/commit/6c508856b2d05f6c2c4ec97cf31256f84e05a08f).
The wheel hash comes from the build on that worker. It identifies a
development build, distinct from the published 0.9.5 archive.

For [the storage lifetime issue](https://github.com/turian/torch2fmodel/issues/451),
we require first-use refusals for seven table keys and a successful marker
replay after those refusals. For both clearing the cache and evicting the
oldest entry, we compute the remaining-band counts independently as 109
down to 1. The graph that reads a borrowed address must expose our overwrite
and recover after restoration. We reject a receipt that substitutes its
overwritten result for the real lookup. We trust the recorded measurements
and the worker's source identity. This offline test makes no claim about
other GPU allocations or capture of an entire scoring call.
