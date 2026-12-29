# Independent installed-wheel replay

We ask whether an installed wheel reproduces one synthetic stereo pair on CPU
with Python 3.12.12, Torch 2.13.0+cpu and one Torch thread.
In the [0.9.0 public-format replay](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152536616022)
we matched 64 ordered reads, 63 retained frames and both unrounded features.
The raw and clipped scores were both 57.23275430556345.
The product measured [182 SASSEC pairs over 14 references](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373894)
in a separate job. Publication requires its own evidence.

## Find the matching receipt

The [product record](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7734228079)
identifies run 49541653586, attempt 1, artifact 16880697225 and verifier
[`ad8246a`](https://github.com/turian/verify2fmodel/commit/ad8246a21c2c8f405012b760e1a99446313bfd60).
We tested wheel SHA-256
`391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3`.
The independent receipt SHA-256 was
`f9e8b89899e0503c03eb85b7158be9d882d55bf4c27e277e3b6a7a2c1ba46f89`.
In the replay job's log or summary, we can recover the compact JSON line
with its archive identities, revisions, runtime, observations and controls.
We hash that UTF-8 line including its final LF to obtain `receipt_sha256`.

| Receipt mode | What we check |
| --- | --- |
| `development-control` | In verifier CI we build a pinned historical checkout with the [historical uv configuration](../../.github/producer-uv.toml), require the frozen wheel digest and exercise the replay. A PR receipt identifies its tested merge revision. |
| `pypi-compatibility` | In verifier CI we also fetch the published 0.9.0 wheel, check its frozen digest before installation and repeat the same synthetic checks in a separate environment. This gives a new compatibility result and leaves the original qualification receipt intact. |
| `private` | The product can rehearse on a branch. We check the caller's exact qualification bundle and use the candidate's own locked configuration. |
| `public` | We require the same handoff on `main` with public metadata. A change of archive bytes or verifier revision requires a separate receipt. |

The current candidate adapter pins **0.9.10** (`adapters/release/bundle.rs`) in
the source archive, wheel metadata and CPU evidence. We keep the
[0.9.9 replay](../../results/torch2fmodel/0.9.9/independent.json) separate.
The two historical controls still require **0.9.0**. We select the
version from the caller before reading the archives. We use the same version
when observing the original, altered and restored installations. The public
0.9.0 through 0.9.10 qualifications remain reproducible at
their respective verifier commits
([0.9.0](https://github.com/turian/verify2fmodel/tree/ad8246a21c2c8f405012b760e1a99446313bfd60),
[0.9.1](https://github.com/turian/verify2fmodel/tree/a2efe7f6944db7355dfbcae6abcd4850d427b6fb),
[0.9.2](https://github.com/turian/verify2fmodel/tree/45e503bca75abf91a4b5e00f4bb18bdb5660937a),
[0.9.3](https://github.com/turian/verify2fmodel/tree/9fcf88afb2f29c078e3ee48acfb4229c23eed460),
[0.9.4](https://github.com/turian/verify2fmodel/tree/7203f19ed245f73e13342d222744a7abdb26c145),
[0.9.5](https://github.com/turian/verify2fmodel/tree/d88ce5b60887bd612db66b2e46b6a0ee1f0255a8),
[0.9.6](https://github.com/turian/verify2fmodel/tree/b94d743c3895a2790ea007cdc9e10a8bfbc13f9b),
[0.9.7](https://github.com/turian/verify2fmodel/tree/8b40b2f47db2df2bf4155c840cee549523fccb1d),
[0.9.8](https://github.com/turian/verify2fmodel/tree/09c150afcb68505cbbd8cb1aad3158e7966f6ec2),
[0.9.9](https://github.com/turian/verify2fmodel/tree/196451b85876a20dd7de87c756933cdd3676f7cf)
and [0.9.10](https://github.com/turian/verify2fmodel/tree/8ea848ee02ba44326794fdea113630b25607eb1c)).

For [development builds with separate Torch floors](https://github.com/turian/torch2fmodel/pull/515)
we check the wheel, `PKG-INFO` and both source project files together.
We require `torch>=2.8` below Python 3.15 and `torch>=2.15` from 3.15 onward.
Both conditions use `python_full_version`. The metrics extra requires
`torchmetrics>=1.7`. A missing condition or a mixture of this profile and
the historical single requirement fails. A private replay identifies its
own archive hashes and leaves the published qualification unchanged.

The product pins [our workflow](../../.github/workflows/verify-candidate.yml)
to a commit and supplies `qualified-dist` in the same manual run.
We [check](bundle.rs) the run, attempt, source, artifact ID, ZIP digest,
wheel and sdist digests, and the identity of the accompanying CPU evidence.
We [check the recorded CPU observations](cpu_evidence.rs), including the
layout matrix, frozen frame schedule, gradient extrema, finite-difference
steps and cross-chunk slopes. Aggregate records leave individual unreported
gradient coordinates unmeasured.

For each full vector we use `gradients.raw.failed`, the number of raw-score
gradient coordinates outside tolerance. Zero requires `full_gradient_trial`
to read `PASS`. A positive count requires `FAIL`. We retain the sustained
disagreements in [0.9.0](../../results/torch2fmodel/0.9.0/evidence.json)
and [0.9.1](../../results/torch2fmodel/0.9.1/evidence.json), with 29,165 and
41,495 failures respectively. Accepting the record preserves the failed
trial. We require a concurrent AvgModDiff1B discrepancy, a modulation
difference or envelope branch change and bounded maxima. The three later
records through 0.9.4 report zero raw failures. The five archived fault
records omit `device`. When present, we require `cpu`.

In the development replay we install the wrong wheel and observe its
incorrect raw score, then force an observation write to fail. We reinstall
the approved wheel, run the reader and require byte-identical observations
before continuing with the ordinary replay.

We install only the supplied wheel. The product checks its sdist build and
any later download from a package index separately.

The workflow pins `experiments/verification` from torch2fmodel in a separate
`observers` checkout. We send only inputs to these Python scripts, which
call the installed wheel in an isolated interpreter. We keep expectations,
mutations and verdicts in Rust.

## Why this pair distinguishes preroll

We [generate](replay.rs) two 48 kHz stereo PCM16 signals with 65,536 samples
per channel. Only the test signal's left channel differs, at zero-based
samples 0 through 1,023. The first retained frame starts at sample 1,024.
The disturbance can affect the score only through earlier processing.
We leave a corresponding right-channel challenge unmeasured here.

We take the inclusive bounds, read coordinates, retained frames and two
unrounded model output variables from [McGill PQevalAudio Basic v1r0](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz)
under GNU Octave 8.4.0. The [original trace](https://github.com/turian/torch2fmodel/blob/d2d4c47459d6bdfa89e69b0896e426ee3c7f643e/experiments/first-slice/results/mcgill-trace-49228900211.json)
has SHA-256 `beae6287a96d0128e5c849b34eaed2bb09885395ba814ee3026ea59ae9764691`.
We apply the [April 2020 AudioLabs calibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
to those features for the expected raw score. This interior case leaves clipping inactive.

The [Rust checker](check.rs) requires exact WAV hashes, bounds, read offsets,
retained-relative indices and stored frame indices. We keep the cross-fixture
absolute tolerances of 1e−8 for AvgModDiff1B, 1e−9 for ADBB and 4e−8 for each
score. We also require the observed `clipped` score to equal
`raw.clamp(0.0, 100.0)` with non-negative zero (rejecting `-0.0`). The adapter
observes the public read plan separately from the waveform
calls to `features` and `score`. We run outside the checkouts. The checker must
reject a missing feature, reordered frames, a changed wheel digest and an
installed scorer that compares the reference to itself. Even if the mutation
installation or observation fails, we attempt to reinstall the approved wheel,
rerun the checker and require byte-identical observations. Failure of either
step blocks the receipt. When both fail, we report both errors. We track
[scope and remaining work](https://github.com/turian/verify2fmodel/issues/7) separately.

## Separate five-sample check

We use [four complete mono windows](gate.rs) to check the installed
`mcgill_frames` against the [frozen gate decisions](https://github.com/turian/verify2fmodel/issues/51).
The windows sum to 199, 200, 201 and 32,768. Every frame list is empty, so we
compare the inclusive bounds. Each of two mutations must change exactly one
decision. An inclusive threshold must change only the window that sums to 200.
Taking the absolute value before widening must change only the window that sums
to 32,768. We log this finite check separately. The 0.9.0 stereo receipt above
predates it.

## Compare portable results from the installed wheel

Our [version 2 replay](replay.rs) uses the same isolated installation and
[portable comparator](../../verification/README.md) for all calibration and
historical boundary cases in the manifest. The [Rust adapter](portable.rs) sends the
observer only the recipes and their identifiers. We hash the input bytes
in stereo PCM16 or binary64 feature order. The observer calls `score_from_features`
and `mcgill_frames`. We leave the two publication-only window decisions
unmeasured because the public selector returns historical endpoints.
The sum-200 and sum-201 expectations are predictions from the historical
rules. We have no direct McGill observations for those two cases.

The workflow compiles the checker and runs
`"$GITHUB_WORKSPACE/verifier/target/debug/replay"` in the
prepared replay directory, where `replay` installs the original wheel. With the inclusive-threshold mutation the only
portable mismatch must be the end of the 200-count example, 4 instead of 0.
After we restore the wheel the two successful JSONL files must be identical.
Separately, we feed missing and trailing observations directly to the Rust
mono gate and require its specific error messages.

The resulting `gate_sha256` authenticates the compact JSON on the
`Five-sample gate` log line, including the final LF and excluding the label
and separator. It covers the input hashes, two faulty wheel digests, restoration
and three portable submission hashes. The version 1 receipt linked above
predates these additions. A newer verifier run on the development control
does not extend the coverage of that earlier qualification.

### Recover the synthetic submissions

We record the SHA-256 of the fixture manifest and the Rust sources for
decoding, validation and comparison in `portable_files_sha256`. We print
each JSONL row, including the header with the installed wheel digest. To check
`portable_jsonl_sha256`, we save the raw job log and remove the timestamp
and label from each line, preserving row order and one LF per row. We use
the manifest from the tested commit and select one replay at a time.
In a two-wheel job the published compatibility control is the second replay.

```sh
set -eu
gh api "repos/${repo:?owner/repo}/actions/jobs/${job:?replay job ID}/logs" --allow-escape-sequences > replay.log
rows=$(jq '[.stages[] | select(.stage=="boundary" or .stage=="calibration") | .cases[]] | length + 1' verification/fixtures.json)
replay=1
for name in original inclusive restored; do
  sed -n "s/^.*Z Portable JSONL $name //p" replay.log |
    sed -n "$(( (replay-1)*rows + 1 )),$(( replay*rows ))p" > "$name.jsonl"
  test "$(wc -l < "$name.jsonl")" -eq "$rows"
  head -1 "$name.jsonl" | jq -r .revision
  shasum -a 256 "$name.jsonl"
done
cmp original.jsonl restored.jsonl
```
