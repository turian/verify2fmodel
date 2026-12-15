# Check the installed 2f scorer on real stereo audio

We reproduce the [ODAQ v1 and BSU selection](https://github.com/turian/verifyzimtohrli/blob/917b503ec04293dfcba449989b3929c828a42d9c/docs/odaq.md)
used in [the Zimtohrli study](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7726921328).
We thank Torcoli et al., Fraunhofer IIS and Netflix for [ODAQ](https://zenodo.org/records/10405774)
and Dick et al. for [the BSU addendum](https://zenodo.org/records/13377284).
We compare numerical outputs. Listening grades play no part in our verdict.

## Reproduce the check

Run the [ODAQ workflow](../../.github/workflows/odaq.yml) manually for
permitted noncommercial research only. Each processed file inherits its
source terms, including noncommercial restrictions. We keep the original
credits and notices with the stage. The worker discards all recordings,
individual results, grades and traces. We publish only aggregate measurements.

We pin the manifest SHA-256 independently from [the previous rollup](https://github.com/turian/verifyzimtohrli/actions/runs/49482834679/job/152330316932).
The pinned decoder performs the WAV to FLAC conversion and 48 kHz PCM16
decoding. We require every normalized sample to recover an exact int16
count. We reproduce the [development wheel](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7727091275)
and check its SHA-256 before installation. The comparison uses the installed
code outside the source tree. A change to any pinned bytes needs a new review.

The default run checks all 210 trial pairs in scalar and equal-length
batched mode and runs four independent original-driver comparisons.
The [preregistration](https://github.com/turian/verify2fmodel/issues/30#issuecomment-7727462981)
fixes the pilot selection and tolerances. With `extend` enabled, the worker
continues after the pilot passes, reusing original-driver results only for
bit-identical decoded pairs. The final report accounts for 194 distinct
pairs, 22 distinct references and 210 trial entries. These recordings
have already been used in development.

We run pristine and observed McGill PQevalAudio Basic v1r0 in separate
Octave processes with the same compatibility adapter. We require exact
agreement of their two feature words. We compare the installed scorer’s
bounds, retained frames, reads, warmup, EOF padding, detection masks and
clipping decisions, plus both features and both scores. We derive padding
from the original read coordinates and file length. For a complete 210-trial comparison we also report maximum absolute differences
within each source group (DE, LP, PE, SH, TM and UN). We count repeated PCM
pairs at their actual trial positions. Partial replays omit group maxima.
The aggregate candidate receipt keeps its original schema.

The [hosted offline checks](../../.github/workflows/boundaries.yml) exercise
input integrity, an exchange of PCM payloads under unchanged identifiers,
and mixed-group counts and errors. The wheel-only check exercises the actual
scorer on synthetic inputs.

## Reuse private inputs offline

The [audio archive](https://zenodo.org/records/10405774) supplies the recordings.
The [BSU addendum](https://zenodo.org/records/13377284) supplies 16 more listeners’
ratings of those recordings. We use both to reproduce the frozen inventory.
The waveform scorer never sees a rating.

| Publisher file | SHA-256 |
| --- | --- |
| `ODAQ.zip` | `ef9004e2bce5876c6c8b1f44e211d9d9f9400fb736b17ddc7a649b40a50cd025` |
| `ODAQ_v1_BSU.zip` | `edae1cb0fa50f5931b71749cddd5096bf50484c21a89d00a3b1263337f30d4e9` |

Use private storage outside the checkout for permitted research. With a
prepared directory, skip decoding. Otherwise set `DATA` to the folder with
both original archives, `ZIM` to a verifyzimtohrli checkout containing the
pinned commit and `STAGE` to a new directory on the worker. The existing
decoder checks both ZIP hashes before opening the data.

```sh
set -eu
umask 077
decoder=$(mktemp)
trap 'rm -f "$decoder"' EXIT
git -C "$ZIM" show 917b503ec04293dfcba449989b3929c828a42d9c:adapters/odaq/stage.py > "$decoder"
echo "bc670a4788caaf0b81de3788fde2794a0ece854aa354fc31cb07424bfdcac24d  $decoder" | sha256sum -c -
python3 -I "$decoder" "$DATA/ODAQ.zip" "$DATA/ODAQ_v1_BSU.zip" "$STAGE"
```

Before reserving compute and again on the scoring worker, check the whole
directory with Python 3.11 or newer. Set `VERIFY` to this repository.

```sh
python3 -I "$VERIFY/adapters/odaq/check_stage.py" "$STAGE"
```

We check the pinned manifest, size and SHA-256 of every distinct PCM file
and the SHA-256 of both original license notices against the [source inventory](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925).
This checks inputs only.
Keep the directory private, preserve the notices and remove temporary copies
after use. We never upload it to Actions caches or artifacts.

## Qualifying a release candidate

We also expose this workflow to the [product qualification build](https://github.com/turian/torch2fmodel/pull/235)
as a separate, opt-in job. The caller pins both verifier workflows to the same commit, enables
permitted noncommercial research and passes its source revision, run ID and attempt,
artifact ID, ZIP digest and both distribution hashes. We check that handoff with the
[shared archive reader](../release/bundle.py). We install the exact wheel from the archive
and compare its Python files with the installed modules before fetching any recordings.
The observer and numerical environment stay at the development study’s separate pins.

We require the full original-driver replay for the candidate. The job returns
`receipt_sha256` only after all 210 trial entries, 194 distinct PCM pairs and 22 references
pass. The Actions summary records the digest and an aggregate JSON record with both
archive hashes, source and verifier revisions, dataset and McGill hashes, runtime and maximum
errors. The digest covers the serialized JSON line, including its trailing LF. Audio,
individual scores and traces stay on the temporary worker. A standalone development run
keeps its original wheel and its choice of pilot or extended replay.
[Candidate acceptance criteria](https://github.com/turian/verify2fmodel/issues/54)

## Timing the original driver

The hosted workflow keeps four workers. With an approved host and the same
authenticated candidate, locked environment and private working directory,
we can compare 16 and 24 single-threaded workers. We set OpenMP, MKL and
OpenBLAS to one thread before importing Torch. Each worker runs pristine
and instrumented Octave in sequence. We keep the pinned `reader.py` and
`extras/mcgill.tar.gz` in the working directory as in the
[hosted workflow](../../.github/workflows/odaq.yml). The stage defaults
to `./stage`. An explicit path lets both runs use the same files.

```sh
env -u EXTEND "$PYTHON" -I "$VERIFY/adapters/odaq/replay.py" "$PRODUCT" --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 16 --timing-only
env -u EXTEND "$PYTHON" -I "$VERIFY/adapters/odaq/replay.py" "$PRODUCT" --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 24 --timing-only
```

We keep the [prespecified selection](https://github.com/turian/verify2fmodel/issues/32#issuecomment-7732379364)
fixed. We check 52 pairs on both CPU paths and require the four original
pilot comparisons to pass. We time the 48 remaining McGill comparisons
in groups of the requested size. The `ODAQ TIMING ONLY` line reports
the selection digest, elapsed seconds and throughput. Compare only
matching selections, wheel hashes and environments. The second run
may benefit from warm caches. Timing writes no release summary or output.
For a full replay we omit `--timing-only`, set `EXTEND=true` and preserve
the normal candidate handoff and output paths. We repeat the entire study.

## When will the replay finish?

Open the live Actions log and expand the replay step. We print the count,
elapsed time, estimated time remaining and UTC finish after each completed
group. GitHub can withhold the downloadable log until the job ends.

The first estimate covers the **210 CPU trials**. We scale elapsed time by
the number of samples left. Four original McGill comparisons run alongside
these trials. Once the pilot passes, the **McGill pairs** estimate starts
at 4 of 194 and covers the remaining reference work. We time only the new
groups and weight each by its longest recording, since up to four run in
parallel. Early estimates can move as the workload changes. The last group
still needs the final aggregate check before we can report a pass.

## Can we reuse the original answers?

The [development study](https://github.com/turian/verify2fmodel/actions/runs/49491634987/job/152359485312)
spent 11m53s on CPU scoring and four concurrent original comparisons, then
3h42m10s running Octave for the other 190 distinct pairs. We can test a
changed wheel against all 210 trials without repeating those 190 calls.

This [offline experiment](https://github.com/turian/verify2fmodel/issues/94)
requires permission to retain individual reference observations in the private
stage. The file includes discrete frame decisions, feature values and scores.
We have only tested synthetic records. Neither option runs on GitHub Actions
or emits a release receipt. Ordinary jobs still discard the observations.

With the same prepared inputs and environment as the full study, we can add
one option to the replay command. We keep the historical product checkout
fixed and change only the authenticated candidate directory between runs.

```sh
EXTEND=true "$PYTHON" -I "$VERIFY/adapters/odaq/replay.py" "$PRODUCT" \
  --stage "$STAGE" --candidate-dir "$FIRST" --save-answers
EXTEND=true "$PYTHON" -I "$VERIFY/adapters/odaq/replay.py" "$PRODUCT" \
  --stage "$STAGE" --candidate-dir "$NEXT" --reuse-answers "${REVIEWED_SHA256:?}"
```

Before scoring we require a clean historical checkout. We reject an existing
save destination and verify any reused answers against the trusted digest,
source and complete inventory.

The first run writes `mcgill-answers.json` once after all comparisons pass.
We take its digest from the independently reviewed first run. Computing a
new digest from the file at reuse time would accept substituted answers.
We require the four fresh answers to agree exactly. A mismatch stops the run.
We still compare both current CPU modes, including the repeated trial rows.
We remove the private file with the stage when the retention period ends.
