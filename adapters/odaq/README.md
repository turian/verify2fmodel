# Check the installed 2f scorer on real stereo audio

We ask whether an installed torch2fmodel wheel reproduces McGill’s original
program on real stereo recordings.
We reproduce the [ODAQ v1 and BSU selection](https://github.com/turian/verifyzimtohrli/blob/917b503ec04293dfcba449989b3929c828a42d9c/docs/odaq.md)
used in [the Zimtohrli study](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7726921328).
We thank Torcoli et al., Fraunhofer IIS and Netflix for [ODAQ](https://zenodo.org/records/10405774)
and Dick et al. for [the BSU addendum](https://zenodo.org/records/13377284).
We compare numerical outputs. Listening grades play no part in our verdict.

## Reproduce the check

For a synthetic check without recordings we dispatch the
[ODAQ workflow](../../.github/workflows/odaq.yml) with `wheel_only=true`,
`noncommercial_research=false` and `extend=false`. We run the Rust driver
[`replay_odaq`](replay.rs) with `--check-wheel-only` to check the installation,
scalar and batch calls, synthetic regrouping and rejection of altered observations.
The regrouping scores two lanes, then the third, and compares scalar with scalar
and batch with batch. It is our own grouping of three fixtures of one length,
so it says nothing about the study's batches or about mixed lengths.
A rejected comparison keeps its row position and both operands in the worker's
memory. Only the field name is printed. We write neither operand to disk or logs,
and they are gone when the process exits.
The synthetic check has no stage manifest, so it checks each schedule against
the sample counts that the observer reports.
On verifier PRs touching the installed replay or ODAQ code, the [archive
job](../../.github/workflows/verify-candidate.yml) runs the same synthetic
controls on the restored development wheel. This step needs no ODAQ audio.

For permitted noncommercial research we set `noncommercial_research=true`
and `wheel_only=false`. Each processed file inherits its
source terms, including noncommercial restrictions. We keep the original
credits and notices with the stage. The worker discards all recordings,
individual results, grades and traces. We publish only aggregate measurements.

By default, the workflow fetches the two 2024 cohorts from the verified public
Hugging Face mirror `turian/ODAQ-Collection` at full 40-character commit
`64f2f2e7f8bc43a788d534a6c95a1372eacccf3b` (tag `zenodo-23425817`, verified
signed out in [the mirror publication](https://github.com/turian/ODAQ/issues/5)).
Direct Zenodo downloads are disabled by default and never run automatically on
failure. A failed Hub check stops the run. To opt in to downloading the
original Zenodo archives instead, we pass `odaq_source=zenodo` explicitly (or
run `replay_odaq --acquire-zenodo` on a prepared worker). We can also select
another verified 40-character Hub commit through `odaq_source`.

The [shared reader](https://github.com/turian/torchzimtohrli/blob/5fbaf1bf30a3ecb42384e8ad6705c1fd4fd935ae/benchmarks/odaq_collection.py)
fetches 240 WAVs, 42 XML responses and two notices from the 2024 cohorts.
We check paths, file hashes and each cohort’s counts and sums before pooling.
We require the historical decoded manifest. Its ZIP hashes identify the
original releases. On the Hub path we log the dataset commit and both
source digests separately because we never download the ZIPs.

Before checking out repositories or contacting the Hub, the workflow rejects
any non-`zenodo` `odaq_source` that is not 40 lowercase hexadecimal characters
with `ODAQ acquisition failed: bad_revision`. Both acquisition paths run
through `replay_odaq` (`--acquire-hub` for Hub staging and `--acquire-zenodo`
for the original Zenodo archives). We write all reader and decoder stderr,
including FFmpeg diagnostics and Zenodo decoder output, to a fresh owner-only
`stage.stderr` file (`0600`) on the ephemeral worker. None of it reaches the
public job log. On stdout we forward only fixed aggregate progress and
SHA-256 lines. On failure we classify the private stderr in memory
and print only `ODAQ acquisition failed: <class>`, where `<class>` is
`bad_revision`, `download`, `inventory`, `decode` or `unknown`. We never
print member names or worker paths.

We pin the manifest SHA-256 independently from [the previous rollup](https://github.com/turian/verifyzimtohrli/actions/runs/49482834679/job/152330316932).
The pinned decoder performs the WAV to FLAC conversion and 48 kHz PCM16
decoding. We require every normalized sample to recover an exact int16
count. We reproduce the [development wheel](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7727091275)
and check its SHA-256 before installation. The comparison uses the installed
code outside the source tree. A change to any pinned bytes needs a new review.

The workflow pins two torch2fmodel checkouts separately. We use `product`
for the historical McGill tools and `observers/experiments/verification`
for the Python observers. `odaq.py` calls the installed wheel.
`odaq_original.py` runs the McGill driver. Both stream observations
over private pipes. Rust selects trials, applies the [comparison rules](checks.rs)
and writes the [aggregate receipt](receipt.rs) for a full candidate replay.

### What the installed wheel can see

We run the wheel in [a Bubblewrap sandbox](sandbox.rs), and we refuse to start
without one. Inside, it can read the staged waveforms, their reader, its own
Python environment and wheel, its observer, the score adapter and the
machine's `/usr`. All of these are read-only. What it writes elsewhere, such as
in `/tmp`, is private and ends with the sandbox. It has no network, no other
process and none of our environment variables except the expected version. The
stage manifest with the listener
ratings, any saved McGill answers and every directory that holds them stay
outside. We stop if a directory we would show contains the stage.

The original driver runs in a second process. Its interpreter starts without
site-packages, so it cannot import the wheel. Rust alone holds the expected
values and compares them.

The [isolation test](isolation_tests.rs) installs an altered wheel that scores
correctly only where it can see the manifest or the saved answers. It passes
outside the sandbox and must fail inside it, and the original wheel must pass.
The archive job runs this on synthetic stereo.

The wheel still reports its own intermediate decisions and the digest of its
installed files. The comparison with McGill covers the scores and the schedule.

For candidate runs we pin the [score adapter](https://github.com/turian/torch2fmodel/blob/f22e46423100923636dc121b35275674caaffcab/experiments/odaq/score_stage.py)
that imports `score_from_features` from `torch2fmodel.score`. The
[0.9.0 development checkout](https://github.com/turian/torch2fmodel/blob/491f4d35d0210c5cdd0daead2003980547bd8a46/experiments/odaq/score_stage.py)
uses a package-root alias absent from newer wheels. The
[synthetic candidate test](observer_control.rs) checks both drivers against
the same installed bytes. We keep the 0.9.0 standalone workflow and the
original release records at their historical pins.

In the audio pilot we check all 210 trial pairs in scalar and equal-length
batched mode and run four independent original-driver comparisons.
The [preregistration](https://github.com/turian/verify2fmodel/issues/30#issuecomment-7727462981)
fixes the pilot selection and tolerances. With `extend` enabled, the worker
continues after the pilot passes, reusing original-driver results only for
bit-identical decoded pairs. The final report accounts for 194 distinct
pairs, 22 distinct references and 210 trial entries. These recordings
have already been used in development.

We run pristine and observed McGill PQevalAudio Basic v1r0 in separate
Octave processes with the same compatibility adapter. We require exact
agreement of their two feature words. We compare both features, raw and clipped scores, bounds, warmup and
retained indices. On observed scalar and batch rows we also require
`clipped == raw.clamp(0.0, 100.0)` with non-negative zero (rejecting `-0.0`).
The [observer](https://github.com/turian/torch2fmodel/blob/7e606e1f1a0d11b3a67bdff795806cea9f3db9db/experiments/verification/odaq.py)
captures the batch retention and eligibility masks. We reconstruct both
read offsets from the reference plan and check its final padding. We infer
detection from finite retained probabilities in [0, 1] using a strict
threshold of 0.5. These checks leave the samples consumed by each stream
and the mask used inside the reducer unobserved.

For a complete 210-trial comparison we also report maximum absolute differences
within each source group (DE, LP, PE, SH, TM and UN). We count repeated PCM
pairs at their actual trial positions. Partial replays omit group maxima.
The aggregate candidate receipt keeps its original schema.

The [hosted offline checks](../../.github/workflows/boundaries.yml) exercise
input integrity, an exchange of PCM payloads under unchanged identifiers,
and mixed-group counts and errors. On a prepared worker we run
`cargo test --locked --offline --bin replay_odaq` for the comparison controls.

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
prepared directory, skip decoding. Otherwise set `ZIM` to a verifyzimtohrli
checkout containing the pinned commit, `READER` to the pinned shared reader
above and `STAGE` to a new directory on the worker. By default we fetch the
verified public Hub commit `64f2f2e7f8bc43a788d534a6c95a1372eacccf3b`
(`turian/ODAQ-Collection`) through `replay_odaq --acquire-hub`. Omitting
`--revision` uses that pinned commit. To choose another verified 40-character
commit, we pass `--revision "$REVISION"`.

```sh
set -eu
umask 077
decoder=$(mktemp)
trap 'rm -f "$decoder"' EXIT
git -C "$ZIM" show 12faae1e7a488eb3cf70db57c981eb1deab1786b:adapters/odaq/stage.py > "$decoder"
echo "dcbf68560cd6ca26b7708d0fd9627fc8000f79d5976092b5cfa94a7b3851d689  $decoder" | sha256sum -c -
echo "6fe39832b43b94cf38b684eff626a6ca160ee06c7a556dcda8b301aed2a690a6  $READER" | sha256sum -c -
cargo build --locked --bin check_stage --bin replay_odaq
target/debug/replay_odaq --acquire-hub "$READER" "$decoder" "$STAGE" "$STAGE.stderr"
```

To decode from a local copy of the original Zenodo archives instead (explicit
opt-in fallback), set `DATA` to the folder with both original archives and
replace the `--acquire-hub` call with `--acquire-zenodo`. The existing decoder
checks both ZIP hashes before opening the data.

```sh
target/debug/replay_odaq --acquire-zenodo "$decoder" "$DATA/ODAQ.zip" "$DATA/ODAQ_v1_BSU.zip" "$STAGE" "$STAGE.stderr"
```

We check the whole directory before a study. At replay time `replay_odaq`
runs `check_stage` from the same directory as the executable.

```sh
target/debug/check_stage "$STAGE"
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
[shared archive reader](../release/bundle.rs). We install the exact wheel from the archive
and compare its Python files with the installed modules before fetching any recordings.
We use the candidate’s dependency lock. The receipt’s `runtime.observer_revision`
identifies the historical `product` checkout. We recover the separate Python
observer pin from the workflow at the recorded verifier revision.

We require the full original-driver replay for the candidate. The job returns
`receipt_sha256` only after all 210 trial entries, 194 distinct PCM pairs and 22 references
pass. The Actions summary records the digest and an aggregate JSON record with both
archive hashes, source and verifier revisions, dataset and McGill hashes, runtime and maximum
errors. The digest covers the serialized JSON line, including its trailing LF. Audio,
individual scores and traces stay on the temporary worker. A standalone development run
keeps its original wheel and its choice of pilot or extended replay.
The [candidate acceptance criteria](https://github.com/turian/verify2fmodel/issues/54)
have their own issue.

## Timing the original driver

The hosted workflow keeps four workers. With an approved host and the same
authenticated candidate, locked environment and private working directory,
we can compare 16 and 24 single-threaded workers. We set OpenMP, MKL and
OpenBLAS to one thread before importing Torch. Each worker runs pristine
and instrumented Octave in sequence. We keep the pinned `reader.py` and
`extras/mcgill.tar.gz` in the working directory as in the
[hosted workflow](../../.github/workflows/odaq.yml). Outside Actions we export
`PYTHON` for the locked interpreter and `OBSERVERS` for the workflow’s
`observers` checkout. We set `VERIFY` and `PRODUCT` to the verifier and
historical product roots, `CANDIDATE` to the directory with the wheel and
`identity.json`, and `STAGE` to the shared private stage.

```sh
env -u EXTEND "$VERIFY/target/debug/replay_odaq" "$PRODUCT" --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 16 --timing-only
env -u EXTEND "$VERIFY/target/debug/replay_odaq" "$PRODUCT" --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 24 --timing-only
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

## Compare cold and warm runs in memory

For permitted noncommercial research we can test reuse on the pinned development
wheel in a single [standalone job](../../.github/workflows/odaq.yml).

```sh
gh workflow run odaq.yml -R turian/verify2fmodel --ref main -f noncommercial_research=true -f extend=true -f compare_reuse=true
```

We time both passes after installation and staging. The cold pass runs all
194 originals. Only after it passes do we encode the answers in memory using
the [offline format](answers.rs). The warm pass starts a new observer,
checks the wheel, stage, runtime and source again, and repeats both CPU
modes on all 210 trials. Four fresh McGill observations must match exactly
before we reuse the other 190. Both passes must independently meet the
normal tolerances. We also require identical CPU observations for every
trial and matching aggregate results. Look for `ODAQ parity only` and both
elapsed times in the successful job. The second pass can benefit from warm
system caches.

The in-memory digest checks the round trip within this process. The job
writes no answer file or qualification receipt.

## Reuse private McGill answers offline

In [one ODAQ comparison on torch2fmodel 0.9.1](https://github.com/turian/verify2fmodel/issues/94#issuecomment-7779785562),
reusing 190 McGill answers reduced the time after staging from 49 minutes
4 seconds to 10 minutes 48 seconds. All 210 scalar and batch observations
and the four fresh controls matched byte for byte. We ran the fresh pass
first on the same worker, so the second pass may benefit from warm caches.
[The 0.9.0 wheel](https://github.com/turian/verify2fmodel/issues/94#issuecomment-7779834389)
also passed with the same answers on a separate worker. We compared
aggregates across versions and individual observations within 0.9.1.

We require explicit permission for any retained copy and an expiry.
[Our private research approval](https://github.com/turian/verify2fmodel/issues/94#issuecomment-7776394089)
covers one owner-only application data directory on the launching laptop.
Keep the audio, original notices and answers together there. Approved
research workers may hold temporary copies only. Keep these files out
of Git, CI storage, public uploads and caches. Check the permissions
and expiry before use. Delete the retained copy by March 16, 2027 at
11:29 a.m. Eastern.

`make odaq-release` chooses from the files in `stage/`. It takes no option for this.

| In `stage/` | What we run | What we keep |
| --- | --- | --- |
| Neither file | All 194 McGill pairs | `mcgill-answers.json` and `mcgill-answers.sha256` in the output directory, with owner-only access |
| Both files, with the SHA-256 that [the runner](odaq_release.rs) names in `PINNED_ANSWERS_SHA256` | 4 fresh controls, then the 190 saved answers | Nothing new |
| Anything else | No trial. If the stage has the pinned answers but no `manifest.json`, we first download the recordings and then stop | Nothing |

We never save or reuse answers on GitHub Actions. From the expiry on we refuse the saved
file, and a run without one no longer saves its answers.

To adopt a set of answers, we review the passing fresh receipt of the run that saved them.
We commit that receipt under `results/mcgill-answers/` and set the pin in the same pull
request. A test requires both or neither. The pinned set comes from a run on the
published 0.9.9 archives.

We always recompute both CPU paths of the wheel for all 210 trials. Four fresh McGill
controls must equal their saved answers bit for bit before we use the other 190. We also
apply today's checks of a McGill result to each saved one.

### What the saved answers depend on

McGill's process starts without site-packages, so it cannot import PyTorch. It reads 18 files
besides the recordings and Octave. [`MCGILL_FILES`](receipt.rs) lists them with their SHA-256:

- `odaq_original.py`, which writes each pair as WAV files, starts Octave and returns the answers.
  It is the only one from the `observers/` checkout.
- 15 files from the historical `product/` checkout: the Octave scripts, our patch to McGill's
  source, and the code that reads Octave's output.
- McGill's archive and `reader.py`, from the stage's data directory.

[We copy the checkout files](driver.rs) to a private directory and run only the copies. A file
that is missing from the list stops the run, and so does one whose contents differ. CI starts
the driver from the listed files alone and checks that it needs each of them.

We therefore reuse answers when only the wheel, PyTorch, the `observers/` commit or our
comparison code changed. The receipt names the commits as information, and lists the 18
SHA-256s in `mcgill.files_sha256` whenever it names saved answers. We also require the same
value for everything else that we found can change them:

- The stage manifest, which also names the FFmpeg that decoded the audio, and the ordered pairs.
- The Python version, the worker count and the thread limits. We did not show that these
  have no effect, so we keep them.
- The Octave version, its arguments and its environment. Octave inherits nothing from the job.
  It gets [the variables that we set](guards.rs) and the four `TRACE_` variables that name
  each pair's files and mode.
- The SHA-256 of each library that computes or reads audio for Octave: its own two, FFTW, BLAS,
  LAPACK, the C mathematics library, `libsndfile`, and the `.oct` files that it has loaded.

We save nothing if one of these is missing from the record.

If we change one of the 18 files on purpose, we update its SHA-256 in the list, remove the
answers pin with its receipt, and run all 194 pairs again.

When one of these differs, we stop after the wheel check and before the trials, and name what
changed. A library update on the worker appears by file name. We bind Octave's own `.m`
scripts through its version alone, and do not list the other libraries that it loads, such as
the Fortran and C++ runtimes.

**The processor is recorded, not required.** The receipt names the CPU model that computed
the answers beside this run's. If a control differs, the message says whether the CPU model
changed. We have not measured whether the other 190 pairs agree between CPU types
(`UNMEASURED`), because only the four controls run again.

To run all 194 pairs fresh after any refusal, we take `mcgill-answers.json` and
`mcgill-answers.sha256` out of `stage/`. We report an integrity failure before we restart, and
we never repin a failed file.

### Run the replay directly

We need `bwrap` in `/usr/bin` or `/bin`, or its path in `COMPARATOR_BWRAP`.
Use the timing study setup with clean, pinned product and observer checkouts.
On the worker, set `DEVBOX_DATA_DIR` and `DEVBOX_OUT_DIR` to `$PWD`.
Check the complete manifest and payloads after transfer, even if the file count is
correct. We caught [a truncated payload](https://github.com/turian/verify2fmodel/issues/67)
this way.

```sh
EXTEND=true "$VERIFY/target/debug/replay_odaq" "$PRODUCT" --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 24 --save-answers
EXTEND=true "$VERIFY/target/debug/replay_odaq" "$PRODUCT" --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 24 --reuse-answers "$ANSWER_SHA256"
```

The first command writes `mcgill-answers.json` in the stage, or beside the receipt with
`--receipt-out`, and prints its SHA-256. We record that digest independently and set
`ANSWER_SHA256` from the record. Computing it from the file under test would defeat the check.

Without `--receipt-out`, these private noncommercial research modes emit no
release receipt. With `--receipt-out PATH` alongside `--candidate-dir DIR` and
`EXTEND=true`, `replay_odaq` emits a standalone verified `schema_version: 2`
`odaq.json` receipt and `odaq.sha256` digest without requiring
`GITHUB_STEP_SUMMARY` or `GITHUB_OUTPUT`. The same holds with `--save-answers`
or `--reuse-answers <SHA256>`, and for `make odaq-release` on an approved Linux
worker. Both `replay_odaq
--receipt-out` and `make odaq-release` observe `verifier_sha`, `observer_sha`,
and `historical_product_sha` strictly from clean git checkouts and refuse
asserted overrides. `--candidate-dir DIR` verifies either an unpacked
`qualified-dist` directory (`qualification.json`, `checksums.sha256`, sdist,
wheel, and `evidence.json` whenever declared) or a legacy `identity.json`
directory. We use the [same archive checks](../release/bundle.rs) in both
layouts, including wheel RECORD hashes, distribution metadata and agreement
on the metrics extra. We check the Python 3.15 dependency split and the
[GPU capability inventory](../../docs/gpu-sweep.md) and require identical
package files in both archives. Only a private legacy rehearsal can omit the sdist.
When CPU evidence accompanies the archives we validate the
[recorded observations](../release/cpu_evidence.rs). We still need an
independent record of the archive hashes to identify the approved build.

We report the checked manifest SHA-256 for every stage. A standalone replay
only reads the stage, so its dataset and revision are both `unknown`.
When `make odaq-release` completes a fresh Hub acquisition it records the
observed source in the final published receipt and recomputes its digest.
For an existing `STAGE_DIR` or `DEVBOX_DATA_DIR/stage` we retain `unknown`,
even if the caller specified a requested source or the candidate declared one.
The receipt records whether all 194 McGill pairs ran fresh
(`mcgill.provenance = "fresh"`) or whether 4 fresh Octave pilot controls
verified 190 reused pairs against a pinned `mcgill.answers_sha256`
(`mcgill.provenance = "reused"`). Beside each digest, `mcgill.answers_cpu_model` names the
processor that computed the answers. We check any emitted receipt offline with
[an independent set of receipt and release pins](../../docs/release.md#checking-a-standalone-receipt).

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
