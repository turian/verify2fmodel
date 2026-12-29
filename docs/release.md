# Verifier release runbook

We release a source tag and [cleared aggregates](https://github.com/turian/verify2fmodel/issues/3).
The [research paper](https://github.com/turian/verify2fmodel/issues/20) has a separate publication decision.
We use a verifier checkout with `origin` pointing to `turian/verify2fmodel`,
the [pinned Rust toolchain](../rust-toolchain.toml) and authenticated `gh`.
We run each block separately on a worker and stop on a failed command.

We check [GPU architecture coverage](gpu-sweep.md) separately from full
qualification. A partial replay cannot authorize a release.

## Coordinate the pair

We match the [Torch release](https://github.com/turian/torch2fmodel/blob/main/docs/release.md)
at `vX.Y.Z`. We publish the verifier as a GitHub Release with a Lake package
and a Cargo command installable from Git. We leave PyPI to Torch and keep
the Rust crates unpublished. See the [Git examples](../README.md#use-the-verifier)
and the [original 0.9.0 qualification](release-0.9.0.md).

1. We update the root Cargo manifest and lock, Lake version, citation version
   and date, README examples and links, and `docs/release-X.Y.Z.md` together.
   We run `make update-citation`. In the notes we use one source line per
   paragraph or list item, preserving code and intentional line breaks.
2. We keep each qualification under `results/torch2fmodel/X.Y.Z/` with its
   archive hashes, verifier SHA, observer revision when applicable and input
   coverage. A changed wheel needs fresh qualification. From the repository
   root we check the new and each historical record with
   `release --record-check results/torch2fmodel/X.Y.Z`. It verifies the listed
   digests, requires every attachment and requires each to name the manifest's
   candidate. It does not judge CUDA verdicts or whether a study is complete.
3. We compare the new CPU batch order, chunk sizes and frozen frame schedule
   with the [reviewed inputs](../adapters/release/cpu_evidence.rs). We update
   `LAYOUT_REVIEWED_FOR` with the candidate version even when we keep the same
   inputs. If the layout changes, we freeze the new expectations independently
   before qualification and test a matching record and a stale layout.
   We keep the [historical observations](../results/torch2fmodel) unchanged.
4. We review the [export inventory](provenance.md) and merge the reviewed PR.
   We assess historical extraction logs separately and omit logs and generated
   modules from the release.
   We check both proof runs at the merged SHA. We check the target of the
   Torch tag against the qualified Torch commit before publishing either
   GitHub Release.
5. **We publish in this order:** torch2fmodel's tag, then
   [our check on `main`](#check-the-merged-revision), then our own tag and release, then
   torch2fmodel's notes and its upload to PyPI. The check needs the first tag, so before
   that it fails at the step "Confirm the matching scorer tag exists".

## Rehearse the consumers before merging

On the proposed branch we set `tag` to the planned `vX.Y.Z` and run
`gh workflow run check-release.yml --ref "$(git branch --show-current)" -f tag="$tag"`.
We match the run titled `Rehearse $tag at $ref` to the pushed commit
(`ref=$(git rev-parse HEAD)`). We check the citation and install the Git
revision in fresh Cargo and Lake projects. We test the six window rows,
the changed start and both Lean examples. We run the pinned Lake update in a
clean source archive and require an unchanged root `lake-manifest.json`.
We keep the historical manifest
check and check the new one as soon as its directory exists.

This rehearsal leaves the paired tag, required qualification manifest and
both proof receipts to the merged check below. We replace the draft notes
with the reviewed qualification and link the new record before that check.

## Check the merged revision

We set `tag` to the proposed `vX.Y.Z` in the same shell throughout.
`v0.9.0` is already published.

```sh
repo=turian/verify2fmodel
ref=$(git rev-parse HEAD)
(
  set -eu
  test -n "${tag:?proposed tag}"
  test -z "$(git status --porcelain)"
  test "$ref" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
  gh run list -R "$repo" --branch main --commit "$ref" \
    --json workflowName,databaseId,attempt,headSha,event,status,conclusion,url
)
```

We wait for both proofs. If extraction was filtered out, we dispatch
`gh workflow run extraction.yml -R "$repo" --ref main` once.
We save each URL and set `suite_run` and `suite_attempt` from the boundary
push's `databaseId` and `attempt`, and `extraction_run` and `extraction_attempt`
from extraction. A missing or pending result leaves the release on hold.
When extraction also has a push run on this revision, the reader requires it to
pass too, even if `--run` names a manual run. We rerun a failed push run; a new
manual run does not replace it.

**We dispatch the next check only after torch2fmodel's `$tag` is public.**

```sh
(
  set -eu
  git ls-remote --exit-code https://github.com/turian/torch2fmodel.git "refs/tags/$tag"
  test "$ref" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
  gh workflow run check-release.yml -R "$repo" --ref main -f tag="$tag"
  gh run list -R "$repo" -w check-release.yml --commit "$ref" \
    --json databaseId,displayTitle,attempt,headSha,url,status,conclusion
)
```

If registration takes time, we repeat only the lookup. We set `check_run`
and `check_attempt` from the row titled `Check $tag at $ref`.
GitHub runs one of these checks per branch or tag at a time and keeps at most
one more waiting. On `main`, a third dispatch cancels the waiting one; off
`main`, a new dispatch also cancels the running one. If our row ends as
`cancelled`, we dispatch again and take `check_run` from the new row.
The [read-only check](../.github/workflows/check-release.yml)
checks the versions and both proof receipts (requiring the boundary workflow's Lake metadata and independent consumer import check), installs the public Git revision,
tests valid and deliberately wrong submissions, and builds a separate Lake
consumer at the same revision. It cannot tag or publish.

```sh
(
  set -eu
  gh run watch "$check_run" -R "$repo" --exit-status
  gh run view "$check_run" -R "$repo" --attempt "$check_attempt" --log
)
```

We match both proof URLs and attempts in the log to the saved runs.
If an attempt or revision changes, we review the new evidence.

## Check the product’s installed wheel and sdist digest

The [product qualification job](https://github.com/turian/torch2fmodel/blob/main/.github/workflows/release-qualification.yml)
calls our [synthetic replay](../adapters/release/README.md). We install the exact wheel
and check the sdist digest. Public qualification also requires the
[full candidate ODAQ receipt](../adapters/odaq/README.md#qualifying-a-release-candidate).
The [original 0.9.0 replay](https://github.com/turian/verify2fmodel/tree/ad8246a21c2c8f405012b760e1a99446313bfd60)
predates the release tag.

Before running a new release qualification (for example `0.9.10`), we land the
cross-repo prerequisites in three steps, strictly in order.

1. **Observer compatibility in torch2fmodel.** We confirm that the pinned
   `observers` checkout in [torch2fmodel](https://github.com/turian/torch2fmodel)
   works with the next candidate. If any observer change is required, we merge
   that reviewed commit to torch2fmodel `main` first. Four earlier updates matter here.
   At [`9d1aa538`](https://github.com/turian/torch2fmodel/commit/9d1aa538863a90aaac8ad196da80fe7e1642a872),
   `experiments/verification/installation.py` began accepting any strict
   `X.Y.Z` release pin from `TORCH2FMODEL_EXPECTED_VERSION`. At
   [`1be924f9`](https://github.com/turian/torch2fmodel/commit/1be924f9123d69a8c0b8a310e7c750f53eb7ef38),
   `observe.py`, `observe_gate.py`, `odaq.py`, and `test_observation.py` began
   importing internal helpers from `torch2fmodel` submodules, so the same
   observers work across both `0.9.x` and `1.0` wheels. At
   [`9e9c095e`](https://github.com/turian/torch2fmodel/commit/9e9c095ec128376321f7df752b5a6d07e679cd75),
   `observe_gate.py` began to look behind the decorator on
   `score_from_features`, so it still compares the installed `score.py` with
   the wheel now that the decorator lives in `_compile.py`. At
   [`904aae7d`](https://github.com/turian/torch2fmodel/commit/904aae7d8a3f5460416ad3545c662005d7a37809),
   `odaq_original.py` began to run the McGill driver in its own process,
   which `odaq.py` did before.
   We also verify the separate `product` checkout. Its
   [ODAQ score adapter](https://github.com/turian/torch2fmodel/blob/f22e46423100923636dc121b35275674caaffcab/experiments/odaq/score_stage.py)
   must import the scorer from `torch2fmodel.score` for candidates that
   omit the old top-level alias. We check both the old and new drivers
   with [a synthetic build](../adapters/odaq/observer_control.rs).
   We reproduce both pinned 0.9.4 archive digests and reject the pair as
   0.9.10. We export the [reviewed package snapshot](https://github.com/turian/torch2fmodel/tree/e36a2571092006c3a998815c5371b108b09e7c9d)
   with the split Torch requirements and GPU manifest. We change only the
   project version, check both runtime file hashes and build a 0.9.10 test
   pair. We replay synthetic inputs through both drivers. This
   checks the handoff and the imports. It cannot qualify release files.
2. **Candidate pin in verify2fmodel.** We update `CANDIDATE` in
   [bundle.rs](../adapters/release/bundle.rs) and `CANDIDATE_VERSION` in
   [candidate.rs](../adapters/odaq/candidate.rs). We bump
   `TORCH2FMODEL_EXPECTED_VERSION` for `turian/torch2fmodel` callers in both
   [verify-candidate.yml](../.github/workflows/verify-candidate.yml) and
   [odaq.yml](../.github/workflows/odaq.yml), keeping `0.9.0` for verify2fmodel’s
   historical controls and `0.9.5` for its published autograd and metric control.
   We also update the [GPU wheel version](../scripts/gpu_sweep/capabilities.rs)
   and review the CPU layout. Only the candidate and the releases that
   `splits_torch` in bundle.rs names may split their Torch requirements, so we add
   the outgoing candidate there. In
   [the synthetic build](../adapters/odaq/observer_control.rs) we pin a snapshot of the
   product and, in [odaq_release.rs](../adapters/odaq/odaq_release.rs), the digests of the
   bumped `pyproject.toml` and `uv.lock`. Neither file may then change in torch2fmodel before the
   build. If step 1 updated the observers, we pin the `observers`
   checkout in both workflows to that reviewed torch2fmodel commit. We merge that
   reviewed PR to verify2fmodel `main` before bumping `Cargo.toml`,
   `lakefile.toml`, or `CITATION.cff`.
3. **Product pin and qualification in torch2fmodel.** We pin both reusable
   workflow references in
   `torch2fmodel/.github/workflows/release-qualification.yml` to the reviewed
   verify2fmodel `main` SHA from step 2. `PINNED_OBSERVER_SHA` in its
   `scripts/publish_candidate.py` moves to our `observers` pin in the same change, or the
   publisher refuses the ODAQ receipt. We rehearse without corpus data for a
   [new archive handoff](https://github.com/turian/torch2fmodel/issues/276) and
   then run qualification on the bumped product candidate.

We take the Python observer revision from the `observers`
checkout in the [synthetic](../.github/workflows/verify-candidate.yml) or
[ODAQ](../.github/workflows/odaq.yml) workflow at the tested verifier commit.
We save the producer run and attempt, source and verifier SHAs, artifact ID, expiry and
SHA-256 digests of the ZIP, wheel, sdist and receipts in the
[product record](https://github.com/turian/torch2fmodel/issues/141).
This command shows the producer run's head SHA, attempt, URL, conclusion and jobs.

```sh
(
  set -eu
  gh run view "$producer_run" -R turian/torch2fmodel --attempt "$producer_attempt" \
    --json headSha,attempt,url,conclusion,jobs
)
```

Before installing a wheel, verify2fmodel checks its raw ZIP headers alongside
`zip` header-consistency validation in [bundle.rs](../adapters/release/bundle.rs).
The only ZIP flags we accept are the Deflate level (`0x0006`) and UTF-8 names (`0x0800`),
which a name that is not ASCII must have.
So we reject wheels whose entries set the data-descriptor flag (`0x0008`).
Current torch2fmodel wheel producers do not emit data descriptors, and
requiring populated local-header CRC and size fields keeps local and central
headers directly comparable. If a future wheel build backend starts streaming
entries with data descriptors, qualification fails closed with
`artifact members: unsupported or mismatched ZIP flags`.

Wheels and source archives must name each entry once, where a file and a directory
of the same name count as one. In a wheel, the version that each member and ZIP64
record needs, the disk numbers and the entry counts must hold the values we expect.
So must the gzip flags, level and system bytes, tar numbers and tar link names in a
source archive. A tar number may be left out with NULs but not with spaces.
An extended header needs an entry after it. If a future
build backend writes other values, qualification fails closed. For the end records, the
message is `duplicate or inconsistent ZIP entry` or comes from the ZIP library.

At each release, once the files are on PyPI, we add the new wheel and source archive to
`PUBLISHED` in [bundle.rs](../adapters/release/bundle.rs), raise the expected counts in
`every_published_archive_passes`, and add the version to the download loop in
[verify-candidate.yml](../.github/workflows/verify-candidate.yml).
We also move the checks of the published release to the new wheel: the pin in
[fixed_release.rs](../verification/fixed_release.rs), the steps in
[pinned-claims.yml](../.github/workflows/pinned-claims.yml) and
[metric-merge-transforms.yml](../.github/workflows/metric-merge-transforms.yml), and each sentence in
[reference-bugs.md](reference-bugs.md) that names the wheel we test in CI.

We also validate distribution dependency metadata in [bundle.rs](../adapters/release/bundle.rs)
for both wheel `METADATA` and sdist `PKG-INFO`, `pyproject.toml`, and `pyproject.toml.orig`.
From [0.9.6](https://github.com/turian/verify2fmodel/issues/410) on we require
Python 3.11 or later, Torch 2.8 or later below Python 3.15 and Torch 2.15 or
later from Python 3.15. Only the `metrics` extra adds `torchmetrics>=1.7`.
We require both `python_full_version` markers. We run the
[base GPU scan](gpu-sweep.md) on the candidate and compare every package
member with its source archive copy, including `gpu-capabilities.json`.
We keep the earlier dependency checks for the published controls.

For [timing](https://github.com/turian/torch2fmodel/issues/244), reserve an approved dedicated
worker, record the workload, wheel hash, hardware, software and batch/chunk sizes, then confirm teardown.

## Check the CUDA worker logs

We keep each [worker log](https://github.com/turian/torch2fmodel/blob/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1/experiments/cuda/modal_wheel.py) with its run metadata. We compare its SHA-256 with the recorded digest before applying it to that device's entry. We use a new output file for each entry.

```sh
printf '%s  %s\n' "$log_sha256" "$log" | sha256sum --check --strict
cargo run --locked --bin release -- --cuda-apply "$entry" "$log" > "$updated_entry"
```

The [gradient probe](https://github.com/turian/torch2fmodel/blob/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1/experiments/batch/probe_gradients.py#L39-L48) reports two different pairs of samples. We store the pair with the largest absolute error in the ADBB receipt. The pair with the largest excess over tolerance stays in the log, along with the two absolute peaks. When the log contains these diagnostics we require all three and check that the peaks bound the reported samples.

Each of the three gradient rows in the log also needs
[`ordinary_call`](https://github.com/turian/torch2fmodel/blob/17aa34191aa67fa0516f4dd1eb80c5671df5779a/experiments/batch/gradients.md):
one call with no stage replaced must give the observed score and the gradients of
the score and both features. The CUDA control that cuts the state between tiles
must change all three asymmetric gradients.
An older probe prints no such field and can still exit as expected, so we refuse its
log. The archived 0.9.5 and 0.9.6 records predate the field.

We keep `qualification.json` from the independently verified distribution beside
`cuda.json`. We run the same check as the [tag workflow](../.github/workflows/check-release.yml)
after combining the entries. From 0.9.7 on we require the structured
fields on every worker, including the A100-40GB summary. We bind the source and
wheel to the manifest and check eight distinct device configurations, the two-GPU
test, SASSEC score budgets, six native traces, the frozen mismatch coordinates
and each sustained and asymmetric gradient trial. We must review any change in
hardware, environment or observed failure pattern before updating these checks.

```sh
cargo run --locked --bin release -- --cuda-check "$receipt_dir/cuda.json" --require-structured
```

For [0.9.6](../results/torch2fmodel/0.9.6/README.md) we bind the new source
and wheel to their own device records. We observed a 72-SM A10 and two L40S
devices. The A10 and RTX PRO 6000 exchanged gradient failure counts relative
to the A10G and RTX PRO 6000 runs in 0.9.5. We check the exact observations
for each release separately. Both archives fail all eight comparisons.
For [0.9.7](../results/torch2fmodel/0.9.7/README.md) the L40S and B200 each gave
the other count, with the same coordinate and maximum as before. The A10 and
RTX PRO 6000 repeated their 0.9.6 counts. All eight comparisons fail again.
For [0.9.8](../results/torch2fmodel/0.9.8/README.md) all eight devices pass, and we
hold that archive to eight passes. The A10 reported 25,308,430,336 bytes of memory,
where every earlier A10 and A10G reported 23,707,451,392. The logs do not say why.
On a later release we accept either size for an A10 and only the smaller for an A10G.
For [0.9.9](../results/torch2fmodel/0.9.9/README.md) all eight devices pass again. Its
A10 row came from an A10G. Four earlier B300 runs received a card with a name that our
probe did not list, and stopped before any comparison.
For [0.9.10](../results/torch2fmodel/0.9.10/README.md) all eight devices pass too.
Its L40S reported 50,921,144,320 bytes of memory, a size that we accept for that record only.
On a later release we accept an A10G with 80 streaming multiprocessors or an
A10 with 72, and we reject crossed pairs. A failed sustained gradient must carry
a count observed on that model. The L40S, B200 and RTX PRO 6000 have each given
both across the archives.

We fill `multi_gpu_smoke` for a later release from the
[isolation probe](https://github.com/turian/torch2fmodel/blob/cd4a7f10062df3f80d324ef8402ac6cecd580112/experiments/cuda/modal_isolation.py),
which tests the qualified wheel on two L40S devices. We copy its `harness` commit
and `stray_allocation_rejected`, and set `checks.passing_tests` to its `tests`
count. We require at least 18 passing tests and none skipped. The probe prints no
platform, so we check none there.

The command audits evidence and reports the failure count. For example,
the [0.9.5 archive](../results/torch2fmodel/0.9.5/cuda.json) records **eight
failed configurations**. Where a consumer requires full CUDA parity, we add
`--require-passing`. That command exits unsuccessfully on that archive and
successfully on the [0.9.8 archive](../results/torch2fmodel/0.9.8/cuda.json). A
valid archive alone cannot establish training suitability. The
[T4 worker excerpt](../verification/cuda-t4-aggregates-0.9.5.txt) contains
nine public aggregate lines from the original log. We use it to reproduce
the archived ADBB, bilateral and frozen-case summaries. Its digest differs
from the complete worker log.

The [0.9.3 constant](../verification/constant-tables-receipt-0.9.3.json) and
[multi-GPU](../verification/multigpu-receipt-0.9.3.json) archives lack driver and
observer hashes. We check their recorded fields and retain that limitation.
In a [separate two-L4 run](../verification/l4-replay-0.9.5.json) we checked the
installed 0.9.5 wheel with the
[preflight](https://github.com/turian/torch2fmodel/blob/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1/tools/multigpu_audit.py) and
[device comparison](https://github.com/turian/torch2fmodel/blob/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1/tests/test_cuda_metric.py)
from that revision. We observed zero bitwise differences for each of 23
constants across CPU and each GPU and between the GPUs. This comparison
measures device agreement. The independent Rust calculation still covers
the original 16 tables.

The [candidate workflow](../.github/workflows/verify-candidate.yml) rechecks
the approved wheel digest before installing into a separate locked CPU runtime.
It replays detection, autograd and metric state with independent observer pins.
Verifier CI uses the published 0.9.5 wheel as the positive control. We update
the candidate version when preparing the paired release.

The same job checks scores and metric copies inside `torch.func.functionalize` on the
candidate. Verifier CI uses the published 0.9.8 wheel there, whose known failures the
claims excuse by its digest, and refuses the same answers from a wheel with another digest.

## Reproduce the development-wheel research study

To read an existing study, substitute its saved SHA, run and attempt in this
[example](https://github.com/turian/verify2fmodel/actions/runs/49491634987/attempts/1).

```sh
cargo run --locked --bin release -- --scope odaq-full --ref 5ccaf2414549b6d84f10cae45512e2d865388735 \
  --run 49491634987 --attempt 1
```

A full PASS covers the pinned development wheel on 210 trials, 194 distinct pairs and
22 decoded references, with 121,191 retained frames. We check all four error maxima
against the pinned budgets and reconcile the six conditions with the overall maxima
when reading new studies. Only the [pinned job](https://github.com/turian/verify2fmodel/actions/runs/49491634987/job/152359485312)
uses the CPU inventory for the reference count. New studies must also report it in
the McGill aggregates. Report installation, four-pair pilots and interrupted runs separately.

For a new authorized noncommercial [ODAQ study](../adapters/odaq/README.md), dispatch
once at the intended `study_ref`. By default, `odaq.yml` fetches the two 2024
cohorts from the verified public Hugging Face mirror `turian/ODAQ-Collection` at
commit `64f2f2e7f8bc43a788d534a6c95a1372eacccf3b` (tag `zenodo-23425817`).
Direct Zenodo downloads are disabled by default and require the explicit
opt-in `odaq_source=zenodo`.

On an approved 32-vCPU Linux worker outside GitHub Actions, we run
`make odaq-release`. On devbox we admit it with
`devbox run -provider hetzner -workload octave -cold -size 8xlarge -timeout 2h -data-in DIR -data-out NEW_DIR turian/verify2fmodel@<sha> -- make odaq-release`
([verify2fmodel#233](https://github.com/turian/verify2fmodel/issues/233)).
The target does the following.

- It refuses non-Linux hosts and missing `cargo` with `BLOCKED` (exit `2`).
- It builds the pinned verifier binaries directly from the clean checkout.
- It defaults to `WORKERS=32` and the pinned Hugging Face Hub commit
  `64f2f2e7f8bc43a788d534a6c95a1372eacccf3b` (`turian/ODAQ-Collection`).
- It verifies the staged candidate directory (`CANDIDATE_DIR` or
  `DEVBOX_DATA_DIR`) without requiring `GITHUB_*` variables or `gh api`. It
  accepts either an unpacked `qualified-dist` directory containing
  `qualification.json`, `checksums.sha256`, sdist and wheel, or a legacy
  `identity.json` directory.
- It refuses to overwrite an existing receipt in `OUT_DIR` (or `DEVBOX_OUT_DIR`).
- It writes the cleared canonical `schema_version: 2` receipt (`odaq.json` and
  `odaq.sha256`) into `OUT_DIR`.
- If a closed pipe or a full disk loses some of its output, it still verifies and
  publishes the receipt, then reports `FAIL` instead of `PASS`. `odaq_release`
  exits 4; `make` itself exits 2.

We configure the standalone `odaq_release` binary through the environment.
It accepts `-h` or `--help` for usage and rejects run arguments with exit 2.
We use an existing output directory on a filesystem that supports hard links.
Each file is linked into place without overwriting an existing name. If a later
file fails, we remove the files we just published. We keep other writers out
of this directory until the run finishes.

When we set a nonblank `STAGE_DIR`, we require a readable, nonempty directory
with a readable, nonempty regular `manifest.json`. We reject symlinks at
either location. A missing or invalid stage stops the run without a Hub
download. Without this override we check a staged manifest under
`DEVBOX_DATA_DIR/stage` when available, or acquire the pinned Hub inputs.
We resolve relative paths at the caller's working directory, following
directory symlinks before interpreting a subsequent `..`.

A fresh run saves McGill's answers in the output directory, and the next run
reuses them when we put them in `stage/` and their SHA-256 is pinned in the runner.
[The runbook](../adapters/odaq/README.md#reuse-private-mcgill-answers-offline) says what
they depend on. The answers are private and expire on March 16, 2027, so the output
directory must be inside the approved owner-only one. We publish only `odaq.json` and
`odaq.sha256` from it. When `GITHUB_ACTIONS` is present we neither save nor reuse answers.

Each standalone `odaq.json` receipt observes `verifier_sha`, `observer_sha`,
and `historical_product_sha` strictly from clean git checkouts. `odaq_release`, and
`replay_odaq` with `--receipt-out`, refuse to run when they were built from another commit
or from a modified tree. `check_stage` does not check its own build commit, so we rebuild
all three together. Caller-supplied
overrides and `qualification.json` fallbacks are never used. The receipt
contains no private audio, per-trial predictions, or host paths. It binds the
following values.

- The candidate source commit and both candidate archive filenames and SHA-256 digests.
- The staged manifest digest and the McGill archive digest.
- Explicit provenance (`fresh` 194-pair vs `reused` 4-fresh + 190-reused), with
  `answers_sha256`, `answers_cpu_model` and `files_sha256` for the saved answers.
- Runtime versions (`python`, `torch`, `octave`, `ffmpeg`, `workers`,
  `cpu_cores`, `cpu_model`).
- Full 210-trial / 194-pair / 22-reference / 121,191-frame coverage.
- Overall and per-condition error maxima and the budget verdict (`PASS`).
- Separate wall-clock timings (`setup_s`, `acquire_s`, `replay_s`, `cpu_s`,
  `mcgill_s`, `total_s`).

When this run acquires the Hub data we record its dataset and revision in the
published receipt. Otherwise both fields are `unknown`. The manifest identifies
the decoded audio but cannot establish whether a reused stage came from
Zenodo or the Hub. We use the digest from the final `odaq.sha256` in
`OUT_DIR`, since the intermediate replay cannot observe acquisition.

### Checking a standalone receipt

We can check structure, budgets and sidecar consistency offline with
`replay_odaq --verify-receipt odaq.json --receipt-sha256 odaq.sha256`.
It accepts only receipts from the current observer and driver pins, so it
refuses those of 0.9.8 and earlier. For 0.9.2 to 0.9.8, use the verifier commit
that the receipt names. Those of 0.9.0 and 0.9.1 are older than this command.
The result `VALID RECEIPT` alone cannot identify an approved build. To check
provenance, we obtain the expected values independently from the reviewed
release record and the trusted record of the qualification run.

```sh
replay_odaq --verify-receipt odaq.json --receipt-sha256 odaq.sha256 --expected-version "$VERSION" --expected-sha256 "$RECEIPT_SHA256" --expected-wheel-sha256 "$WHEEL_SHA256" --expected-source-sha "$SOURCE_SHA" --expected-verifier-sha "$VERIFIER_SHA" --devbox-run-receipt "$RUN_RECEIPT"
```

One author can write a receipt and supply all five matching pins, so the pins
alone do not show that anyone ran the job. For a devbox run we therefore also pass
`--devbox-run-receipt`. This is the JSON that `devbox run` saved, with its `.log`
beside it, copied from the machine that started the run. We require a passing
`make odaq-release` at the verifier commit whose log reports this receipt's
SHA-256. The second output line then says `devbox run record: MATCH
authenticated=no`. Without the option it says `NOT CHECKED`, as for a run on
Modal or GitHub Actions.

devbox signs neither file, so someone who writes all three can still forge a
match. `odaq.json` records no start time, finish time or host, so we cannot
compare those. Closing the gap needs a record signed by devbox
([verify2fmodel#237](https://github.com/turian/verify2fmodel/issues/237)).

We reject every mismatched pin, even when the receipt and sidecar agree.
We print `MATCHED ALL PINS` only with all five comparisons. Fewer pins
still give `VALID RECEIPT` on success. We use the verifier commit observed
during replay. A build workflow can reference a different verifier commit
in `candidate.qualification_verifier_sha`. Neither outcome authorizes
publication. The product checks its own release requirements separately.

A receipt relabelled consistently to another version is still a `VALID RECEIPT`
unless we give `--expected-version`. The boundary job compares each
schema 2 receipt under `results/torch2fmodel/` with the version in its directory name. It runs this reader on
receipts made with the current observer and driver. The 0.9.9 and 0.9.10 receipts are
the ones that we record for a release. The 0.9.5 and 0.9.6 receipts used observer
`1be924f9`, and those of 0.9.7 and 0.9.8 used `9e9c095e`. The McGill comparisons of
0.9.8 and 0.9.9 are fresh, because the run before each saved no answers.
The 0.9.9 run saved none either. [A later run on the published 0.9.9 files](../results/mcgill-answers/odaq.json)
did, and 0.9.10 is the first release that reuses them.

With `--receipt-out`, `--save-answers` and `--reuse-answers <SHA256>` runs can
emit a standalone `schema_version: 2` release receipt. `make odaq-release` passes one
of them according to the files in `stage/`. No release record saved
answers, and the 0.9.10 record is the first that reused them. Without `--receipt-out`, those private noncommercial research modes emit no
release receipt.

torch2fmodel accepts a `reused` receipt only with an earlier fresh one that names the same
answers. We keep that one in `results/mcgill-answers/`, because the receipt of a version we
already recorded cannot change. We read it with `--saved-answers`:

```sh
target/debug/replay_odaq --verify-receipt results/mcgill-answers/odaq.json \
  --receipt-sha256 results/mcgill-answers/odaq.sha256 --saved-answers
```

This accepts a fresh public run from another observer or product commit, if its
[McGill files](../adapters/odaq/README.md#what-the-saved-answers-depend-on) are the ones we use
now. **A new observer commit therefore needs no new full run unless one of those files
changed.** The refusal names the file. The reader then prints `VALID SAVED-ANSWERS RECEIPT`,
whatever other pins we give. Without the option, it still requires the pinned commits, as it
must for a release's own receipt.

Standalone `make odaq-release` has completed end to end on a 32-vCPU Ubuntu
24.04 Modal worker for `torch2fmodel 0.9.4` in `1,790.95 s`, with
`mcgill.provenance: "fresh"` and `verdict: "PASS"`. We committed the receipt at
[`results/torch2fmodel/0.9.4/odaq.json`](../results/torch2fmodel/0.9.4/odaq.json).
Release preflight verifies `odaq.json` directly since
[torch2fmodel#396](https://github.com/turian/torch2fmodel/pull/396) (merged,
tracked in [torch2fmodel#395](https://github.com/turian/torch2fmodel/issues/395)
and [torch2fmodel#393](https://github.com/turian/torch2fmodel/issues/393)).

### Check the tool versions before a long replay

We run `octave --version` on the worker first. It must match the
[McGill pins](../adapters/mcgill/pins.json), now 9.4.0. Ubuntu 24.04, including
the hosted workflow, installs 8.4.0. The replay itself accepts that version, so
the boundary job would reject the record only after the full comparison.

The receipt's FFmpeg version names the build that decoded the stage, not the one
on the worker. The pinned manifest digest covers it, so every stage we accept
reports 6.1.1. Decoding again with another FFmpeg changes the digest, and we
refuse that stage before the replay. A new decoder needs a new manifest pin.

### Stage the inputs for a devbox replay

The [octave profile](https://github.com/turian-2027/devbox/blob/6e9d3e99c66777d8fdb8ccbdc69363c3f7f4858e/workloads/octave.json)
provides the Debian Rust and Cargo 1.96.0 packages, FFmpeg, Octave and the
system Python. The replay also needs Debian's `bubblewrap` for
[the wheel's sandbox](../adapters/odaq/README.md#what-the-installed-wheel-can-see),
and stops at the wheel check without it. We use the profile's compiler pin for this measurement and
record its difference from the repository toolchain. The worker can reach
crates.io and PyPI. We supply the other inputs through `-data-in` with the
following directories and files.

- We put the authenticated candidate under `qualified-dist/` and the private
  stage under `stage/`, including its original notices. To reuse McGill's answers we add
  `mcgill-answers.json` and `mcgill-answers.sha256` to `stage/`. For a fresh comparison we
  leave both out. We keep this directory outside Git and Actions.
  [Before we rent the worker](#check-the-saved-answers-before-we-rent-a-worker) we check that these
  files are the pinned ones, because older ones stop the run only there.
- We stage the [pinned reader](https://github.com/turian/torchzimtohrli/blob/ece944926a161d2cd4dab900d4e70b8ee0d942d8/benchmarks/odaq.py)
  as `reader.py` and the [McGill archive](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz)
  as `extras/mcgill.tar.gz`. We use clean Git checkouts at the
  [pinned commits](../adapters/odaq/candidate.rs) under `product/`
  ([score adapter and McGill driver](https://github.com/turian/torch2fmodel/tree/f22e46423100923636dc121b35275674caaffcab))
  and `observers/` ([wheel observer](https://github.com/turian/torch2fmodel/tree/904aae7d8a3f5460416ad3545c662005d7a37809)).
  We retain Git metadata and use sparse checkouts of
  `/.gitignore` and `/experiments/` so the transfer contains no symlinks.
  The transfer copies files and omits empty directories, so we add a branch
  to keep `.git/refs` in it. [The commands](#make-the-two-sparse-checkouts) are below.
  We check the transferred commit and require a clean working tree.
- For 0.9.10 we copy `pyproject.toml` and `uv.lock` from the candidate
  commit into `candidate-runtime/`. Their digests bind the split requirements
  and the 0.9.10 version. We obtain the CPython 3.13 Linux x86_64 CPU wheel from this lock
  and verify its SHA-256 against `TORCH_SHA256` in the
  [runner](../adapters/odaq/odaq_release.rs). Its 191,815,667 bytes exceed
  the 128 MiB per-file transfer limit. We run
  `split -b 104857600 "$TORCH_WHEEL" "$DIR/candidate-runtime/torch.whl."`
  to supply `torch.whl.aa` and `torch.whl.ab`.

We verify both runtime files and the reassembled wheel on the worker.
We sync the locked transitive dependencies, then install the two local
wheels with required hashes, without an index. We check the installation
and run the synthetic controls before reading the stage. We keep the
[full replay result](https://github.com/turian/verify2fmodel/issues/362)
separate from a successful staging check.

#### Check the saved answers before we rent a worker

`DIR` is the staged directory. We run this in the clean verifier checkout that we will send. It
passes if `stage/` has neither file, or both with the pinned SHA-256.

```sh
(
  set -eu
  cd "${DIR:?staged directory}/stage"
  pin=$(grep -A1 '^const PINNED_ANSWERS_SHA256' "$OLDPWD/adapters/odaq/odaq_release.rs" |
    grep -Eo '[0-9a-f]{64}' || true)
  if test -e mcgill-answers.json || test -e mcgill-answers.sha256; then
    test "$(cat mcgill-answers.sha256)" = "${pin:?no pinned answers}  mcgill-answers.json"
    shasum -a 256 -c mcgill-answers.sha256
  fi
)
```

#### Make the two sparse checkouts

`DIR` is the absolute path of the staged directory, which holds no `product/` or `observers/` yet.

```sh
(
  set -eu
  checkout() {
    git init -q "${DIR:?staged directory}/$1"
    cd "$DIR/$1"
    git sparse-checkout set --no-cone /.gitignore /experiments/
    git fetch -q --depth 1 https://github.com/turian/torch2fmodel.git "$2"
    git checkout -q --detach FETCH_HEAD
    git branch qualification HEAD
    test "$(git rev-parse HEAD)" = "$2"
    test -z "$(git status --porcelain --untracked-files=all)"
    test -z "$(find . -type l)"
  }
  checkout product f22e46423100923636dc121b35275674caaffcab
  checkout observers 904aae7d8a3f5460416ad3545c662005d7a37809
)
```

### Hosted workflow

We keep the hosted `odaq.yml` workflow for manual and research runs. Its
`CANDIDATE_VERSION` is pinned to `0.9.10`. On Actions we save the run ID and
attempt and export aggregates only.

```sh
(
  set -eu
  test "${study_ref:?study SHA}" = "$(gh api repos/turian/verify2fmodel/commits/main --jq .sha)"
  gh workflow run odaq.yml -R turian/verify2fmodel --ref main -f noncommercial_research=true -f extend=true
)
```

To [measure reference reuse](../adapters/odaq/README.md#compare-cold-and-warm-runs-in-memory)
we run a separate standalone comparison. It cannot satisfy `odaq-full` or
replace the paired candidate receipt.

## Publish and verify the approved verifier snapshot

We require separate approval of the exact source export, annotated tag message
and GitHub Release notes. `docs/release-<version>.md` remains the in-repo
consumer guide checked by `citation --check`. `gh release create` publishes a
separate thematic changelog file (`release_notes`) that follows `AGENTS.md`.
`git tag -a` records notable release/verification speed highlights from
`tag_message`. We confirm that the reviewed check still names this SHA, attempt
and tag. We set `torch_ref` to the qualified product commit.
Immediately before tagging we recheck the UTC release date, both proof attempts
and the paired tag.

```sh
(
  set -eu
  guide="docs/release-${tag#v}.md"
  test -s "$guide"
  test -s "${release_notes:?reviewed thematic GitHub Release notes file}"
  test -s "${tag_message:?reviewed annotated tag message file}"
  test -z "$(git status --porcelain)"
  test "$(git rev-parse HEAD)" = "$ref"
  test "$ref" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
  rust=$(grep '^channel = ' rust-toolchain.toml | cut -d'"' -f2)
  rustc --version --verbose | grep -Fx "release: $rust"
  cargo run --locked --bin citation -- --check --tag "$tag"
  cargo run --locked --bin release -- --ref "$ref" --run "$suite_run" --attempt "$suite_attempt"
  cargo run --locked --bin release -- --scope extraction --ref "$ref" \
    --run "$extraction_run" --attempt "$extraction_attempt"
  grep -Fx "date-released: \"$(date -u +%F)\"" CITATION.cff
  test "$torch_ref" = "$(gh api "repos/turian/torch2fmodel/commits/refs/tags/$tag" --jq .sha)"
  test "$(gh api "repos/$repo/actions/runs/$check_run" \
    --jq '[.path,.display_title,.head_branch,.head_sha,.run_attempt,.conclusion] | join(" ")')" = \
    ".github/workflows/check-release.yml Check $tag at $ref main $ref $check_attempt success"
  TZ=UTC git tag -a "$tag" "$ref" --cleanup=whitespace -F "$tag_message"
  git push origin "refs/tags/$tag"
  git fetch origin "refs/tags/$tag"
  test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
  gh release create "$tag" -R "$repo" --verify-tag --title "$tag" --notes-file "$release_notes"
)
```

After publication or an interruption we verify the remote tag, date and assets.
We resume only the missing step and never replace an existing tag.

```sh
(
  set -eu
  git fetch origin "refs/tags/$tag"
  test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
  gh release view "$tag" -R turian/verify2fmodel --json url,tagName,isDraft,publishedAt,body,assets
)
```

## Check the public tag

We compare the rendered GitHub Release with the reviewed thematic release notes,
including line breaks, paired release link, verification summary, qualified
product hashes and changelog link. We verify that the in-repo consumer guide
(`docs/release-<version>.md`) stays aligned with the tag. We dispatch
`gh workflow run check-release.yml -R "$repo" --ref "$tag" -f tag="$tag" -f published_sha="$ref"`
from the release tag so that the example text and toolchain pins match. The job
refuses any other checkout. To replay an older tag with the examples and pins of
a later ref, we set `--ref` to that ref, add `-f later_checkout=true` and record
that choice with the run.
We record the run titled `Published $tag at $ref` and its attempt.
Outside both checkouts on a fresh worker, the job repeats the [Cargo install and Lake dependency](../README.md#use-the-verifier)
using the public tag. We check the [valid and altered JSONL](omnibus.md#try-a-window-submission)
and build [both threshold proofs](omnibus.md#check-the-threshold-in-lean) in a
separate Lake project. We compare `git -C .lake/packages/verify2fmodel rev-parse HEAD`
with `$ref` and record the resolved revision and outcomes separately from the
pre-tag rehearsal.
