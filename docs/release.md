# Verifier release runbook

We release a source tag and [cleared aggregates](https://github.com/turian/verify2fmodel/issues/3).
The [research paper](https://github.com/turian/verify2fmodel/issues/20) has a separate publication decision.
We use a verifier checkout with `origin` pointing to `turian/verify2fmodel`,
the [pinned Rust toolchain](../rust-toolchain.toml) and authenticated `gh`.
Run each block separately. Stop on a failed command.

## Qualify a verifier revision

Use the product release number for the verifier tag. Record the exact verifier
revision used by the original qualification even if we release a later source
snapshot. For [0.9.0](https://github.com/turian/torch2fmodel/tree/v0.9.0),
review [the release notes](release-0.9.0.md) and [the export inventory](provenance.md).

Set the version and date in `CITATION.cff`, run `make update-citation` on an approved worker
and merge. From a clean checkout of the reviewed main revision, find both hosted runs.

```sh
(
  set -eu
  ref=$(git rev-parse HEAD)
  changes=$(git status --porcelain)
  test -z "$changes"
  test "$ref" = "$(gh api repos/turian/verify2fmodel/commits/main --jq .sha)"
  echo "$ref"
  gh run list -R turian/verify2fmodel --branch main --commit "$ref" \
    --json workflowName,databaseId,attempt,headSha,event,status,conclusion,url
)
```

Save the printed SHA as `ref`. Record the URL, ID (`databaseId`) and attempt for the
boundary model push and the Rust gate extraction. Dispatch extraction once only if
missing. If registration is delayed, repeat the lookup. Keep the intended SHA even
if main moves during dispatch.

```sh
(
  set -eu
  test "${ref:?reviewed SHA}" = "$(gh api repos/turian/verify2fmodel/commits/main --jq .sha)"
  gh workflow run extraction.yml -R turian/verify2fmodel --ref main
)
```

## Resume the verifier checks

Set the variables from the saved record. We require both checks to pass at `ref`.
The reader returns PASS (0), FAIL (1), BLOCKED (2) or PENDING (3). Repeat the read
on PENDING. Review new evidence if the SHA or attempt changes.

```sh
(
  set -eu
  cargo run --locked --bin release -- --ref "$ref" --run "$suite_run" --attempt "$suite_attempt"
  cargo run --locked --bin release -- --scope extraction --ref "$ref" \
    --run "$extraction_run" --attempt "$extraction_attempt"
)
```

## Check the product’s installed wheel and sdist digest

The [product qualification job](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/docs/release.md)
calls our [synthetic replay](../adapters/release/README.md). We install the exact wheel
and check the sdist digest. Public qualification also requires the
[full candidate ODAQ receipt](../adapters/odaq/README.md#qualifying-a-release-candidate).
For new replays we take the Python observer revision from the `observers`
checkout in the [synthetic](../.github/workflows/verify-candidate.yml) or
[ODAQ](../.github/workflows/odaq.yml) workflow at the tested verifier commit.
Save the producer run and attempt, source and verifier SHAs, artifact ID, expiry and
SHA-256 digests of the ZIP, wheel, sdist and receipts in the
[product record](https://github.com/turian/torch2fmodel/issues/141).

```sh
(
  set -eu
  gh run view "$producer_run" -R turian/torch2fmodel --attempt "$producer_attempt" \
    --json headSha,attempt,url,conclusion,jobs
)
```

For [timing](https://github.com/turian/torch2fmodel/issues/244), reserve an approved dedicated
worker, record the workload, wheel hash, hardware, software and batch/chunk sizes, then confirm teardown.

## Reproduce the development-wheel research study

To read an existing study, substitute its saved SHA, run and attempt in this
[example](https://github.com/turian/verify2fmodel/actions/runs/49491634987/attempts/1).

```sh
cargo run --locked --bin release -- --scope odaq-full --ref 5ccaf2414549b6d84f10cae45512e2d865388735 \
  --run 49491634987 --attempt 1
```

A full PASS covers the pinned development wheel on 210 trials, 194 distinct pairs and
22 decoded references. Only the [pinned job](https://github.com/turian/verify2fmodel/actions/runs/49491634987/job/152359485312)
uses the CPU inventory for the reference count. New studies must also report it in
the McGill aggregates. Report installation, four-pair pilots and interrupted runs separately.

For a new authorized noncommercial [ODAQ study](../adapters/odaq/README.md), dispatch
once at the intended `study_ref`. Save the run ID and attempt. Export aggregates only.

```sh
(
  set -eu
  test "${study_ref:?study SHA}" = "$(gh api repos/turian/verify2fmodel/commits/main --jq .sha)"
  gh workflow run odaq.yml -R turian/verify2fmodel --ref main -f noncommercial_research=true -f extend=true
)
```

## Publish and verify the approved verifier snapshot

Set `tag` to the approved new version and `notes` to the reviewed aggregate Markdown file.
Cite any study under its own SHA and attempt. Recheck both verifier results before tagging.

```sh
(
  set -eu
  test -s "$notes"
  test -z "$(git status --porcelain)"
  test "$(git rev-parse HEAD)" = "$ref"
  cargo run --locked --bin citation -- --check --tag "${tag:?approved version}"
  cargo run --locked --bin release -- --ref "$ref" --run "$suite_run" --attempt "$suite_attempt"
  cargo run --locked --bin release -- --scope extraction --ref "$ref" \
    --run "$extraction_run" --attempt "$extraction_attempt"
  git tag -a "$tag" "$ref" -m "$tag"
  git push origin "refs/tags/$tag"
  git fetch origin "refs/tags/$tag"
  test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
  gh release create "$tag" -R turian/verify2fmodel --verify-tag --title "$tag" --notes-file "$notes"
)
```

After publication or an interruption, verify the remote tag and inspect the published
notes, date and assets. Resume only the missing step. Never replace an existing tag.

```sh
(
  set -eu
  git fetch origin "refs/tags/$tag"
  test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
  gh release view "$tag" -R turian/verify2fmodel --json url,tagName,isDraft,publishedAt,body,assets
)
```
