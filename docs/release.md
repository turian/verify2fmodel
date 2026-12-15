# Verifier release runbook

We release a source tag and [cleared aggregates](https://github.com/turian/verify2fmodel/issues/3).
The [research paper](https://github.com/turian/verify2fmodel/issues/20) has a separate publication decision.
We use a verifier checkout with `origin` pointing to `turian/verify2fmodel`,
the [pinned Rust toolchain](../rust-toolchain.toml) and authenticated `gh`.
Run each block separately. Stop on a failed command.

## Coordinate the pair

We match the [Torch release](https://github.com/turian/torch2fmodel/blob/main/docs/release.md)
at `vX.Y.Z`. We publish the verifier as a GitHub Release with a Lake package
and a Cargo command installable from Git. We leave PyPI to Torch and keep
the Rust crates unpublished. See the [0.9.0 notes](release-0.9.0.md) for
consumer commands, measured limitations and the original qualification.

1. We update the root Cargo manifest and lock, Lake version, citation version
   and date, and `docs/release-X.Y.Z.md`. Run `make update-citation` on a
   worker. Check links to Torch, the exact archives and the evidence.
2. The agent coordinates hardware and any new measurements. Record the
   original verifier SHA, observer pin when applicable and product hashes.
   A newer verifier can add evidence for those bytes. A changed wheel needs
   fresh qualification. We keep older results under their original revisions.
3. We review the [export inventory](provenance.md) and merge the reviewed PR.
   We check both proof runs at the merged SHA. The approved Torch tag must
   exist before the public consumer check. We check its target against the
   qualified Torch commit before publishing either GitHub Release.

## Check the merged revision

Keep the variables in the same shell. Set `tag` to the proposed version.

```sh
set -eu
repo=turian/verify2fmodel
tag=v0.9.0
ref=$(git rev-parse HEAD)
test -z "$(git status --porcelain)"
test "$ref" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
gh run list -R "$repo" --branch main --commit "$ref" \
  --json workflowName,databaseId,attempt,headSha,event,status,conclusion,url
```

Wait for the boundary push and extraction. Dispatch `gh workflow run extraction.yml
-R "$repo" --ref main` once if extraction was filtered out. Save both IDs,
attempts and URLs. A missing or pending result leaves the release on hold.

```sh
test "$ref" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
gh workflow run check-release.yml -R "$repo" --ref main -f tag="$tag"
gh run list -R "$repo" -w check-release.yml --commit "$ref" \
  --json databaseId,displayTitle,attempt,headSha,url,status,conclusion
```

If registration takes time, repeat only the lookup. Set `check_run` to the
matching run ID. The [read-only check](../.github/workflows/check-release.yml)
checks the versions and both proof receipts, installs the public Git revision,
tests valid and deliberately wrong submissions, and builds a separate Lake
consumer at the same revision. It cannot tag or publish.

```sh
gh run watch "${check_run:?release check ID}" -R "$repo" --exit-status
gh run view "$check_run" -R "$repo" --log
```

Record the attempt and evidence links. If an attempt or revision changes,
review the new evidence. To inspect specific attempts on a worker, run

```sh
cargo run --locked --bin release -- --ref "$ref" --run "$suite_run" --attempt "$suite_attempt"
cargo run --locked --bin release -- --scope extraction --ref "$ref" \
  --run "$extraction_run" --attempt "$extraction_attempt"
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
22 decoded references, with 121,191 retained frames. We check all four error maxima
against the pinned budgets and reconcile the six conditions with the overall maxima
when reading new studies. Only the [pinned job](https://github.com/turian/verify2fmodel/actions/runs/49491634987/job/152359485312)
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

We require separate approval of the exact source export and release notes.
Confirm that the reviewed check still names this SHA, attempt and tag.
Set `torch_ref` to the original qualified product commit and `check_attempt`
to the reviewed release check attempt. Retain the two proof receipts.

```sh
(
  set -eu
  notes="docs/release-${tag#v}.md"
  test -s "$notes"
  test -z "$(git status --porcelain)"
  test "$(git rev-parse HEAD)" = "$ref"
  test "$ref" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
  test "$torch_ref" = "$(gh api "repos/turian/torch2fmodel/commits/refs/tags/$tag" --jq .sha)"
  test "$(gh api "repos/$repo/actions/runs/$check_run" \
    --jq '[.path,.display_title,.head_branch,.head_sha,.run_attempt,.conclusion] | join(" ")')" = \
    ".github/workflows/check-release.yml Check $tag at $ref main $ref $check_attempt success"
  TZ=UTC git tag -a "$tag" "$ref" -m "$tag"
  git push origin "refs/tags/$tag"
  git fetch origin "refs/tags/$tag"
  test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
  gh release create "$tag" -R "$repo" --verify-tag --title "$tag" --notes-file "$notes"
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
