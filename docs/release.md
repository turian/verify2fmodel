# Release runbook

## Scope

We can deliver two different records. An **independent candidate receipt** identifies the exact `torch2fmodel` distributions we exercised and goes back to the product release owner. A **verification release** identifies a source revision of this Rust and Lean suite and the cleared aggregate results a reader can reproduce from it. The verifier is currently a development snapshot. Its release vehicle is a Git tag and GitHub Release. [Product qualification](https://github.com/turian/torch2fmodel/issues/140) · [Verification snapshot and publication scope](https://github.com/turian/verify2fmodel/issues/20)

## Prepare

1. Start from a clean verifier checkout. Record `git rev-parse HEAD`, the fixture manifest and profile, reference source hash and toolchain versions. Use the original McGill v1r0 observations for historical comparisons and identify publication-derived expectations separately.
2. For a product candidate, get the producer commit, Actions run and attempt, artifact ID, archive digest and SHA-256 of the wheel and sdist. Retain the generated evidence and checksum manifest. The filename `0.9.0` alone can identify several builds. [Development-wheel example](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7727091275)
3. For a verifier snapshot, assemble a table linking each proposed claim to its inputs, independent expectation, result, limitations and immutable run. Clear each item for redistribution before attaching it. Prepare the verifier version and release date in `CITATION.cff`, run `make update-citation` with the pinned uv and review the change before freezing the commit. [Artifact permissions](https://github.com/turian/verify2fmodel/issues/3) · [Citation procedure](omnibus.md#software-citation)

## Qualify the exact artifacts

**Routine correctness.** On pull requests and pushes to main, the shared GitHub-hosted Linux runner checks Rust fixtures, a changed threshold, the Lean statement and its weakened control, and the offline ODAQ comparator. From the clean revision, run `make verify` to read its hosted result. A release record needs a finished pass at the revision being cited. [Workflow and manual trigger](../.github/workflows/boundaries.yml)

**Product candidate.** The independent synthetic replay checks the producer’s named distributions and imports the installed wheel outside both checkouts. Its measured development control tested frame order, both unrounded features, raw and clipped scores, and rejection of an installed faulty scorer. The sdist digest identifies the supplied source archive; the product owns the clean build from that sdist. The reusable candidate handoff is tracked in the verifier and product PRs. Require a successful receipt for the actual producer artifact before reporting candidate coverage. [Verifier handoff](https://github.com/turian/verify2fmodel/pull/53) · [Producer handoff](https://github.com/turian/torch2fmodel/pull/235)

**ODAQ.** The existing manual workflow builds a pinned *development* wheel. For an explicitly authorized noncommercial study, run one of these from the verifier checkout. The full run includes the pilot, so one dispatch suffices.

```sh
# Installation only
gh workflow run odaq.yml --ref main -f wheel_only=true
# 210 CPU trial entries and four original-driver comparisons
gh workflow run odaq.yml --ref main -f noncommercial_research=true
# Extend the original-driver comparison to all 194 distinct decoded pairs
gh workflow run odaq.yml --ref main -f noncommercial_research=true -f extend=true
```

Record the run ID and actual verifier SHA. Preserve aggregate receipts only. Audio, individual results, grades and traces stay on the ephemeral worker. The exact-candidate ODAQ gate requires the opted-in producer artifact and a complete aggregate across 210 trial entries, 194 distinct pairs and 22 distinct references. A successful installation or four-pair pilot supports its own scope. [ODAQ procedure and credits](../adapters/odaq/README.md) · [Exact-candidate gate](https://github.com/turian/verify2fmodel/issues/54)

**Hardware and timing.** Record CPU or GPU model, precision, software versions, batch, chunk size and whether backward ran. Use a separately allocated benchmark run with saved inputs, warmup and synchronized GPU timings for performance claims. Shared hosted CI establishes correctness on its declared configuration. [Historical A100 benchmark](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929)

## Decide

For a candidate, return each executed gate with its artifact digest, result and first failing observation. Mark missing devices, derivatives or opted-in datasets unmeasured. A mandatory gate that failed, stopped early or tested different bytes holds that candidate. The product owner decides promotion. For the verifier snapshot, publish only claims a second reader can reproduce at the frozen revision, including scoped failures that the release documents. [Independent replay criteria](https://github.com/turian/verify2fmodel/issues/7)

## Publish and verify

For an approved verifier release, set `tag` to its version tag and `rev` to the reviewed, qualified full SHA. Prepare release notes identifying the verifier revision, product artifacts and aggregate receipt links. After the publication decision, create the GitHub Release draft at that SHA. Here `notes` is the reviewed Markdown file containing the aggregate results and links.

```sh
gh release create "$tag" --target "$rev" --draft --title "$tag" --notes-file "$notes"
gh release view "$tag" --json tagName,targetCommitish,isDraft,assets
gh release edit "$tag" --draft=false
```

Verify the published release from a clean checkout.

```sh
git fetch origin tag "$tag"
test "$(git rev-parse "$tag^{commit}")" = "$rev"
git switch --detach "$rev"
make verify
make cite
gh release view "$tag" --json tagName,isDraft,publishedAt,assets,url
```

Check that the release is published, its citation names the frozen revision and each advertised attachment matches its recorded SHA-256. Record the public release URL and aggregate run links on the release issue. The verifier publishes source and evidence through GitHub. The product owner publishes the Python distribution. This procedure has no crates.io or Reservoir publication step.
