# Verifier release runbook

## Scope

We return independent receipts for exact `torch2fmodel` wheel/sdist bytes. Our own release is a Git tag with citable source and cleared aggregate results. [Product handoff](https://github.com/turian/verify2fmodel/pull/53) · [Research release](https://github.com/turian/verify2fmodel/issues/20)

## Prepare

```sh
ref=$(git rev-parse HEAD)                         # clean verifier checkout of merged main
python3 scripts/release.py --ref "$ref"           # shared hosted CPU correctness CI
```
For a dedicated performance run, get permission and budget before acquiring a CPU or GPU worker. Save the workload, wheel hash, device, runtime, precision and batch/chunk sizes, then release the worker. [Hardware handoff](https://github.com/turian/torch2fmodel/issues/244)

## Qualify the exact artifacts

```sh
python3 scripts/release.py --ref "$ref" --run "$run"  # resume a specific verifier CI run
gh workflow run odaq.yml --ref main -f noncommercial_research=true -f extend=true
python3 scripts/release.py --ref "$study_ref" --run "$study_run" --scope odaq-full
```
Dispatch ODAQ once, with explicit noncommercial research authorization. Save its run ID and executed verifier SHA to resume. Full development-wheel coverage requires 210 trials, 194 distinct pairs and 22 references. Wheel-only and four-pair pilot runs cannot qualify it. Keep audio, grades and individual outcomes on the ephemeral worker. [Study](../adapters/odaq/README.md)
For a product candidate, hand the producer run, attempt, source and verifier SHAs, artifact ID, archive/wheel/sdist digests and returned receipt digest to the product owner. Use the [independent synthetic gate](https://github.com/turian/verify2fmodel/pull/53) and [opt-in full candidate ODAQ gate](https://github.com/turian/verify2fmodel/issues/54). A suite pass covers verifier code only.

## Decide

The reader exits 0 PASS, 1 FAIL, 2 BLOCKED or 3 PENDING. Save its URL and exact SHA. Resume pending work with the same IDs. Hold the relevant claim on failure, missing evidence, changed artifacts or untested hardware.

## Publish and verify

After the verification-release decision, set its own version and date in `CITATION.cff`, run `make update-citation` before merging, and qualify that merged revision. Set `tag` to the approved new version tag and `notes` to the reviewed aggregate release notes.
```sh
set -eu
python3 scripts/release.py --ref "$ref" --run "$run"
git tag -a "$tag" "$ref" -m "$tag" && git push origin "refs/tags/$tag"
gh release create "$tag" --verify-tag --title "$tag" --notes-file "$notes"
git fetch origin "refs/tags/$tag" && test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
gh release view "$tag" --json url,isDraft,publishedAt,assets
```
