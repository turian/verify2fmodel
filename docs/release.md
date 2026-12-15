# Verifier release runbook

## Scope

We return wheel/sdist receipts to the producer. A verifier release is a source tag plus cleared aggregates. [Product handoff](../adapters/release/README.md) · [Research release](https://github.com/turian/verify2fmodel/issues/20)

## Prepare

```sh
ref=$(git rev-parse HEAD)                         # clean verifier checkout of merged main
python3 scripts/release.py --ref "$ref"           # shared hosted CPU boundary and offline checks
make verify-extraction                            # separate hosted Rust-to-Lean claim
```
For timing, obtain a dedicated CPU/GPU worker within the approved budget. Record the workload, wheel hash, device, software and batch/chunk sizes and release the worker after the run. [Hardware handoff](https://github.com/turian/torch2fmodel/issues/244)

## Qualify the exact artifacts

```sh
python3 scripts/release.py --ref "$ref" --run "$run"  # resume a specific verifier CI run
gh workflow run odaq.yml --ref main -f noncommercial_research=true -f extend=true
python3 scripts/release.py --ref "$study_ref" --run "$study_run" --scope odaq-full
```
Start ODAQ once for authorized noncommercial research. Save the run ID and executed SHA. Full means 210 trials, 194 distinct pairs and 22 references. Wheel-only and four-pair pilots have narrower scope. Export aggregates only. [Study](../adapters/odaq/README.md)
For candidate handoff, save producer run/attempt, source/verifier SHAs, artifact ID and archive, wheel, sdist and receipt digests. Use the [synthetic replay](../.github/workflows/verify-candidate.yml) and [opt-in candidate ODAQ gate](https://github.com/turian/verify2fmodel/issues/54). The suite result covers verifier code only.

## Decide

0 PASS, 1 FAIL, 2 BLOCKED, 3 PENDING. Save the URL and SHA. Resume with the same IDs. Hold the claim on failure, missing evidence, changed bytes or untested hardware.

## Publish and verify

Before merging, set the suite version/date in `CITATION.cff` and run `make update-citation`. On approval, use the qualified merged revision, new tag and reviewed aggregate notes.
```sh
set -eu
python3 scripts/release.py --ref "$ref" --run "$run"
git tag -a "$tag" "$ref" -m "$tag" && git push origin "refs/tags/$tag"
gh release create "$tag" --verify-tag --title "$tag" --notes-file "$notes"
git fetch origin "refs/tags/$tag" && test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
gh release view "$tag" --json url,isDraft,publishedAt,assets
```
