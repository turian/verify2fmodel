# Verifier release runbook

## Scope

Use authenticated `gh` and Python 3. We return wheel/sdist receipts to the producer. A verifier release is a source tag plus cleared aggregates. [Product handoff](../adapters/release/README.md) · [Research release](https://github.com/turian/verify2fmodel/issues/20)

## Prepare

For a verifier release, set its version/date in `CITATION.cff`, run `make update-citation`, then merge before recording the revision.
```sh
ref=$(git rev-parse HEAD)                         # clean verifier checkout of merged main
python3 scripts/release.py --ref "$ref"           # shared hosted CPU boundary and offline checks
gh workflow run extraction.yml --ref main          # if this SHA lacks its required extraction run
make verify-extraction                            # wait for its separate Rust-to-Lean result
```
For timing, obtain a dedicated CPU/GPU worker within the approved budget. Record the workload, wheel hash, device, software and batch/chunk sizes and release the worker after the run. [Hardware handoff](https://github.com/turian/torch2fmodel/issues/244)

## Qualify the exact artifacts

```sh
python3 scripts/release.py --ref "$ref" --run "$run"  # resume a specific verifier CI run
gh workflow run odaq.yml --ref main -f noncommercial_research=true -f extend=true
python3 scripts/release.py --ref "$study_ref" --run "$study_run" --scope odaq-full
```
Start ODAQ once for authorized noncommercial research. Save the run ID and executed SHA. Full means 210 trials, 194 distinct pairs and 22 references. Wheel-only and four-pair pilots have narrower scope. Export aggregates only. [Study](../adapters/odaq/README.md)
For candidate handoff, save producer run/attempt, source/verifier SHAs, artifact ID and archive, wheel, sdist and receipt digests. Use the [synthetic replay](../.github/workflows/verify-candidate.yml) and [opt-in candidate ODAQ gate](../adapters/odaq/README.md). The suite result covers verifier checks only. A full standalone ODAQ PASS covers the pinned development wheel.

## Decide

0 PASS, 1 FAIL, 2 BLOCKED, 3 PENDING. Save each workflow’s run ID and executed SHA. If a dispatch is still registering, retry its read. Resume from those IDs. Hold any claim with missing or failed evidence.

## Publish and verify

Use the approved new version for `tag`, the reviewed aggregate Markdown file for `notes`, and the suite’s merged SHA and run ID for `ref` and `run`. Cite ODAQ under its own `study_ref` and `study_run`.
```sh
set -eu
python3 scripts/release.py --ref "$ref" --run "$run"
git tag -a "$tag" "$ref" -m "$tag"
git push origin "refs/tags/$tag"
git fetch origin "refs/tags/$tag"
test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$ref"
gh release create "$tag" --verify-tag --title "$tag" --notes-file "$notes"
gh release view "$tag" --json url,isDraft,publishedAt,assets
```
