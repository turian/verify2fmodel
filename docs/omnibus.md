# Research guide

Start with the [verification roadmap](https://github.com/turian/verify2fmodel/issues/1) for the current scope and
the [product release tracker](https://github.com/turian/torch2fmodel/issues/138) for the installation and release gates.
Our [release runbook](release.md) links the product’s exact-artifact gates and qualifies citable verifier snapshots.
The issue links below connect each task to its original observations.

## Reproduce a result

| Task | Where to start |
| --- | --- |
| Set up the Rust workspace and Lean toolchain | [Workspace and CI](https://github.com/turian/verify2fmodel/issues/2) and [Source and artifact permissions](https://github.com/turian/verify2fmodel/issues/3) |
| Inspect a discrete claim | [Extraction and mutation replay](https://github.com/turian/verify2fmodel/issues/4) and [Historical upper endpoint](https://github.com/turian/verify2fmodel/issues/5) |
| Compare another implementation | [Portable fixtures](https://github.com/turian/verify2fmodel/issues/6) and [Revision-specific comparisons](https://github.com/turian/verify2fmodel/issues/9) |
| Check distributed code | [Independent wheel replay](https://github.com/turian/verify2fmodel/issues/7) and [Product artifact checks](https://github.com/turian-2027/2f-model/issues/140) |
| Interpret a close numerical decision | [Branch margins](https://github.com/turian/verify2fmodel/issues/8) |

## Distinguishing cases

The [padded final frame](https://github.com/turian/verify2fmodel/issues/10), [staggered stereo onset](https://github.com/turian/verify2fmodel/issues/12) and
[last complete frame](https://github.com/turian/verify2fmodel/issues/13) each test a different decision. We can replay
the [critical-band geometry](https://github.com/turian/verify2fmodel/issues/14) and [feature-level differences](https://github.com/turian/verify2fmodel/issues/16)
separately. Google’s [external 2f comparator](https://github.com/turian/verify2fmodel/issues/15) is distinct from
[Zimtohrli itself](https://github.com/turian/verifyzimtohrli/issues/1).

## What is available

Run `make help` for the entry points. From a clean checkout with Rust and
`bakery` installed, `make test`, `make verify` and `make check` read the same
[hosted result](../.github/workflows/boundaries.yml) for the current commit.
We compile only a [standard-library receipt reader](../src/bin/suite.rs)
in a temporary directory, following [the Zimtohrli verifier](https://github.com/turian/verifyzimtohrli/blob/71a6c41f72e7e70344e3e53ca397a0255493955f/src/bin/suite.rs).
The reader checks the repository, run URL, commit and status. Its outcomes
are PASS (0), FAIL (1), BLOCKED (2) and PENDING (3). Make returns 2 on
any failed recipe.

On GitHub Actions we check the pinned inputs, two Rust witnesses, the
Lean statements and an inclusive-threshold mutation. We require the
expected equality failure and rerun the original. We also check the offline ODAQ comparator. The [real ODAQ
study](../adapters/odaq/README.md) runs separately by manual dispatch.

The [manifest](../formal/inputs.sha256) pins four project-authored files
from [the original source tree](https://github.com/turian-2027/2f-model/tree/8cc7ebf8492bcc21d8666a0f827bbbcfbb6be525/experiments/first-slice).
Replace the original prefix `experiments/first-slice/` with `formal/` to find
the corresponding local path. The Rust crate retains its internal version.
The job runs without a product checkout, private credentials, external audio
or Torch. The Lean statements concern complete publication windows. Connecting
the extracted Rust semantics to a theorem requires a separate replay. The [research preview](https://github.com/turian/verify2fmodel/issues/17)
will use frozen evidence and stay private until cleared for publication.

## The extracted five-sample gate

We replay [the original gate study](https://github.com/turian/torch2fmodel/tree/bf981afc7336bdd32d0acafd50b7644786ef12f1/experiments/first-slice/aeneas)
without a package checkout. The four inputs in the manifest above also
match that revision. The [workflow](../.github/workflows/extraction.yml)
checks the [paired pins](../extraction.toml) before translating
`five_sample_hit`. Run `make verify-extraction` to read the hosted result
on a revision that touches these inputs. The job logs give each command,
its time, source and translation hashes and the declared axioms.

For any five signed 16-bit samples, [the extracted gate](../formal/aeneas/GateRefinement.lean)
must succeed and agree with an unbounded sum of magnitudes strictly
greater than 200. We [run the native gate](../formal/rust/tests/scalar.rs)
at 199, 200 and 201 and on the signed minimum. We change only the Rust
comparison to include equality. We require a native false-to-true change,
a fresh translation, a [successful counterexample](../formal/aeneas/EqualityMutant.lean)
and rejection of the unchanged refinement at its own declaration. We
restore the Rust bytes, regenerate into an empty directory and require the
original Lean module and proof report again.

We trust compilation to MIR, Charon, Aeneas, its primitive models, the
Lean kernel and the stated axioms. We do not infer decoder, partial-window,
historical scanner or PyTorch behavior from this theorem. The
[independent kernel comparison](#independent-statement-check) covers the
model bound separately. We track [the rest of the scanner catalogue](https://github.com/turian/verify2fmodel/issues/4)
and [the installed gate](https://github.com/turian/torch2fmodel/issues/220) separately.

## Independent statement check

We pin [Rust](../rust-toolchain.toml) for executable checks and
[Lean](../lean-toolchain) for the model. The workflow verifies the Linux
archive by SHA-256. We use the same stable releases in both audio verifiers.
Charon requires a separate compiler nightly for extraction. We evaluate
the compiler, Charon, Aeneas, Lean backend and Mathlib revisions together.
Routine upgrades wait 14 days after publication of the required binaries.
We expedite relevant security and kernel soundness fixes after review.

On the hosted Linux worker we run `bash scripts/check_statement.sh` with
[Bubblewrap 0.13.1](../.github/stage-bubblewrap.sh) and Lean 4.36.0.
We follow [Lean Eval’s sandbox setup](https://github.com/leanprover/lean-eval/blob/063acb7e9c63ae1c1a6b40fcecd58c5406796994/scripts/install_bwrap.sh)
and grant namespace creation only to the pinned binary on the temporary worker. We build the default model from source in a
fresh directory and run `lake check`. We use `lake comparator --paranoid`
to compare [FirstSlice.PcmBounds.fiveMagnitudeSum_le](../formal/lean/PcmBounds.lean) against the independent
[challenge](../Challenge.lean), including the definitions in the statement.
We restrict the [axioms](../comparator.json) to `propext`, `Quot.sound`
and `Classical.choice`. We require all bundled checkers, including nanoda,
to accept the proof.

We restrict the first two samples to equality in a temporary copy.
That valid proof still passes `lake check`. We require Comparator to
reject the named statement, then replay the original. This checks the
scope of one model theorem. The Rust implementation, translation and
public PyTorch call each require separate evidence.

## Checking dependencies

We use uv 0.13.10 in CI and for the maintenance commands. For historical
producer checkouts we select the [patched installer](../.github/producer-uv.toml)
through `UV_CONFIG_FILE`. The checked-out files and their lock hashes remain
unchanged. We still require locked resolution.

We run `make check-deps` in CI to check weekly Dependabot coverage, the
14-day cooldown for routine proposals and consistent GitHub Action pins.
We review security updates separately.

Run `make audit` in a trusted checkout with uv and the GitHub CLI. We look
up release tags for action commits and send package names, ecosystems and
versions to [OSV](https://osv.dev/). The [audit script](../scripts/dependencies.py)
checks registry entries in uv and Cargo locks, pinned experiment requirements,
citation tools and Actions. A match makes the command fail so we can review
the affected code. An empty result applies only to the versions we queried
that day. System packages, toolchain binaries and vendored sources require
separate checks.

## Software citation

We read the suite version from the optional top-level `version` in `CITATION.cff`.
The Rust example has its own version.
Run `make update-citation` to refresh the citation and `make cite` to print
BibTeX for a clean checkout.
CI checks for drift, validates the file
against the [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/396f738fb025b1d8acdb02a56ffc923f95dc8999/schema.json) and rejects a numeric family name.
Until we set `date-released` in the citation file, the entry describes a
development snapshot. Include a top-level `doi` only for that release.

[Back to the project](../README.md)
