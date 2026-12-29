# Research guide

This guide shows how to reproduce our checks, where the hosted evidence for
each claim lives, and what each proof covers and still trusts.
We [install the checker or import the proofs](../README.md#use-the-verifier) directly from Git.
See the [verification roadmap](https://github.com/turian/verify2fmodel/issues/1) for the current scope and
the [product release tracker](https://github.com/turian/torch2fmodel/issues/138) for the installation and release gates.
Our [release runbook](release.md) links the product’s exact-artifact gates and qualifies citable verifier snapshots.
See [where implementations disagree](comparison.md), [reference bugs, findings, and issues](reference-bugs.md), and [which evidence we can share](provenance.md).

## Check documentation links

We run [the shared link checker](../action.yml) in the existing boundary job.
`make verify` reads its result at the checked commit. We check every tracked
Markdown file on Linux with pinned lychee, including unchanged and hidden
documents. For GitHub links into the four companion repositories, we batch
requests for the published files at the named revisions. We check the
headings in those files even when the local drafts differ.

To check other websites we dispatch **Replay the pinned boundary model**
on `main` and set `external_page` to a page number starting at 1. The job
reports the page count. Each page covers up to 32 distinct URLs in sorted
order. We use 0 for routine runs to avoid repeatedly contacting every site.
We report skipped pages, inaccessible targets and transient failures as
`UNMEASURED`. Missing files and headings fail the check.

## Try a window submission

We save these seven lines as `results.jsonl` and run `portable-check --results results.jsonl`.
At 200 counts no window qualifies. At 201 the first window starts at sample zero.
The other four cases put the hit on the left channel, in a later window of each
channel, and on one sample of −32768.

```jsonl
{"schema":"verify2fmodel-results-v1","implementation":"example","revision":"v1","stages":["window"]}
{"stage":"window","id":"sum-200","profile":"publication-complete-window","input_sha256":"2211cde390ad9e353d55d33d904b24abebfa6aa99596a5158ed5e6c5cf5fe84b","start":null}
{"stage":"window","id":"sum-201","profile":"publication-complete-window","input_sha256":"f014668e561f8e89c3806269eb2a34281e755042b6dda67f20a306d002871711","start":0}
{"stage":"window","id":"left-201","profile":"publication-complete-window","input_sha256":"6ffea172db2b39d5c82796196172a8e439732ba6f809725267be4c67390398ba","start":0}
{"stage":"window","id":"later-201","profile":"publication-complete-window","input_sha256":"5c9342df96d91e7141024680c5116958f87717eb09aca12550c618e35bff7685","start":3}
{"stage":"window","id":"later-201-swap","profile":"publication-complete-window","input_sha256":"e5b911703f20d5a9ca6022ef938def0a8e16d2a058ecb7186ca1b34680bc5f69","start":3}
{"stage":"window","id":"signed-minimum","profile":"publication-complete-window","input_sha256":"d2ee2b8ff10d8adc436f4be97f22e57bf994c07c2c685158036c23d76fb0c989","start":0}
```

We expect six passes (exit 0) and `NOT MEASURED` for omitted stages.
Changing only `null` to `0` must fail at `window/sum-200.start` (exit 1).
An incomplete submission exits 2.

We replay older submissions with their original checker and recipes. The
[v0.9.0 fixtures](https://github.com/turian/verify2fmodel/blob/v0.9.0/verification/fixtures.json)
contain 2 calibration, 2 window and 5 historical boundary cases.
The [v0.9.1 through v0.9.6 fixtures](https://github.com/turian/verify2fmodel/blob/v0.9.6/verification/fixtures.json) require 8, 2 and 15
respectively under the same v1 format. The [v0.9.7 to v0.9.10 fixtures](../verification/fixtures.json) require 8, 6 and 15. Each requested stage needs all its rows.
Separately, the [original wheel receipt](../results/torch2fmodel/0.9.0/independent.json)
uses schema 1 for one stereo pair. The [schema 2 replay](../adapters/release/README.md#compare-portable-results-from-the-installed-wheel)
also checks portable calibration and historical boundaries.

## Check the threshold in Lean

In a fresh directory with the [pinned toolchain and Lake configuration](../README.md#use-the-verifier),
we save these two threshold examples as `Check.lean`.

```lean
import Model
open FirstSlice.PcmBounds
example : fiveSampleHit 40 40 40 40 40 = false := by decide
example : fiveSampleHit 40 40 40 40 41 = true := by decide
```

We run `lake --keep-toolchain update` and `lake build Check` to check both decisions.

## Reproduce a result

| Task | Where to start |
| --- | --- |
| Set up the Rust workspace and Lean toolchain | [Workspace and CI](https://github.com/turian/verify2fmodel/issues/2) and [Source and artifact permissions](https://github.com/turian/verify2fmodel/issues/3) |
| Inspect a discrete claim | [Extraction and mutation replay](https://github.com/turian/verify2fmodel/issues/4) and [Historical upper endpoint](https://github.com/turian/verify2fmodel/issues/5) |
| Compare another implementation | [Portable fixtures](https://github.com/turian/verify2fmodel/issues/6) and [Revision-specific comparisons](https://github.com/turian/verify2fmodel/issues/9) |
| Check distributed code | [Independent wheel replay](https://github.com/turian/verify2fmodel/issues/7) and [Product artifact checks](https://github.com/turian/torch2fmodel/issues/140) |
| Interpret a close numerical decision | [Branch margins](https://github.com/turian/verify2fmodel/issues/8) |

## Distinguishing cases

The [padded final frame](https://github.com/turian/verify2fmodel/issues/10), [staggered stereo onset](https://github.com/turian/verify2fmodel/issues/12) and
[last complete frame](https://github.com/turian/verify2fmodel/issues/13) each test a different decision. We track
[critical-band geometry](https://github.com/turian/verify2fmodel/issues/14) and [feature-level differences](https://github.com/turian/verify2fmodel/issues/16)
separately. Google’s [external 2f comparator](https://github.com/turian/verify2fmodel/issues/15) is distinct from
[Zimtohrli itself](https://github.com/turian/verifyzimtohrli/issues/1).

## What is available

We ran the boundary model and Rust extraction on hosted Linux at
[the same revision](https://github.com/turian/verify2fmodel/tree/a46815f2f2d87795d11643ffa05eb64d3f4d0d4c).
Both jobs check the [hashes](../formal/inputs.sha256) of the Rust crate files and
Lean model copied from [the original study](https://github.com/turian/torch2fmodel/tree/8cc7ebf8492bcc21d8666a0f827bbbcfbb6be525/experiments/first-slice)
into `formal/`. Neither needs a product checkout, external audio or Torch.

| Hosted evidence | What we checked | Read the result for a checkout |
| --- | --- | --- |
| [Boundary model](https://github.com/turian/verify2fmodel/actions/runs/49517757769/job/152448820660) | [Threshold and stereo onset examples](../formal/rust/tests/boundaries.rs) in Rust, a threshold mutation, the Lean scanner model and an [independent statement check](#independent-statement-check) | `make verify` |
| [Rust extraction](https://github.com/turian/verify2fmodel/actions/runs/49517757849/job/152448821485) | The [five-sample gate](#the-extracted-five-sample-gate), including a fresh translation after changing the Rust comparison | `make verify-extraction` |

On pull requests the [boundary workflow](../.github/workflows/boundaries.yml)
checks the proposed merge. A pull request into main that changes none of the
replay's inputs skips the [independent statement check](#independent-statement-check),
and GitHub records that step as skipped. The [extraction workflow](../.github/workflows/extraction.yml)
checks the head commit when its inputs change. We can also dispatch it manually.
On the [control change](https://github.com/turian/verify2fmodel/pull/69),
the boundary job took 5 minutes 13 seconds and extraction took 2 minutes
7 seconds. These wall times include setup on separate GitHub-hosted runners.
The boundary job includes offline ODAQ controls and the [Lake package metadata
and independent consumer check](../scripts/check_lake.rs). That check runs Lake
inside bubblewrap without network access. CI requires the sandbox. Elsewhere, a
machine without a usable bubblewrap needs `CHECK_LAKE_UNSANDBOXED=1`, which
builds with network access. We run the
[waveform study](../adapters/odaq/README.md) separately.

For maintainers with Rust, `bakery` and GitHub access, `make verify`, `make test` and `make check`
build the [receipt reader](../src/bin/suite.rs) at `target/suite` on first use.
It checks the clean checkout, repository, run URL, commit, status and every required boundary step (including the Lake metadata and consumer import check).
It accepts a skipped statement replay on a pull request run only and prints
`replay: SKIPPED`, so a PASS there does not say the replay ran. Main pushes replay.
It reports PASS (0), FAIL (1), BLOCKED (2) or PENDING (3). Make returns
2 for a failed recipe. Use `make verify-extraction` for the separately named extraction workflow.

## Independent statement check

Five signed PCM16 samples have a total magnitude of at most 163,840 counts.
Five copies of −32,768 attain the bound. We compare the following model
statements against separately written statements in
[`Challenge.lean`](../Challenge.lean).

- [`PcmBounds.lean`](../formal/lean/PcmBounds.lean), including
  `fiveMagnitudeSum_le`, stereo channel-exchange symmetry, first-window
  characterizations and the signed-minimum magnitude.
- [`ReverseEndpoint.lean`](../formal/lean/ReverseEndpoint.lean), with
  unconditional correctness and stereo channel-exchange symmetry.
- [`EndpointBridge.lean`](../formal/lean/EndpointBridge.lean), with last-window and
  `bounds` characterizations, interval validity and equivalence of the forward
  and reverse upper endpoints.
- [`PcmSaturation.lean`](../formal/lean/PcmSaturation.lean), with
  PCM16 clamping and two's-complement wrapping `abs` bounds.
- [`McGillBlock.lean`](../formal/lean/McGillBlock.lean) and
  [`McGillWinning.lean`](../formal/lean/McGillWinning.lean), with 2,044-stride block
  ownership, winning-block equivalence and the 2,043-sample maximum onset lag.
- [`BandGeometry.lean`](../formal/lean/BandGeometry.lean), with exact critical-band and
  FFT-bin overlap bounds, disjointness, shared-edge additivity and Table 6
  numerator witnesses against [`band-edges.tsv`](../formal/lean/band-edges.tsv).
  We cross-check these against `BANDS_HZ` and `BS1387_TABLE6_HZ` in
  [`constant_tables.rs`](../verification/constant_tables.rs), with planted-mistake
  negative controls on both `band-edges.tsv` and a band edge in the Lean source.
- [`BoundsSpec.lean`](../formal/lean/BoundsSpec.lean), with block-candidate list
  stability. Later blocks cannot change a start already found.
- [`WeightedMean.lean`](../formal/lean/WeightedMean.lean), with the exact rational
  weighted-mean constant-slice zero weight derivative and canceling
  opposing-terms JVP stability for
  [torch2fmodel#479](https://github.com/turian/torch2fmodel/issues/479).
- [`MetricState.lean`](../formal/lean/MetricState.lean), with checked `int64`
  count-addition preconditions and zero-count state-consistency invariants for
  [torch2fmodel#478](https://github.com/turian/torch2fmodel/issues/478) /
  [verify2fmodel#353](https://github.com/turian/verify2fmodel/issues/353).
  For nonnegative counts across ranks, we also prove that every prefix sum
  fits in `int64` exactly when the total does.
- The [numerical contracts](numerical-contracts.md), including
  [rounded ties in waveform derivatives](numerical-contracts.md#rounded-ties-in-waveform-derivatives).
- [Two algebraic identities](../formal/lean/Model.lean). Under the real sign
  laws, reversing the signs of both spectral components preserves squared
  magnitude. For symmetric zero-diagonal distances in common integer units, the
  quadratic form at (1, −2, 1) equals 2D₀₂ − 4D₀₁ − 4D₁₂. We use this expansion
  to check the six directed distances in
  [the triangle witness](https://github.com/turian/verify2fmodel/issues/162)
  separately from binary64 rounding.

Every public theorem in `Model` is a Comparator target. We keep a fixed example
there when it shows a bound is tight or supports a control. We check the other
boundary examples in the [Rust tests](../formal/rust/tests) and
[`StatementChecks.lean`](../formal/lean/StatementChecks.lean).

We use [Rust 1.100.1](../rust-toolchain.toml) for the boundary examples and
[Lean 4.36.0](../lean-toolchain) for the model. The [hosted script](../scripts/check_statement.rs)
builds from source in a fresh directory with `Std` and [no external Lake packages](../lake-manifest.json).
We install [Bubblewrap 0.13.1](../.github/stage-bubblewrap.rs) only on a temporary
GitHub-hosted Linux worker. After `cargo build --locked --bins`, we run
`target/debug/stage-bubblewrap` from the repository root.
It tests the per-binary namespace grant from Lean Eval’s `scripts/install_bwrap.sh`
and writes `COMPARATOR_BWRAP` to `GITHUB_ENV` for subsequent steps.
We run `lake check` and `lake comparator --paranoid`. The [configuration](../comparator.json)
permits only `propext`, `Quot.sound` and `Classical.choice`.

We use [the statement checker](../scripts/check_statement.rs) to replay the
original proofs across all six kernels. We then introduce provable weakenings
and an undeclared axiom one at a time. Comparator must reject each change with
the expected error. The checker replays the restored proofs across all six
kernels and reports how many of the following weakenings it rejected.
It runs three lanes at once, each in its own fresh directory: the original
proofs, the first weakening with its own `lake check`, and the remaining
changes in turn with the restored replay.

- `a = b` added to `fiveMagnitudeSum_le` (`PcmBounds`).
- `r ≠ []` added to `bounds_exchange` (`PcmBounds`).
- `l = r` added to `reverse_correct_any_length` (`ReverseEndpoint`).
- `r ≠ []` added to `bounds_snd_eq_upper` (`EndpointBridge`).
- `wrapping_i16_abs_of_min_fails_activity` replaced with `True` (`PcmSaturation`).
- `left = right` added to `onset_delay` (`McGillBlock`).
- `L = R` added to `onset_of_winning` (`McGillWinning`).
- `l ≤ r` added to `shared_edge` (`BandGeometry`).
- `pre ≠ []` added to `laterBlocksPreserveStart` (`BoundsSpec`).
- `d = c` added to `canceling_opposing_jvp_zero` (`WeightedMean`).
- `cur = inc` added to `checked_int64_add_precondition` (`MetricState`).
- `counts.length = 1` added to `metric_rank_prefix_bound` (`MetricState`).
- `re = im` added to `polarity_invariant` (`SpectralPower`).
- `frame_displacement` restricted to equal onsets, `detection_margin` to zero
  error, `ulp_order` to a nonnegative first encoding, `accumulator_range` to
  squares and `score_bounds` to the unit argument (`Verification`).
- `d01 = d12` added to `ScoreDistance.symmetric_quadratic_form`.
- In `GradientBranch` we restrict `spectral_power` to a real first bin,
  `temporal_gap` to unchanged excitation, `modulation_difference` to
  equal change values and `tie_rule` to zero error.

The extra-axiom control replaces the proof of the one-sample bound
`pcm16MagnitudeBound` with an undeclared axiom. In the initial
[boundary run](https://github.com/turian/verify2fmodel/actions/runs/49517757769/job/152448820660),
Lean’s default and paranoid kernels, lean4lean, nanoda, con-leche and con-ron
accepted the original and restored proofs. A
[separate control run](https://github.com/turian/verify2fmodel/actions/runs/49538025204/job/152519421359)
required all six outcomes twice and rejected the undeclared axiom.

We audit the JSON axiom reports with full names (`-Dpp.fullNames=true`) in
[`check_axioms.rs`](../scripts/check_axioms.rs)
([verify2fmodel#331](https://github.com/turian/verify2fmodel/pull/331),
[verify2fmodel#338](https://github.com/turian/verify2fmodel/pull/338)).
The `Audited` line in the [boundary job](../.github/workflows/boundaries.yml)
gives the total for that revision and separate counts for `Model`, `Challenge`
and `StatementChecks`. The same line reports how many source files and escape
forms we check. We compare every Lean source path in the repository with
the files we audit. We skip Git metadata and the build directories listed
in [`.gitignore`](../.gitignore). We reject symbolic links outside those
directories except the two root instruction links to `AGENTS.md`.

The scanner accounts for comments, strings and guillemets. We reject duplicate
keys and unknown top-level keys in [`comparator.json`](../comparator.json).
We also check the theorem inventory and verify the `propOf ... := rfl`
bindings in [`StatementChecks.lean`](../formal/lean/StatementChecks.lean).

### Where does the final active window end?

For aligned decoded PCM16 stereo of any length,
[`reverse_correct_any_length`](../formal/lean/ReverseEndpoint.lean) states that the
model's reverse scan returns the greatest inclusive end of any complete five-sample
window whose magnitudes sum to more than 200 on either channel. If none
qualifies it returns no endpoint. We distinguish absence from sample zero.

In the [nine-sample example](../formal/rust/tests/reverse.rs), impulses
at opposite ends give a final sample of 8. Reflecting the forward rule
gives 4. Both choices retain zero frames. The [hosted check](https://github.com/turian/verify2fmodel/actions/runs/49541470646/job/152531497259)
rejected an exclusive endpoint of 9 in Rust and a weaker Lean theorem
that assumed identical channels. All six kernel checks accepted the
original and restored statements. This theorem concerns a Lean model. We
[prove the extracted publication end](scanner.md) separately. We test the
historical backward block search in Rust and the installed PyTorch selector,
and have proved neither equivalent to this scan.

### What the statements mean

[`StatementChecks.lean`](../formal/lean/StatementChecks.lean) tests the model
statements without entering the Comparator challenge. The scan and its
conclusion read only samples below `n`, and the fuel `n − 4` (which truncates
to zero for `n ≤ 3`) keeps every evaluated window inside the reversed prefix,
so truncated subtraction never applies to the reversed sample index `n − 1 − j`.
With four or fewer samples both
publication models report no activity, while the McGill rule tests the sum of
the available samples. Every hypothesis of the magnitude bound is necessary.
The two-impulse onset grid includes a separate negative control for the
start, end and reverse `upper` columns.

Lake builds every library with `autoImplicit` and `relaxedAutoImplicit` off.
[`check_lake.rs`](../scripts/check_lake.rs) verifies that
[`lakefile.toml`](../lakefile.toml) disables both at package scope with no
per-library override. A misspelled name in a statement is therefore an error
and cannot silently become a new variable. By inference from Lean’s elaborator,
turning `autoImplicit` off could still change elaboration if an unknown name
appeared inside a failing overload alternative. We have not measured this on a
synthetic overloaded header. No current statement header contains an overloaded name.

### Boundary sweeps and evidence independence

In [`profiles.rs`](../formal/rust/tests/profiles.rs) and
[`differential.rs`](../formal/rust/tests/differential.rs), we sweep both boundary
scanners in [`formal/rust/src/lib.rs`](../formal/rust/src/lib.rs) against
naive references across block edges, block-end lengths, short inputs and
threshold values. Eight targeted source mutants of `src/lib.rs` must fail.
They are three block-rule mutants plus frame-hop alignment, narrow wrapping `abs`,
skipped-window stride, ignored right channel, and inclusive threshold with
explicit restoration. We also replay 32 sparse stereo PCM16 pilot fixtures
and three channel controls from [`formal/replay/fixtures.json`](../formal/replay/fixtures.json)
across compiled Rust ([`replay.rs`](../formal/rust/examples/replay.rs)) and
executable Lean ([`Replay.lean`](../formal/replay/Replay.lean)) against an
independent running-sum oracle. We separate evidence that is independent of
our owned Rust code from evidence that shares its structure.

- **Independent of our owned Rust.** The Lean model
  ([`PcmBounds.lean`](../formal/lean/PcmBounds.lean),
  [`ReverseEndpoint.lean`](../formal/lean/ReverseEndpoint.lean),
  [`EndpointBridge.lean`](../formal/lean/EndpointBridge.lean),
  [`PcmSaturation.lean`](../formal/lean/PcmSaturation.lean),
  [`McGillBlock.lean`](../formal/lean/McGillBlock.lean),
  [`McGillWinning.lean`](../formal/lean/McGillWinning.lean),
  [`BandGeometry.lean`](../formal/lean/BandGeometry.lean),
  [`BoundsSpec.lean`](../formal/lean/BoundsSpec.lean),
  [`WeightedMean.lean`](../formal/lean/WeightedMean.lean),
  [`MetricState.lean`](../formal/lean/MetricState.lean) and
  [`Challenge.lean`](../Challenge.lean)) is checked by Lean Comparator and
  independent kernels without executing `src/lib.rs`. The publication
  reference in `profiles.rs` restates that global window search without
  using the scanner loop. The `staggered-driver` and `block-driver` rows in
  [`verification/fixtures.json`](../verification/fixtures.json), the 64-read
  synthetic stereo trace in [`adapters/release/check.rs`](../adapters/release/check.rs),
  and the SASSEC and ODAQ comparisons in [the comparison record](comparison.md)
  and [`adapters/odaq/README.md`](../adapters/odaq/README.md) come directly
  from running McGill PQevalAudio Basic v1r0 in Octave. The calibration
  targets in `verification/fixtures.json` come from independent rational
  evaluations of the April 2020 mapping.
- **Sharing McGill block traversal structure.** The McGill reference in
  `profiles.rs` restates the `boundary` rule from
  [`verification/README.md`](../verification/README.md) and visits
  2,048-sample blocks at a 2,044-sample stride in the same way as
  `mcgill_start` in `src/lib.rs`. That check catches coding slips in
  `src/lib.rs` (including the three block-rule mutants), but it would miss a
  misreading of McGill v1r0 shared by both the reference and `src/lib.rs`.
  The cross-check against the global publication search covers that gap only
  in part. Closing it for a given input requires an observation from the
  original McGill program. Similarly, `prediction` rows in
  `verification/fixtures.json` and inputs shorter than five samples have no
  direct McGill observation, and [`verification/observe.rs`](../verification/observe.rs)
  exercises the portable checker using `src/lib.rs`.

### Which code does each theorem describe?

We can prove a statement about Rust, because we translate our compiled Rust to
Lean. We cannot do this for PyTorch. Every link from a theorem to torch2fmodel is
an executable comparison on the inputs we list, never a proof.

| Theorems | Connected to | Check | What remains trusted |
| --- | --- | --- | --- |
| Five-sample gate and magnitude ([`formal/aeneas`](../formal/aeneas)) | The Rust in [`src/lib.rs`](../formal/rust/src/lib.rs), which `release_gate` compiles | Proof about the translated Rust, in [the extraction workflow](../.github/workflows/extraction.yml) | Charon and Aeneas, the Rust compiler, and the decoding and calls around the gate |
| First and last activity, McGill's block rule ([`formal/scanner`](../formal/scanner), `McGillBlock`, `McGillWinning`) | The same Rust file, which `observe` compiles | The same workflow | The same tools. `mcgill_start` is proved for at least five samples |
| `PcmBounds`, `ReverseEndpoint`, `EndpointBridge` | The same Rust file | [Lean and Rust replay](../.github/check-boundaries.rs) of 35 recordings | Other inputs, and the Lean evaluator |
| `MetricState`, `WeightedMean`, and from `Model` the score formula and the retained frames | The published torch2fmodel 0.9.6 wheel | [`exact-model-claims`](../verification/exact_models.rs) on 38 inputs, in [the wheel workflow](../.github/workflows/pinned-claims.yml) | Other inputs, rounding within the stated bounds, the Lean evaluator and its number parsing |
| `BandGeometry` | Four bin weights of the same wheel, and [`band-edges.tsv`](../formal/lean/band-edges.tsv) | The same comparison, and `edge_witnesses` for the file | The other weights, which [`constant_tables.rs`](../verification/constant_tables.rs) checks without Lean |
| `GradientBranch.tie_rule` from `Model` | The published torch2fmodel 0.9.6 and 0.9.7 wheels, which lack the rule, and the published 0.9.10 wheel, which has it | [`tie-gradient-claims`](../verification/tie_gradients.rs) requires that added rounding noise stays below the cut and changes no gradient, in [the wheel workflow](../.github/workflows/pinned-claims.yml) | The error between two devices, other signals, and whether the PyTorch rule matches the definition of `slope` |
| The rest of `Model` | Rust witnesses in [`numerical_claims.rs`](../verification/numerical_claims.rs), the accumulator in [`waveform_gradient.rs`](../verification/waveform_gradient.rs) and the distance check in [`score-laws.rs`](../src/bin/score-laws.rs) | Rust tests that restate the arithmetic. Nothing evaluates these Lean definitions | Whether the Rust and the model agree beyond those examples |
| `PcmSaturation` | Rust witnesses in [`pcm16_saturation.rs`](../verification/pcm16_saturation.rs) | The same | The same |
| `BoundsSpec` | No running code | Only the proof | Whether the code follows the model |

For the wheel comparison, [`WheelModel.lean`](../formal/replay/WheelModel.lean)
evaluates the definitions that the theorems name and copies none of them. Three
conditions have no name of their own: two in `MetricState` and the retained-frame
condition in `retained_frames`. We type each as a rule and derive its meaning from
the theorem. The inputs are exact binary64 values. Lean computes with exact
fractions and rounds once at the end. We count the rounded operations in the wheel to
bound the difference, and require an exact zero or an overflow to match in every bit.
We then plant seven mistakes in the Lean program and eight in the installed wheel,
such as the mean of the ranks' means. Twelve must fail at the case that we name. The
other three change one of those rules, and Lean must refuse to compile them. Before
and after, the installed package must hold the wheel's files byte for byte, because a
development build can carry a release's version number.

A theorem about exact numbers says nothing about rounding. For example,
`constant_weightGrad_zero` proves a zero gradient for exact fractions, and the
comparison shows that the wheel also returned exactly zero on two such inputs.

A [test](../verification/exact_models.rs) also fails if `release_gate` or `observe`
stops calling the Rust file that we translate.

## The extracted five-sample gate

For any five signed PCM16 samples of one channel, the translated
[`five_sample_hit`](https://github.com/turian/verify2fmodel/blob/a46815f2f2d87795d11643ffa05eb64d3f4d0d4c/formal/rust/src/lib.rs#L45-L55) succeeds and returns true
exactly when the sum of magnitudes exceeds 200 counts. The
[gate theorem](../formal/aeneas/GateRefinement.lean) uses the
[exact magnitude theorem](../formal/aeneas/MagnitudeRefinement.lean)
and the model’s unbounded integer predicate. Its scope excludes decoding,
partial windows, [which windows a scanner visits](scanner.md)
and the [installed PyTorch gate](https://github.com/turian/verify2fmodel/issues/51).

We [test the native gate](../formal/rust/tests/scalar.rs) at 199, 200, 201
and the signed minimum. Replacing `>` with `>=` changes the native result at
200. After [regenerating Lean](../formal/aeneas/extract.rs), we prove that
[five samples of 40](../formal/aeneas/EqualityMutant.lean) give true in the
mutant and false in the model. The [extraction control](https://github.com/turian/verify2fmodel/actions/runs/49538025433/job/152519422129)
identified the resulting unsolved goal at the proof of `five_sample_hit_refines`.
We match the full goal after normalizing whitespace. We require the mutant’s
`sum ≥ 200#i32` against the model’s strict comparison with the five magnitudes.
We restore the Rust bytes, rerun the native tests and reproduce the
original Lean module and proof report.

The [extraction pins](../extraction.toml) pair Aeneas `b89ab1e` with Charon
`f981ec1`. The native tests in this job also use Charon’s Rust
`nightly-2026-11-25`. We used the [December 13 experimental bundle](https://github.com/turian/verifyzimtohrli/issues/86)
before the 14-day waiting period for routine upgrades had elapsed.

We trust rustc’s translation to MIR on Linux x86-64, Charon, Aeneas and its
primitive models. The Lean backend fetches precompiled files for
[Mathlib `fc4f59e`](https://github.com/leanprover-community/mathlib4/tree/fc4f59e577feb1a4956671bc04ac18aaaf8cd842)
with `lake exe cache get`. We trust this cache, the imported declarations,
Lean’s kernel and the three axioms above. The [extraction log](https://github.com/turian/verify2fmodel/actions/runs/49517757849/job/152448821485)
shows workflow commands and elapsed times per Actions step. The replay
scripts print intermediate and generated file hashes and axiom reports.
We do not time individual commands within the replay step.

We replay the two extracted-gate refinement theorems
(`FirstSlice.Extracted.pcm_magnitude_refines` and
`FirstSlice.Extracted.five_sample_hit_refines`) across all six independent
kernels via `lake comparator --paranoid` inside a Bubblewrap sandbox
([verify2fmodel#330](https://github.com/turian/verify2fmodel/pull/330)).
The replay is configured by [`formal/aeneas/GateRules.lean`](../formal/aeneas/GateRules.lean),
[`formal/aeneas/GateChallenge.lean`](../formal/aeneas/GateChallenge.lean),
[`formal/aeneas/comparator.json`](../formal/aeneas/comparator.json),
[`formal/aeneas/controls.rs`](../formal/aeneas/controls.rs),
[`formal/aeneas/compare_gate.rs`](../formal/aeneas/compare_gate.rs), and
[`formal/aeneas/check-refinement.rs`](../formal/aeneas/check-refinement.rs).

The extraction check pins the SHA-256 digest of the frozen `PcmStart.lean`.
Our [input manifest](../formal/inputs.sha256) pins `GateChallenge.lean` and
`GateRules.lean`. The check runs nine Comparator policy/schema controls, which
reject unknown top-level keys, duplicate keys, altered axiom lists and module
drift. It runs exact-order six-kernel receipt controls, with damaged-log and
adjacent-swap negative controls. Before replaying the restored proofs on all
six kernels, it verifies that Comparator rejects each planted change below.

- Two statement weakenings, `_same : a = b` on `five_sample_hit_refines` and
  dropping `∧ r.val ≤ 32768` on `pcm_magnitude_refines`.
- A `GateRules.lean` transitive definition-mismatch control (`200 <` → `199 <`
  in `fiveSampleHit`).
- A planted fourth axiom (`axiom fourth : False` in `MagnitudeRefinement.lean`).

We replay every statement in the [core model](../comparator.json) and
[extracted gate](../formal/aeneas/comparator.json) manifests across all six
kernels. To count the statements in a checkout, we run this command from the
repository root.

```sh
jq -s 'map(.theorem_names | length) | {model: .[0], gate: .[1], total: add}' comparator.json formal/aeneas/comparator.json
```

The [0.9.5 report](report/report.md) records the counts at
[the release revision](https://github.com/turian/verify2fmodel/commit/f3e4de396cd88525443e5cf7c74b261e68f9ad85).

## Check weighted derivatives at subnormal weights

In [the Lean model](../formal/lean/WeightedMean.lean) we define `weightGrad`
by the closed form `(xᵢ − μ) / W` for total weight `W > 0`. We assume this
expression gives the partial derivative of the mean with respect to `wᵢ`.
Lean proves rational identities for this expression. We check the floating-point
implementation separately, on [the inputs that Lean also evaluates](#which-code-does-each-theorem-describe)
and on the inputs below.

We use the [pinned workflow](../.github/workflows/pinned-claims.yml) to replay
the original 0.9.4 checks before installing the [0.9.5 wheel](https://pypi.org/project/torch2fmodel/0.9.5/)
with the [weighted-mean fix](https://github.com/turian/torch2fmodel/pull/485).
We check the wheel, the [observer](https://github.com/turian/torch2fmodel/commit/d44b8c686d53fb2654c2122bed6b43bf0580b41f)
and its installation helper against separate SHA-256 digests. We run the
observer in an isolated interpreter.

We pass only the inputs from `detection-autograd-claims weighted-inputs`
to the observer. [The Rust checker](../verification/weighted_derivatives.rs)
requires exact positive zero for the weight gradients of constant slices and
for the directional derivative when opposing terms cancel. With two copies of
`25.6` and equal weights of `3 × 2⁻¹⁰⁷⁴`, the old formula produces two finite
gradients near `−1.198 × 10³⁰⁸` instead. We also compare unequal-weight Hessians
with their analytical entries and require bitwise symmetry. These development
checks cannot certify a future published wheel. We must pin its new bytes
before making a release claim.

## Checking dependencies

We use uv 0.13.10 in CI and for the maintenance commands. For historical
producer checkouts we select the [patched installer](../.github/producer-uv.toml)
through `UV_CONFIG_FILE`. The checked-out files and their lock hashes remain
unchanged. We still require locked resolution.

We run `make check-deps` in CI to check weekly Dependabot coverage, the
14-day cooldown for routine proposals and consistent GitHub Action pins.
It also rejects a lockfile source outside a registry, and in workflows a uv `--with`
package without an exact version or a requirements file passed with `--with-requirements`.
We also reject a checkout of another repository that names no full commit. The one
exception is the torch2fmodel candidate that a caller must name in `source_sha`. We
accept it only when torch2fmodel is the caller, no other event can supply that value,
and the same job runs the `bundle` reader. That reader requires the full commit of the
calling run. A called workflow must check out verify2fmodel at `job.workflow_sha`, the
commit its caller pinned.
We review security updates separately.

Run `make audit` in a trusted checkout with uv and curl. We look
up release tags for action commits and send package names, ecosystems and
versions to [OSV](https://osv.dev/). When `GH_TOKEN` or `GITHUB_TOKEN` is set,
we send it to GitHub's API to raise the rate limit. The [audit script](../scripts/dependencies.rs)
checks registry entries in `Cargo.lock`, the workflows' uv version and
GitHub Actions. It does not inventory the separately downloaded citation
validator or the producer's environment. A match makes the command fail so we can review
the affected code. An empty result applies only to the versions we queried
that day. System packages, toolchain binaries and vendored sources require
separate checks.

## Software citation

For the current released suite we use the [v0.9.10 citation](../CITATION.cff)
and [evidence](../results/torch2fmodel/0.9.10/README.md)
(earlier release records remain under `results/torch2fmodel/0.9.0`–`0.9.9`).
We match the suite version in `CITATION.cff`, Cargo and Lake.
The extracted Rust example has its own version.
Run `make update-citation` to refresh the citation and `make cite` to print
BibTeX for a clean checkout.
CI checks for drift, validates the file
against the [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/396f738fb025b1d8acdb02a56ffc923f95dc8999/schema.json) and rejects a numeric family name.
We use `date-released` for the release year and include a top-level `doi`
only for that release.

[Back to the project](../README.md)
