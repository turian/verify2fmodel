# Checking end-to-end waveform derivatives in torch2fmodel

We ask whether the autograd gradient of `two_f_model(preds, target)` predicts small
changes in the clipped 2f quality score while every discrete branch decision in the
forward graph remains fixed. We also measure cross-example and cross-channel gradient
isolation across `chunk_frames` boundaries, verify a single SHA-256-bound projected
descent step, and quantify the share of `∂(two_f_model)/∂preds` contributed by
`AvgModDiff1B` versus `ADBB`. On the interior smooth mono case with the pinned
`torch2fmodel 0.9.4` and `0.9.5` wheels, `AvgModDiff1B` contributes `99.71%` of that gradient
by L2 share and `ADBB` `0.29%`. Numerical derivative agreement establishes no claim
about listener preference or training effectiveness.

We use protocol `directional-f64-v1` in [waveform_gradient.rs](../verification/waveform_gradient.rs)
and [waveform-gradient-claims.rs](../src/bin/waveform-gradient-claims.rs), paired
with the separately pinned unpackaged observer `experiments/verification/waveform_gradient.py`
in `torch2fmodel`.

## What we check

We evaluate `two_f_model(preds, target, fs=48_000, ...)` on CPU in IEEE-754 binary64
with single-threaded deterministic execution and autocast disabled. The verifier
generates every waveform, direction, and dyadic step size, passes raw little-endian
binary64 inputs to the observer, and recomputes all SHA-256 digests, chords, budgets,
branch diffs, feature shares, and verdicts independently in Rust.

Every sweep, descent and chunk-parity row must reproduce the raw score from
the two features, the clipped score from the raw score, and the exact regime
(below zero, above 100, at either boundary or in the interior). We model the
pinned CPU operation order, including rounding the reciprocal before multiplying
by 56.1345. Direct division differed by one ULP on some stereo rows in the
[live CPU probe](https://modal.com/apps/turian/main/ap-oOuGeZ07cJ2tK0fY2Am3ty).
We compare all four decomposition scalars with the original sweep row by
binary64 bits. Each isolation result must contain exactly one score for
each element of its prescribed output shape.

For a unit-infinity-norm direction *d* and exact dyadic steps *h* = 2⁻¹⁹, 2⁻²⁰, 2⁻²¹
and 2⁻²², we form *x±* = binary64(*x* ± *h d*) and compute the following quantities.

- Centered chord slope *s* = (*S*(*x+*) − *S*(*x−*)) / (2*h*).
- Rounded-chord projection *p* = ∑ᵢ (*gᵢ* *x+ᵢ* − *gᵢ* *x−ᵢ*) / (2*h*).
  We accumulate it, and likewise the per-side projected changes
  ∑ᵢ (*gᵢ* *x±ᵢ* − *gᵢ* *xᵢ*), in exact dyadic fixed-point arithmetic over the
  exact binary64 products. Floating-point cancellation or exponent-separated
  displacement rounding therefore cannot hide a wrong gradient. We test
  |*p* − *s*| ≤ *b* directly against the exact accumulator and round *p* once to
  binary64 only for reporting. If the arithmetic cannot be certified, we mark
  the sweep `UNRESOLVED`.
- Per-step budget *b*(*h*) = 64 ε_S / *h* + 10⁻⁴ |*s*|, where ε_S = 100 · 2⁻⁵².
- One-sided gap *q*(*h*) = (*S*(*x+*) − 2*S*(*x*) + *S*(*x−*)) / *h*, with
  Richardson extrapolation |2*q*(*h*) − *q*(2*h*)| ≤ 2(2*b*(*h*) + *b*(2*h*)) on the
  two finest steps to catch symmetric kinks or stale unperturbed scores that cancel
  in every centered difference.

Agreement requires all nine observations to share an identical valid branch
fingerprint with strictly positive margins, convergent finest-step slopes, Richardson
gap within budget, nonzero signal |*s*| > 4*b* when required, and |*p* − *s*| ≤ *b*
at both finest steps.

## Five tracked non-smooth and STE surfaces

Each observation records discrete decisions and normalized margins across the five
non-smooth or straight-through surfaces of `torch2fmodel`.

1. **Positive PCM16 straight-through clamp** (`torch2fmodel/functional.py`): sorted
   sample indices where `preds * 32768 > 32767` and minimum normalized margin to
   `32767`. On `(32767/32768, 1]`, the forward score is locally constant (`slope = 0`)
   while releases 0.9.2 to 0.9.6 pass an inward gradient. We require the verdict
   `MISMATCH` for them when we probe a clamped sample. Later releases return the
   derivative of the score, which is zero
   ([change](https://github.com/turian/torch2fmodel/pull/579)), so we require
   `AGREEMENT` and a gradient of exactly zero. At exactly `32767/32768` every version
   must pass the inward gradient, which
   [`later-derivative-claims`](../verification/later_derivatives.rs) checks.
2. **Integer dB truncation** (`torch2fmodel/detection.py`): exact integer
   `trunc(signed_db)` across retained frames, channels, and all 109 Basic bands, with
   minimum margin of `signed_db` to nonzero integer jump points `±1, ±2, ...`.
3. **Temporal max and modulation `.abs()` kinks** (`torch2fmodel/temporal.py` and
   `torch2fmodel/modulation.py`): ternary sign vectors (`'0'` `<`, `'1'` `>`, `'2'` `==`)
   for `filtered - excitation`, `compressed - prev.compressed` (with `_SafePow03`
   positivity margin), and `test_pattern - ref_pattern`.
4. **Detection sign/mask thresholds and `[0, 100]` clipping**
   (`torch2fmodel/detection.py`, `torch2fmodel/batch.py`, `torch2fmodel/score.py`):
   ternary sign vectors for `signed_db > 0`, `level > 0`, stereo `probability`/`steps`
   channel pooling winners, `pc > 0.5`, plus `adb_total_regime` and `score_clip_regime`.
5. **Chunk boundaries and batch/channel isolation** (`torch2fmodel/batch.py`):
   `frames`, `channels`, `bands`, and `chunk_frames` metadata, bit-identical scores
   and features, and gradients within 10⁻¹³ · (1 + ‖*g*‖∞) across `chunk_frames` in
   `{16, 7, 1}`. We also check `owned_vjp` exact-zero isolation on both `[2, 2, T]`
   (`channel_dim=None`) and staggered-length stereo `[2, 2, T]` (`channel_dim=-2`,
   `chunk_frames=7`, `active_frames` `26` vs `30`). For the staggered case we infer
   chunk-boundary lane compaction at `start=28` from the recomputed read plan and
   `torch2fmodel/batch.py:147-157`. We did not observe it directly via a hook.

When any branch entry differs between the unperturbed input and a perturbation,
`Branch::diff` reports `changed_entries` and the exact `first_change` (`field`,
`index`, `original`, `perturbed`). A zero margin alone yields `BRANCH_UNSTABLE` with
`changed_entries = 0` and `first_change = null`. Negative zero (`-0.0`) or nonfinite
margins are rejected as `InvalidTrace`.

## Live branch checks

We generate three additional [directional sweeps](../verification/waveform_sweeps.rs)
on 28 × 1024 samples per channel. Indices start at zero.

- In stereo, two independent sign sequences have reference magnitudes 0.2
  and estimate magnitudes 0.18 and 0.23. We perturb both channels. The right
  channel wins every probability comparison. The left wins seven of 3052
  step comparisons. We require a nonzero gradient on each channel and
  directional agreement with stable winners.
- At 0.99 gain on the first sign sequence, an impulse changes the raw score.
  All nine scores remain clipped at 100 and the whole gradient must be zero.
- On the original mono estimate scaled by ¼ we perturb just the final 1024
  samples. The positive 2⁻¹⁹ and 2⁻²⁰ steps change the integer dB value
  at frame 27, band 71 from 19 to 20. Other decisions also change.
  We require this particular jump and stable branches on both finer steps.
  We classify the sweep as `BRANCH_UNSTABLE` and make no claim of an
  isolated causal effect on the score.

## Feature-gradient share and bounded descent

On the interior smooth mono case, the verifier independently computes the closed-form
partials ∂raw/∂`AvgModDiff1B` and ∂raw/∂`ADBB` of `score_from_features`, checks that
`g_total` matches the linear combination `w_mod * g_mod + w_adb * g_adb` sample-by-sample,
and reports both L2 and directional shares of `AvgModDiff1B` versus `ADBB`. On the
pinned `torch2fmodel 0.9.4` wheel (`f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c`)
and pinned `turian/torch2fmodel@cbb776e88ec5a184317d57c1e2e69379181acae3` observer
(`e3e35da312c57ef199f7df114e928ef3b082dee308dab0e2dcc6c89dcb7d3b64`), CPU replay
measures `AvgModDiff1B` at `99.71%` L2 (`99.22%` directional) versus `ADBB` at
`0.29%` L2 (`0.78%` directional), with peak reconstruction residual `6.44e-15`.

For single-step bounded descent, we reconstruct
*x*_updated = clamp(*x* − (*g* / ‖*g*‖∞) · 2⁻²², −1, 1) and verify all three ordered
SHA-256 estimate digests (`original`, `no_update`, `updated`). We then revalidate
the following.

- The protocol identifier.
- Finite `peak_step` in `(0, 2]`, `start_peak` in `[0, 1]` (not `-0.0`) and
  `end_peak` against `estimate`.
- Non-empty `[-1, 1]` `estimate` bounds.
- `start_sha256` format and distinctness from `sample_digest(estimate)`.
- All three observation branch fingerprints, margins, and `[0, 100]` score bounds.
- The original sweep and descent rows agree, and the no-update row repeats
  the score, features, margin and branch exactly.
- The score decrease Δ exceeds `8 * SCORE_EPS`. We compare Δ to
  *g* · (*x* − *x*_updated) with exact split-product accumulation on the
  actual rounded displacement. The allowed difference in score units is
  8 ε_S + 10⁻⁴ Δ. This is a local tolerance for this step and signal.
  On the [0.9.5 CPU probe](https://modal.com/apps/turian/main/ap-oOuGeZ07cJ2tK0fY2Am3ty)
  we measured 0.0002886883 versus a first-order prediction of 0.0002887017.

`two_f_model` is a higher-is-better quality score on `[0, 100]`, so this `−g` step
intentionally lowers quality (`descent_delta = 2.8869e-4` on the pinned `0.9.4`
replay). Quality-maximizing training would step along `+g`.

## Running the controls and replay

We run the offline planted-mistake negative controls in `boundaries.yml`. They
take `< 1 s`.

```sh
cargo run --locked --bin waveform-gradient-claims -- --controls
```

We replay the nine protocol cases and check all four rounded gradient shares
(L2 and directional for each feature) on the pinned `torch2fmodel 0.9.4` and `0.9.5` wheels
in [pinned-claims.yml](../.github/workflows/pinned-claims.yml). We bind
each version to its own digest. For 0.9.5 the wheel SHA-256 is
`2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2`.
Both runs use the same observer.

```sh
waveform-gradient-claims inputs |
  python -I waveform_gradient.py --wheel torch2fmodel-0.9.4-py3-none-any.whl |
  waveform-gradient-claims check --wheel torch2fmodel-0.9.4-py3-none-any.whl --observer waveform_gradient.py
```
