# McGill PQevalAudio characterization claims and pin-keyed summary gate

We lock in the measured McGill PQevalAudio Basic v1r0 findings from
[verify2fmodel#246](https://github.com/turian/verify2fmodel/issues/246) and
[verify2fmodel#259](https://github.com/turian/verify2fmodel/issues/259#issuecomment-7817981458)
as compact deterministic Rust checks in [claims.rs](claims.rs), running inside
the existing PR test suite without adding a new CI workflow.

## Pin-keyed summary gate

[pins.json](pins.json) pins the McGill Basic v1r0 tarball digest
(`3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`), GNU Octave
`8.4.0`, and `ffmpeg 6.1.1-3ubuntu5`.
[characterization-summary.json](characterization-summary.json) is keyed by the
exact SHA-256 of `pins.json`, and [claims.rs](claims.rs) binds it directly to:

- the authoritative release-path McGill archive constants
  `PINNED_MCGILL_SHA256` in [adapters/odaq/receipt.rs](../odaq/receipt.rs) and
  `PINNED_MCGILL` in [adapters/odaq/replay.rs](../odaq/replay.rs), and
- the newest committed release record under
  `results/torch2fmodel/*/odaq.json` (`0.9.2` today).

We do **not** read `.github/workflows/odaq.yml` (scheduled for retirement in
[verify2fmodel#233](https://github.com/turian/verify2fmodel/issues/233)) and do
**not** hardcode the frozen historical `0.9.1` record. Any change to the
release-path McGill pin, any newer release record using an updated Octave or
`ffmpeg` runtime, or any bump to `pins.json` without updating
`characterization-summary.json` fails `cargo test --locked --bins` in
milliseconds, while an honest forward re-pin of both `pins.json` and
`characterization-summary.json` succeeds cleanly.

## Unequal-length witness and `PQopt.DataBounds`

- **Regenerable unequal-length witness (`PQevalAudio.m:140`).** McGill prints
  `>>> Number of samples differ: using the minimum`, yet `PQ_Bounds` assigns
  `Ns = WAV(1).Nframe` on line `140`. On deterministic mono `48000 Hz` 16-bit
  PCM RIFF/WAVE `1000 Hz` sine prefixes (`s[n] = int16(round(16384.0 * sin(2 * pi * 1000 * n / 48000)))`,
  canonical 44-byte header, tie-free rounding):
  - `N = 8192` (`16428` bytes, SHA-256 `eb3ab317d2f2676c32d591f6cc595e41630e2bc0b569d26d5ba74e5367c0cdc2`)
  - `N = 4096` (`8236` bytes, SHA-256 `bc9a4977e54c80620d129fd41076e5fbcc4edac14742e127c9b7e9704736853f`)

  Unmodified McGill under GNU Octave `8.4.0` scores `ADBB = 3.3609510895500123`
  (`0x400ae33a5328953d`, `ODG = -1.1729434965884389`) on `(8192, 4096)` and
  `ADBB = 3.335251796975415` (`0x400aae987e7f7a24`, `ODG = -0.73566682851724075`)
  on `(4096, 8192)`, versus `ADBB = 0.0` on equal-length `(8192, 8192)` and
  `(4096, 4096)` controls (Modal `ap-zMriJs1iGCpbLznztnI1ui`). [claims.rs](claims.rs)
  regenerates both WAVs in memory and verifies their exact byte lengths, prefix
  identity, and SHA-256 digests on every test run. The live fail-closed WAV
  ingestion guard is tracked separately in
  [verify2fmodel#258](https://github.com/turian/verify2fmodel/issues/258).
- **`PQopt.DataBounds` default and dead-branch typo (`PQevalAudio.m:27,148`).**
  `PQevalAudio.m` sets `PQopt.DataBounds = 1` unconditionally on line `27`.
  `PQopt.DataBounds = 0` is reachable only by editing the driver, where line
  `148` (`Lim = [Starts(1), StartS(1) + Ns - 1];`) fails with
  `'Starts' undefined near line 148, column 12`.

## Band-probability guard unit checks and numerical budget notes

- **Guard unit checks and missing corpus observation.** Across a 7,194-band
  sweep under Octave `8.4.0` IEEE-754 round-to-nearest-even, `PQmovPD` produced
  `0` negative probabilities. However, `MOV/PQmovPD.m` has no `[0, 1]` guard:
  injecting `-2^-52 = -2.220446049250313e-16` (`0xbcb0000000000000`,
  [torch2fmodel#401](https://github.com/turian/torch2fmodel/issues/401)) across
  all 109 bands is silently amplified `109×` by McGill's `PQframeMOV` to
  `Pc = -2.4202861936828413e-14` (`ADBB = 0`), whereas
  `torch2fmodel.detection.pool_detection` raises `ValueError`.
  `validate_band_probabilities` enforces finite values in `[0, 1]` and also
  rejects `-0.0` as a sign-bit convention matching the forward clamp in
  [torch2fmodel#408](https://github.com/turian/torch2fmodel/pull/408) (neither
  unmodified McGill nor `pool_detection` at `ef6edea8` rejects `-0.0`).
  **Missing observation**: `validate_band_probabilities` currently runs unit
  checks and the synthetic `-1 ULP` replay only; no observed band probabilities
  from qualification corpora reach it yet because release `odaq.json` receipts
  store aggregate MOVs. Wiring observed corpus band probabilities is tracked in
  [torch2fmodel#409](https://github.com/turian/torch2fmodel/issues/409) and
  [verify2fmodel#259](https://github.com/turian/verify2fmodel/issues/259).
- **`1 - 0.5^x` cancellation and `L -> 0+` pole.** At `x = 1e-16`, naive
  `1 - 0.5^x` suffers 100% cancellation (interval width `1.11e-16`), while
  `-expm1(x * ln(0.5))` encloses `[6.9314718055994503e-17, 6.931471805599454e-17]`
  (`3.0 × 10^15×` tighter). As excitation level `L -> 0+`, McGill's `PQmovPD`
  sensitivity `s(L)` has an unbounded pole (`2723422434147.2407`,
  `0x4283d0c5039b19ed`, at `L = 1e-6`).

## Bidirectional `torch2fmodel` mirror record

Recorded in full at
[verify2fmodel#259#issuecomment-7817981458](https://github.com/turian/verify2fmodel/issues/259#issuecomment-7817981458)
with Modal L4 spend receipt
[torchzimtohrli#229#issuecomment-7817831234](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7817831234)
(`ap-3Dp4wbBITrXRtwBY2DhRfx`, `torch2fmodel` `ef6edea87b3ed6e8956377584dab9821bd0407ba`):
`80/80` cases (`40` CPU + `40` CUDA) raised `ValueError` (`40/40` CPU semantic
rejections; `27/40` CUDA semantic rejections on `two_f_model`, `TwoFModel`, and
`score_batch` plus `13/40` CUDA CPU-only tensor-guard rejections on `score`,
`mcgill_detection`, and `pool_detection`).
