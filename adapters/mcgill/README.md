# McGill PQevalAudio characterization claims and pin-keyed summary gate

[claims.rs](claims.rs) turns the measured McGill PQevalAudio Basic v1r0 findings from
[verify2fmodel#246](https://github.com/turian/verify2fmodel/issues/246) and
[verify2fmodel#259](https://github.com/turian/verify2fmodel/issues/259#issuecomment-7817981458)
into compact deterministic Rust checks. They run inside the existing PR test
suite, so they need no new CI workflow.

## Pin-keyed summary gate

[pins.json](pins.json) pins the McGill Basic v1r0 tarball digest
(`3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`), GNU Octave
`9.4.0` and FFmpeg `7.1.6` on Debian 13. In the [runtime replay](https://github.com/turian/verify2fmodel/issues/259#issuecomment-7880797652)
we reproduced the binary64 results for both unequal lengths and both
equal-length controls. Disabling data bounds reproduced the same error.
[characterization-summary.json](characterization-summary.json) is keyed by the
exact SHA-256 of `pins.json`, and [claims.rs](claims.rs) binds it directly to
two release-path sources.

- the authoritative release-path McGill archive constants
  `PINNED_MCGILL_SHA256` in [adapters/odaq/receipt.rs](../odaq/receipt.rs) and
  `PINNED_MCGILL` in [adapters/odaq/replay.rs](../odaq/replay.rs), and
- the newest committed release record under
  `results/torch2fmodel/*/odaq.json` ([0.9.10](../../results/torch2fmodel/0.9.10/odaq.json)).

In the version 2 summary we distinguish the current `runtime_replay_url`
and `pins_sha256` from the [original measurements](https://github.com/turian/verify2fmodel/blob/d88ce5b60887bd612db66b2e46b6a0ee1f0255a8/adapters/mcgill/characterization-summary.json)
under `lanes`. We preserve their [Octave 8.4.0 environment](https://github.com/turian/verify2fmodel/blob/d88ce5b60887bd612db66b2e46b6a0ee1f0255a8/adapters/mcgill/pins.json)
in `historical_lanes_pins_sha256`. The [ODAQ comparison](../../results/torch2fmodel/0.9.5/README.md)
used Octave 9.4.0 on the worker and files previously decoded with FFmpeg 6.1.1.

The gate reads neither `.github/workflows/odaq.yml`, which is scheduled for
retirement in [verify2fmodel#233](https://github.com/turian/verify2fmodel/issues/233),
nor a hardcoded copy of the frozen historical `0.9.1` record.
`cargo test --locked --bins` fails within milliseconds on any change to the
release-path McGill pin, on any newer release record that uses an updated Octave
or `ffmpeg` runtime, and on any bump to `pins.json` without a matching update to
`characterization-summary.json`. A forward re-pin updates both `pins.json`
and `characterization-summary.json`; an Octave re-pin ahead of a release also
names the newest record in `OCTAVE_BEFORE_PINS`, described below.

The newest record's trial, distinct-pair and retained-frame counts must also
equal those in the summary's ODAQ band-probability receipt.

We also reject a newest record made with an older Octave or `ffmpeg` than the
pins, with two exact exceptions in [claims.rs](claims.rs).

- `STAGED_FFMPEG` names FFmpeg 6.1.1, which decoded the pinned ODAQ stage. The
  record copies that banner from the stage manifest, so we accept it only
  together with the pinned manifest digest, and we reject any other banner
  beside that digest.
- `OCTAVE_BEFORE_PINS` is empty. When we re-pin Octave ahead of a release, we
  name the newest existing record and its Octave banner there.

## Unequal-length witness and `PQopt.DataBounds`

- **Regenerable unequal-length witness (`PQevalAudio.m:140`).** McGill prints
  `>>> Number of samples differ: using the minimum`, yet `PQ_Bounds` assigns
  `Ns = WAV(1).Nframe` on line `140`. On deterministic mono `48000 Hz` 16-bit
  PCM RIFF/WAVE `1000 Hz` sine prefixes (`s[n] = int16(round(16384.0 * sin(2 * pi * 1000 * n / 48000)))`,
  canonical 44-byte header, tie-free rounding):
  - `N = 8192` (`16428` bytes, SHA-256 `eb3ab317d2f2676c32d591f6cc595e41630e2bc0b569d26d5ba74e5367c0cdc2`)
  - `N = 4096` (`8236` bytes, SHA-256 `bc9a4977e54c80620d129fd41076e5fbcc4edac14742e127c9b7e9704736853f`)

  The shorter WAV is a prefix of the longer one, so the two streams are
  identical over the minimum length that McGill announces. Unmodified McGill
  under GNU Octave `8.4.0` nevertheless reports a nonzero `ADBB` in both
  orders of this unequal-length pair. We pinned `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`, `OPENBLAS_CORETYPE=Haswell`, `fftw('threads', 1)`, and
  `fftw('planner', 'estimate')` on FMA-capable x86-64 hosts.
  - `(8192, 4096)` scores `ADBB = 3.3609510895500123` (`0x400ae33a5328953d`,
    `ODG = -1.1729434965884389`, `0xbff2c460665e73a4`).
  - `(4096, 8192)` scores `ADBB = 3.335251796975415` (`0x400aae987e7f7a24`,
    `ODG = -0.73566682851724075`, `0xbfe78a9529277990`).
  - The equal-length `(8192, 8192)` and `(4096, 4096)` controls score `ADBB = 0.0`.

  These values reproduced at `0 ULP` across 6 independent Modal sandboxes
  spanning Zen 3 without AVX-512 and Zen 4 with AVX-512 in
  `ap-SzmOhiX3C8RMpw9OL4tTcb`. Two runtime settings move them. Leaving
  `OMP_NUM_THREADS` unset defaults GNU Octave `8.4.0` to
  `fftw('threads') = min(nproc, 3)` (`3` on `nproc >= 3` hosts), shifting those
  three outputs to `0xbff2c460665e731a`,
  `0x400aae987e7f7a25`, and `0xbfe78a95292777d8`. Disabling FMA in glibc
  `libm` shifts `(4096, 8192)` `ADBB` by `-1 ULP` to `0x400aae987e7f7a23`
  ([verify2fmodel#268#issuecomment-7823611582](https://github.com/turian/verify2fmodel/issues/268#issuecomment-7823611582)).
  [claims.rs](claims.rs) regenerates both WAVs in memory and verifies their exact
  byte lengths, prefix identity, SHA-256 digests, and pinned runtime contract on
  every test run. The live fail-closed WAV ingestion guard is tracked separately
  in [verify2fmodel#258](https://github.com/turian/verify2fmodel/issues/258).
  **Why we keep `OPENBLAS_CORETYPE=Haswell`.** The setting did not move a bit:
  `Haswell`, `Sandybridge`, `Nehalem`, `SSE2`, `Cooperlake` and `Zen` all
  agreed at `0 ULP` in those sandboxes, so the `0 ULP` result does not rest on
  it. We keep it because the recorded runtime contract names it, and it stops
  OpenBLAS from choosing kernels by host on inputs we did not measure. The
  cost is that Haswell kernels need AVX2, and forcing them on an x86-64 host
  without it raises `SIGILL`. The live ODAQ replay already refuses such a host
  before it starts Octave, because its [FMA check](../odaq/guards.rs) requires
  AVX2, so the setting excludes no further host there. A reader repeating the
  witness by hand on such a host must unset it, and that run is outside the
  measured configuration.
- **`PQopt.DataBounds` default and dead-branch typo (`PQevalAudio.m:27,148`).**
  `PQevalAudio.m` sets `PQopt.DataBounds = 1` unconditionally on line `27`.
  `PQopt.DataBounds = 0` is reachable only by editing the driver, where line
  `148` (`Lim = [Starts(1), StartS(1) + Ns - 1];`) fails with
  `'Starts' undefined near line 148, column 12`.

## Band-probability qualification receipts, guard checks, and numerical budget notes

- **Qualification-corpus band-probability receipts (`MEASURED`, Modal `ap-Uuy0ryep5XLTC8RdJ5ts84`).**
  On real qualification audio, no band probability left `[0, 1]`. Both
  `torch2fmodel` (`origin/main` `eb8e1038`, pre-guard and post-guard) and pinned
  McGill `MOV/PQmovPD.m` line `40` (`df2ffcbe…`, verified `0 ULP` observer
  invariance) produced `0` negative probabilities, `0` `-0.0` sign bits, `0`
  `[-4*eps, 0)` guard triggers, `0` values `> 1`, `0` non-finite values, and `0`
  zero/non-zero disagreements
  ([verify2fmodel#259#issuecomment-7824821714](https://github.com/turian/verify2fmodel/issues/259#issuecomment-7824821714)).
  The corpus covers all `392` stereo qualification trials. These are `210` ODAQ
  trials / `194` distinct pairs (`121,191` retained frames, `26,419,638` band
  evaluations, manifest `42ad571d…`) and `182` SASSEC pairs (`81,094` retained
  frames, `17,678,492` band evaluations, `SASSEC.zip` `775de730…`).
  - **ODAQ (`26,419,638` bands):** `min(raw_p) = 0.0`, `min(p > 0) = 2^-53 = 1.1102230246251565e-16` (`0x3ca0000000000000`), `zero_count = 3,883,904` (`14.701%`, all from `1 - 0.5^x` cancellation with `max(-expm1) = 5.5511e-17`), `p0.1 = p1 = 0.0` (`2^-53` / `2^-53` on `p > 0`), `min(1 - p) = 0.0` (`4,162,861` ones), max Torch-vs-McGill diff `1.4688e-13` overall and `2^-53` below `1e-6` (`max |Δ log10 p| = 8.6957e-6`, `max rel diff = 2.0022e-5`).
  - **SASSEC (`17,678,492` bands):** `min(raw_p) = 0.0`, `min(p > 0) = 2^-53 = 1.1102230246251565e-16` (`0x3ca0000000000000`), `zero_count = 4,869,302` (`27.544%`: `3,509,365` from `1 - 0.5^x` cancellation plus `1,359,937` with `x = 0`, comprising `1,359,884` (`218 × 6,238`) from the 14 identity pairs and `53` additional `x = 0` bands from non-identity pairs), `p0.1 = p1 = 0.0` (`2^-53` / `3·2^-53` on `p > 0`), `min(1 - p) = 0.0` (`4,555,293` ones), max Torch-vs-McGill diff `8.4754e-13` overall and `2^-53` below `1e-6` (`max |Δ log10 p| = 3.2037e-8`, `max rel diff = 7.3767e-8`).
  - All `1,522` McGill preroll frames (`469` ODAQ + `1,053` SASSEC) also had `0` negative and `0` non-finite probabilities (`min = 0.0`).
- **Missing-guard injection witness and guard checks.** Across a 7,194-band
  synthetic sweep under Octave `8.4.0` IEEE-754 round-to-nearest-even, `PQmovPD`
  produced `0` negative probabilities. However, `MOV/PQmovPD.m` has no `[0, 1]`
  guard. We injected `-2^-52 = -2.220446049250313e-16` (`0xbcb0000000000000`)
  across all 109 bands. This value is `1 ULP` above `1.0` reflected via
  `1.0 - (1.0 + 2^-52)`, distinct from `1 ULP` below `0.0`, which is
  `-2^-1074 ≈ -4.9406564584124654e-324`
  ([torch2fmodel#401](https://github.com/turian/torch2fmodel/issues/401)).
  McGill's `PQframeMOV` silently amplifies it `109×` to
  `Pc = -2.4202861936828413e-14` (`ADBB = 0`).
  `torch2fmodel.detection.pool_detection` raises `ValueError` on the same input.
  `validate_band_probabilities` enforces finite values in `[0, 1]` and rejects
  `-0.0`, matching the forward clamp in
  [torch2fmodel#408](https://github.com/turian/torch2fmodel/pull/408).
  [claims.rs](claims.rs) checks both the synthetic boundary witnesses and the
  seven transcribed summary boundary values from each committed ODAQ and SASSEC
  qualification receipt on every test run.
- **`1 - 0.5^x` cancellation and `L -> 0+` pole.** At `x = 1e-16`, exact
  `1 - 0.5^(1e-16) ≈ 6.931471805599453e-17 > 2^-54 ≈ 5.551115123125783e-17`.
  Correctly rounded IEEE-754 binary64 therefore evaluates `0.5^(1e-16) = 1 - 2^-53`,
  and naive `1 - 0.5^(1e-16) = 2^-53 ≈ 1.1102230246251565e-16`. The relative
  error is `~60.2%`, short of complete (`0.0` / `100%`) cancellation.
  Outward-rounded interval arithmetic (`octave-interval`) encloses the naive
  form in `[0, 2^-53]` (width `1.11e-16`), compared with
  `[6.9314718055994503e-17, 6.931471805599454e-17]` for
  `-expm1(x * ln(0.5))` (`3.0 × 10^15×` tighter). Complete binary64
  cancellation to `0.0` (`100%` relative error) begins once
  `1 - 0.5^x <= 2^-54`, that is, for
  `x <= -ln(1 - 2^-54) / ln(2) ≈ 8.008566259537294e-17`.
  [claims.rs](claims.rs) checks this at `x = 5e-17` and `8e-17`. In a
  [direct Octave evaluation](https://modal.com/apps/turian/main/ap-dB4pxeImxr5tnRYmTh4his),
  `1 - 0.5^x` returned zero for both, while `-expm1(x * ln(0.5))` gave
  `3.4657359027997264e-17` and `5.545177444479563e-17`. The smaller input
  puts the power about 0.19 of the spacing below 1 away from the rounding
  midpoint, compared with just 0.00053 for the larger input.
  As excitation level `L -> 0+`, McGill's `PQmovPD` sensitivity formula `s(L)`
  has an unbounded pole (evaluated directly in Octave `8.4.0` at `L = 1e-6` as
  `2723422434147.2407`, `0x4283d0c5039b19ed`).
- **PCM-reachable frame-6 ADB numerator witness (`MEASURED` trace,
  [verify2fmodel#349](https://github.com/turian/verify2fmodel/issues/349)).**
  In the archived pinned McGill PQevalAudio Basic v1r0 trace
  [`mcgill-trace-49228900211.json`](https://github.com/turian/torch2fmodel/blob/d2d4c47459d6bdfa89e69b0896e426ee3c7f643e/experiments/first-slice/results/mcgill-trace-49228900211.json)
  (SHA-256 `beae6287a96d0128e5c849b34eaed2bb09885395ba814ee3026ea59ae9764691`,
  `sustained.historical`, `driver_frame_limits = [1, 63]`), five detected
  frames (`1..=5`, `Pc > 0.5`) sum to `Qc_det = 906.0134643702683`, while
  undetected absolute frame `6` has `Pc = 0.03509891994944325 <= 0.5` and
  `Qc = 0.42118787961839865 > 0`. Summing `Qc` over all retained frames
  instead of detected frames alone increases `ADBB` by `+0.00020185`
  (`2.25816465 -> 2.25836650`) and lowers the raw and clipped 2f scores by
  `-0.005479` (`57.232754 -> 57.227275`, shifting the 3-decimal displayed
  score `57.233 -> 57.227`). [claims.rs](claims.rs) locks this PCM-reachable
  witness and planted negative controls on every test run. We also
  [replayed the same WAVs](../../verification/frame_edges.json) with
  torch2fmodel 0.9.4 and the pinned development snapshot. Both CPU and CUDA
  reproduced the detected-only result within 10⁻¹² points.
- **Analytical gain vs literal ITU 10-frame calibration (`RECOMPUTED` in binary64).**
  McGill's analytical `1019.5 Hz` Hann-window gain differs from the literal
  ITU-R BS.1387-1 §2.1.3 10-frame maximum DFT modulus calibration on a
  zero-phase binary64 sine by `-5.68 × 10^-7` (`-0.000005 dB` for
  `literal / analytical`). Equivalently, analytical gain is `+5.68 × 10^-7` /
  `+0.000005 dB` higher. For the sampled phases `45°` and `90°`, analytical gain was higher
  by `+1.24 × 10^-7` and `+5.69 × 10^-7`, respectively. Zero-phase PCM16
  quantization increased this difference to `+1.02 × 10^-6`
  (`+0.000009 dB`). End-to-end 2f score impact across corpora remains
  `UNMEASURED`.

## Bidirectional `torch2fmodel` mirror record

We tested unequal waveform lengths, invalid detection inputs, an out-of-range
band probability and non-finite samples against `torch2fmodel` on CPU and CUDA.
All `80/80` cases (`40` CPU + `40` CUDA) raised
`ValueError`. These were `40/40` CPU semantic rejections, `27/40` CUDA semantic
rejections on `two_f_model`, `TwoFModel`, and `score_batch`, and `13/40` CUDA
CPU-only tensor-guard rejections on `score`, `mcgill_detection`, and
`pool_detection`. The full record is at
[verify2fmodel#259#issuecomment-7817981458](https://github.com/turian/verify2fmodel/issues/259#issuecomment-7817981458),
with Modal L4 spend receipt
[torchzimtohrli#229#issuecomment-7817831234](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7817831234)
(`ap-3Dp4wbBITrXRtwBY2DhRfx`, `torch2fmodel` `ef6edea87b3ed6e8956377584dab9821bd0407ba`).
