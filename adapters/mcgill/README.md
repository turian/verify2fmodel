# McGill PQevalAudio characterization claims and pin-keyed summary gate

We lock in the measured McGill PQevalAudio Basic v1r0 findings from
[verify2fmodel#246](https://github.com/turian/verify2fmodel/issues/246) as
compact deterministic Rust checks in [claims.rs](claims.rs), running inside the
existing PR test suite without adding a new CI workflow.

## Pin-keyed summary gate

[pins.json](pins.json) pins the McGill Basic v1r0 tarball digest
(`3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`), GNU Octave
`8.4.0`, and `ffmpeg 6.1.1-3ubuntu5`.
[characterization-summary.json](characterization-summary.json) is keyed by the
exact SHA-256 of `pins.json` and cross-checked against
[.github/workflows/odaq.yml](../../.github/workflows/odaq.yml) and
[results/torch2fmodel/0.9.1/odaq.json](../../results/torch2fmodel/0.9.1/odaq.json).
Any pin bump fails `cargo test --locked --bins` in milliseconds until the
persistent Octave lane
([torch2fmodel#409](https://github.com/turian/torch2fmodel/issues/409)) is
re-run and the summary is updated.

## Unequal-length pairs and `PQopt.DataBounds`

- **Unequal-length witness (`PQevalAudio.m:141`).** McGill prints
  `>>> Number of samples differ: using the minimum`, yet `PQ_Bounds` assigns
  `Ns = WAV(1).Nframe`. On identical 1 kHz sine prefixes of lengths
  `(8192, 4096)` and `(4096, 8192)`, McGill reads past EOF with zero-padding and
  scores `ADBB = 3.35801` and `3.332` instead of `0.0`. `torch2fmodel` rejects
  mismatched lengths with `ValueError` on both CPU and CUDA.
- **`PQopt.DataBounds` default and dead-branch typo (`PQevalAudio.m:149`).**
  We require the default `PQopt.DataBounds = 1`. Setting `PQopt.DataBounds = 0`
  reaches an undefined-variable typo `Starts(1)` (instead of `StartS(1)`), which
  we encode as a planted-mistake negative control.

## Probability range invariant and numerical budget notes

- **Non-negative band probabilities.** Across a 7,194-band sweep under Octave
  8.4 IEEE-754 round-to-nearest-even, `PQmovPD` produced `0` negative
  probabilities. However, `MOV/PQmovPD.m` has no `[0, 1]` guard: injecting the
  `-1 ULP` probability `-2.220446049250313e-16` (`0xbcb0000000000000`,
  [torch2fmodel#401](https://github.com/turian/torch2fmodel/issues/401)) across
  all 109 bands is silently amplified `109×` by McGill's `PQframeMOV` to
  `Pc = -2.4202861936828413e-14` (`ADBB = 0`), whereas
  `torch2fmodel.detection.pool_detection` raises `ValueError`.
- **`1 - 0.5^x` cancellation and `L -> 0+` pole.** At `x = 1e-16`, naive
  `1 - 0.5^x` suffers 100% cancellation (interval width `1.11e-16`), while
  `-expm1(x * ln(0.5))` encloses `[6.9314718055994503e-17, 6.931471805599454e-17]`
  (`3.0 × 10^15×` tighter). As excitation level `L -> 0+`, the sensitivity
  expression `5.95072 * (6.39468 / L)^1.71332` has an unbounded pole
  (`s > 2.72 × 10^12` at `L = 1e-6`).
