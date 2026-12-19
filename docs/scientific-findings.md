# Scientific findings and benchmark summary

We collect the measured standard-conformance, psychoacoustic, cross-corpus listening, and speed/memory findings for [torch2fmodel](https://github.com/turian/torch2fmodel) against pinned McGill `PQevalAudio-v1r0`, pinned McGill C `AFsp-v9r0`, and [torchzimtohrli](https://github.com/turian/torchzimtohrli). Every claim below is labelled `MEASURED` (executed runs), `OBSERVED` (byte-verified primary standards or upstream records), or `UNMEASURED` (explicitly untested regimes). No third-party audio or raw listener ratings are committed to this repository; archival terms and SHA-256 digests live in [docs/provenance.md](provenance.md), and reference defects and Class A/B/C status live in [docs/reference-bugs.md](reference-bugs.md).

## Headline summary

| Area | Headline result (`torch2fmodel 0.9.3`) | Primary record |
| --- | --- | --- |
| **Official ITU-R BS.1387 Basic conformance (`16` pairs)** | `OBSERVED`/`MEASURED`: All `16` pairs are publicly ungated and `32/32` byte-identical between BS.1387-1 and BS.1387-2 (`COPYRIGHT_1.RTF` forbids redistribution). Pinned McGill MATLAB `PQevalAudio-v1r0` passes **`1/16`** (`0/16` after Table 6 fixes) and McGill C `AFsp-v9r0` passes **`1/16`**, corroborating AudioLabs’ April 2020 recalibration to McGill features. `torch2fmodel 0.9.3` reproduces McGill `v1r0` within **`2.22e-16` CPU / `4.44e-16` L4 GPU** on `ADBB` and **`2.84e-14`** on `2f` across all `16` items. | [ITU conformance audit](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029) · [reference-bugs.md](reference-bugs.md#mcgill-pqevalaudio-v1r0-and-afsp-v9r0-pass-only-116-official-itu-r-bs1387-basic-conformance-items) |
| **Table 6 critical-band transcription audit & SASSEC `182`-pair sensitivity** | `OBSERVED`/`MEASURED`: BS.1387-1 and BS.1387-2 Table 6 have `0/109` differences, while McGill `PQCB.m` (`AFsp-v9r0` `CB/PQCB.h`) hardcodes **four** transcription typos (`fu[28]`, `fl[66]`, `fu[70]`, and center frequency `fc[100]`). Fixing the three band edges jointly shifts `168/182` SASSEC scores (max `0.080375`, ~`99.5%` from `fu[70]`) with **`0/1,092` within-reference** and **`0/16,471` global** rank flips, and shifts ITU `2f` by up to `0.3327` clipped / `0.9016` raw; fixing `fc[100]` alone shifts `2f` by at most **`2.947e-7`**. | [SASSEC sensitivity](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7835855212) · [ITU conformance audit](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029) · [reference-bugs.md](reference-bugs.md#four-mcgill-pqcbm-table-6-frequencies-differ-from-itu-r-bs1387-1-and-bs1387-2) |
| **69-probe psychoacoustic blind-spot suite** | `MEASURED`: L4 CUDA matches CPU within **`6.39e-13`** across `69/69` probes; CPU matches pinned McGill Octave `8.4.0` within `1.05e-02` across `39/39` probes (PCM16 WAV quantization of `preds` in Octave vs unquantized `f32`). Confirms strong simultaneous masking and SNR/LPF/clipping monotonicity alongside four major blind spots/sensitivities: silent-reference `100.0`, polarity/`(L, -R)` `100.0`, `-48 dBFS` quiet-signal floor `100.0`, and severe pure-delay collapse (`> 4` samples). | [Psychoacoustic & benchmark sweep](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) |
| **Open cross-corpus human listening validation** | `MEASURED` & `UNMEASURED`: Matches `torchzimtohrli` globally on held-out `EARS-EMO-OpenACE` (`|ρ| = 0.7437`) while leading within-trial (`0.7889` vs `0.7000`); on held-out `SEBASS-DB` subsets, `torch2fmodel` leads on `2/4` (`SiSEC08` `0.8737` vs `0.8414`, `SiSEC18` `0.7957` vs `0.6858`) while `torchzimtohrli` leads on `SAOC` (`0.8044` vs `0.7838`) and `PEASS-DB` (`0.5202` vs `0.4393`), alongside `torch2fmodel`’s exposed calibration subset `SASSEC` (`0.8999` vs `0.8797`). Drops sharply on VoIP/packet-loss corpora with extensive length mismatches (`NISQA_TEST_FOR` `0.3328` with `80/240` length mismatches, `NISQA_TEST_P501` `0.3896` with `96/240` length mismatches, trailing `torchzimtohrli` by `-0.31`; inferred to reflect the pure-delay sensitivity measured in the psychoacoustic suite, while per-item delay attribution on NISQA is `UNMEASURED`). `WASPAA 2025` (Zenodo `403`) and full 4-cohort `ODAQ` listener stats remain explicitly `UNMEASURED`. | [Psychoacoustic & benchmark sweep](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) · [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948) |
| **Speed & memory frontier (Modal L4 + `8` vCPU)** | `MEASURED`: `torch2fmodel` is **`103×–116×`** faster than persistent McGill Octave `PQevalAudio-v1r0` on `1`-thread CPU (`13.0x–14.1x` vs `0.12x–0.13x` RTF), **`~626×–730×`** faster on batched `8`-thread CPU (`76.5x–91.6x` RTF), and **`~5,300×`** faster on L4 CUDA at `B = 64 × 10 s` (**`656.5x` RTF**, `974.8 ms`, `1,566.6 MiB` VRAM). Batched forward+backward on L4 reaches `63.1x` RTF at `B = 8 × 5 s` (`633.8 ms`, `979.1 MiB`). | [Psychoacoustic & benchmark sweep](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) |
| **Binary64 subnormal decay & FTZ sensitivity (`torch2fmodel 0.9.4`)** | `MEASURED`: On `>= 5.8 s` of silence or hop-periodic stationary tones, all `109/109` bands in `ModulationState.change` enter IEEE-754 binary64 subnormals (`frame 275` band `108` through `frame 1,795` band `0`); under round-to-nearest-even (`0.5 < r < 0.75`, `max r <= 0.6727`), bands `0..=3` trap permanently at the period-1 fixed point `2^-1074` (`0x0000000000000001`) while bands `4..=108` underflow to `+0.0`, mirrored by pinned McGill `PQevalAudio-v1r0` (Octave `8.4.0`). `torch.set_flush_denormal(True)` shifts `AvgModDiff1B`, `ADBB`, `2f`, VJP, and HVP by **`0.0` (`0 ULP`)**, with no AMD Zen 3 (`0.98×`) or NVIDIA L4 FP64 (`0.99×`) slowdown. | [Subnormal & FTZ audit](https://github.com/turian/verify2fmodel/issues/325#issuecomment-7860709802) · [reference-bugs.md](reference-bugs.md#mcgill-modulationstatechange-and-standalone-temporal_spread-binary64-subnormal-decay-and-period-1-fixed-point) · [PR #334](https://github.com/turian/verify2fmodel/pull/334) |

---

## 1. ITU-R BS.1387-1 / BS.1387-2 conformance and Table 6 audit (`OBSERVED` / `MEASURED`)

Full provenance, per-file SHA-256 digests, and per-item scores are recorded in [verify2fmodel#294#issuecomment-7837554029](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029), [docs/provenance.md](provenance.md#itu-r-bs1387-1-and-bs1387-2-conformance-archives), and [docs/reference-bugs.md](reference-bugs.md#mcgill-pqevalaudio-v1r0-and-afsp-v9r0-pass-only-116-official-itu-r-bs1387-basic-conformance-items).

### Conformance summary across all `16` official ITU-R BS.1387 pairs (`|DI - DI_ref| < 0.02`, §7.4)

| Implementation / arm | Status | Passed (`\|ΔDI\| < 0.02`) | Passing item(s) | Max `\|ΔDI\|` (item) | Median `\|ΔDI\|` | Notes |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Pinned McGill MATLAB `PQevalAudio-v1r0` (canonical `PQCB.m`, Octave `8.4.0`, 1-thr) | `MEASURED` | **`1 / 16`** | `gcodcla.wav` (`+0.0183`) | `2.0544` (`ncodsfe.wav`) | `0.0804` | `max \|ΔODG\| = 0.8893`; `ClipMOV = 1` changes `0/16` items |
| McGill MATLAB `PQevalAudio-v1r0` (3 band edges or all 4 Table 6 typos fixed) | `MEASURED` | **`0 / 16`** | — | `2.0545` (`ncodsfe.wav`) | `0.0800` | `gcodcla.wav` shifts `+0.0183 → +0.0221`; `3edge` shifts `DI` by up to `0.01970` (`lcodpip.wav`) |
| Pinned McGill C `AFsp-v9r0` | `MEASURED` | **`1 / 16`** | `mcodcla.wav` (`-0.0180`) | `2.1590` (`ncodsfe.wav`) | — | Agrees with MATLAB `v1r0` on `ADBB`/`AvgModDiff1B` to `5–6` sig. digits; `EHSB` `~2×` higher |
| Upstream published `GstPEAQ` Basic (`HSU-ANT/gstpeaq` XML) | `OBSERVED` (not re-executed) | `2 / 16` | `acodsna.wav`, `gcodcla.wav` | `0.762` (`lcodpip.wav`) | — | Against McGill 3-edge (`16` items): `10/16` agree within `0.0002–0.0089` DI; `3/16` (`acodsna` `-0.845`, `bcodtri` `-1.133`, `ncodsfe` `-2.020`) separate both McGill builds from ITU/`GstPEAQ`; `1/16` (`fcodtr2` `-0.343`) separates canonical (`-0.2462`) and 3-edge (`-0.2581`) McGill MATLAB from ITU (`-0.045`) and `GstPEAQ` (`+0.085`), whereas C `AFsp-v9r0` scores `+0.101` (within `0.016` of `GstPEAQ`); `2/16` (`fcodsb1` `-0.069`, `scodclv` `-0.119`) show smaller intermediate gaps |

Across all `16` official ITU conformance items (`MEASURED`), `torch2fmodel 0.9.3` matches pinned McGill `PQevalAudio-v1r0` to `≤ 2.220e-16` CPU / `≤ 4.441e-16` L4 GPU on `ADBB`, `≤ 1.421e-14` CPU on `canonical` (`≤ 2.487e-14` CPU across all four `PQCB` arms: `canonical`, `3edge`, `4fix`, `fc100_only`) and `≤ 3.020e-14` L4 GPU on `AvgModDiff1B`, and `≤ 2.842e-14` on both raw and clipped `2f` (with `0.0` scalar-vs-batch difference on CPU). Because neither McGill implementation satisfies ITU-R BS.1387 Basic conformance and PEAQ implementations are not interchangeable, we retain `mcgill_v1r0_audiolabs2020` as the canonical default profile matching AudioLabs’ April 2020 recalibration.

### Four `PQCB.m` Table 6 discrepancies and SASSEC `182`-pair ranking sensitivity (`OBSERVED` / `MEASURED`)

ITU-R BS.1387-1 (PDF pp. 37–39; printed pp. 37–39) and BS.1387-2 (PDF pp. 38–40; printed pp. 36–38) have `0/109` Table 6 differences (`OBSERVED`). McGill `PQCB.m` (and `AFsp-v9r0` `CB/PQCB.h`, mirrored in `torch2fmodel/_basic_bands.py`) hardcodes four transcription typos, verified bit-for-bit against all 327 ITU Table 6 entries with 19 planted negative controls in [verification/constant_tables.rs](../verification/constant_tables.rs):

- `fu[28]`: `933.113` → `933.119 Hz` (`+0.006 Hz`; analytical `933.119 Hz`)
- `fl[66]`: `3853.817` → `3853.348 Hz` (`-0.469 Hz`; analytical `3853.347 Hz`)
- `fu[70]`: `4643.482` → `4616.482 Hz` (`-27.000 Hz`; analytical `4616.481 Hz`)
- `fc[100]`: `13294.850` → `13296.850 Hz` (`+2.000 Hz`; analytical `13296.848 Hz`)

On the `16` ITU items (`MEASURED`), fixing `fc[100]` alone shifts `DI` by at most `1.003e-7`, `ADBB` by `8.457e-9`, `AvgModDiff1B` by `4.808e-7`, and `2f` by `2.947e-7`, compared with up to `0.01970` DI (`98.5%` of the `±0.02` budget) and `0.3327` clipped / `0.9016` raw `2f` points for the three band-edge typos. Across all `182` SASSEC pairs (`MEASURED`, [verify2fmodel#294#issuecomment-7835855212](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7835855212); canonical parity `0/182` mismatches vs published 3-decimal `ReferenceNumbers.csv`):

| Arm (vs canonical McGill `PQCB.m`) | Changed pairs (`clipped`) | Max `\|Δ clipped\|` | Mean / median `\|Δ\|` (`168` non-id) | Within-ref flips (`1,092` pairs) | Global flips (`16,471` pairs) | Tightest margin (`wdrums_inst_sim_3` `Algo1` vs `Algo3`, canon `0.022905`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **All 3 BS.1387-1 edges jointly** | `168 / 182` | **`0.080375`** | `0.009721` / `0.005528` | **`0 / 1,092`** (`min τ_b = 1.0000`) | **`0 / 16,471`** | `0.014333` (`-37.4%`, no flip) |
| Band `70` upper only (`-27.000 Hz`) | `168 / 182` | `0.080724` | `0.009930` / `0.005749` | **`0 / 1,092`** | `1 / 16,471`\* | `0.014524` (`-36.6%`, no flip) |
| Band `66` lower only (`-0.469 Hz`) | `168 / 182` | `0.004248` | `0.000390` / `0.000273` | **`0 / 1,092`** | `0 / 16,471` | `0.022377` (`-2.3%`, no flip) |
| Band `28` upper only (`+0.006 Hz`) | `168 / 182` | `0.000273` | `0.000011` / `0.000005` | **`0 / 1,092`** | `0 / 16,471` | `0.022905` (`+0.0%`, no flip) |

\* The single cross-reference global flip under band-70-only (`orig/male_inst_sim_2.wav :: Algo4` vs `orig/nodrums_inst_sim_2.wav :: Algo4`, gap `+0.000549 → -0.000401`) reverses back to `0` global flips when all three edges are applied jointly.

---

## 2. Deterministic 69-probe psychoacoustic blind-spot suite (`MEASURED`)

Evaluated at `48 kHz` on a `3.0 s` harmonic+chirp+transient probe at `-6 dBFS` on `torch2fmodel 0.9.3` (CPU and NVIDIA L4 CUDA), pinned McGill `PQevalAudio-v1r0` (GNU Octave `8.4.0`, single-thread), and `torchzimtohrli 0.9.2` ([verify2fmodel#295#issuecomment-7838752621](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621), paired with [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948)). Across all `69/69` probes, L4 CUDA matches CPU within `6.39e-13`; across `39/39` probes run through Octave, CPU matches McGill within `1.05e-02` (typical `~1e-4`–`3e-3`, arising from PCM16 WAV quantization of `preds` in Octave vs unquantized `f32` `preds` in `two_f_model`).

| Category | Probe | `torch2fmodel` CPU | `torch2fmodel` L4 vs CPU | McGill Octave `v1r0` | `\|Δ CPU−Ref\|` | `torchzimtohrli` CPU |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Identity / silence | `identity (x, x)` / `pure_silence (0, 0)` | `100.0000` / `100.0000` | `≤ 6.39e-13` | `100.0000` / `100.0000` | `0.00e+00` | `0.000000` / `0.000000` |
| Silent-ref ceiling | `silent_ref (0, x)` vs `silent_deg (x, 0)` | **`100.0000`** vs `6.6693` | `≤ 6.39e-13` | **`100.0000`** vs `6.6693` | `0.00e+00` | `0.050722` vs `0.050722` |
| Trailing noise | `trailing_interference` (ref silent `1.5–3.0 s`) | `29.5072` | `≤ 6.39e-13` | `29.5177` | `1.05e-02` | `0.013446` |
| Polarity / phase | `polarity_invert (x, -x)` vs `allpass_phase_scramble` | **`100.0000`** vs `3.2479` | `≤ 6.39e-13` | **`100.0000`** vs `3.2479` | `≤ 1.14e-05` | `0.000000` vs `0.035983` |
| Pure delay | `1 / 4 / 16 / 48` samp (`0.02–1.0 ms`) | `100.0 / 100.0 / 97.40 / 87.36` | exact (`≤ 0`) | `100.0 / — / 97.40 / 87.36` | `≤ 3.9e-04` | `0 / 0 / 5e-6 / 4.8e-5` |
| Pure delay | `240 / 480 / 1024` samp (`5–21.3 ms`) | `74.30 / 60.98 / 44.76` | exact (`≤ 1.4e-14`) | `— / 60.98 / 44.76` | `≤ 3.8e-03` | `8.6e-4 / 2.2e-4 / 7.5e-4` |
| Pure delay | `2042 / 2043 / 2044 / 4800` samp (`42.5–100 ms`) | `30.474 / 30.460 / 30.446 / 16.255` | exact (`≤ 1.4e-14`) | `30.474 / 30.460 / 30.446 / 16.256` | `≤ 3.7e-04` | `2.83e-3 .. 3.39e-3` |
| Gain scaling | `-12 / -6 / -3 / -0.5 / +0.5 / +3 / +6 dB` | `28.04 / 38.91 / 49.46 / 100.0 / 100.0 / 47.49 / 34.89` | exact (`≤ 1.4e-14`) | `28.03 / 38.91 / — / 100.0 / — / — / 34.89` | `≤ 2.2e-03` | `1.1e-3 .. 1e-6 .. 4.1e-4` |
| AWGN SNR (`-12 dBFS`) | `60 / 40 / 30 / 20 / 10 / 0 dB` | `100.0 / 59.70 / 38.13 / 23.51 / 12.76 / 3.77` | exact (`≤ 1.4e-14`) | `100.0 / 59.69 / — / 23.51 / — / 3.77` | `≤ 4.5e-03` | `1.4e-5 .. 0.03367` |
| LPF cutoff | `16 / 12 / 8 / 7 / 4 / 3.5 kHz` | `100.0 / 71.20 / 66.95 / 58.49 / 42.55 / 38.81` | exact (`≤ 1.4e-14`) | `100.0 / — / 66.95 / — / 42.55 / —` | `≤ 1.9e-03` | `1.3e-5 .. 0.01988` |
| Joint level (`20 dB` SNR) | `-48 / -36 / -24 / -12 / -6 / 0 dBFS` | **`100.0`** `/ 50.82 / 29.92 / 23.50 / 22.11 / 21.12` | exact (`≤ 1.4e-14`) | `100.0 / — / 29.92 / — / — / 21.12` | `≤ 3.6e-03` | `8.7e-4 .. 0.01429` |
| Simultaneous masking | `1 kHz` masker + `1.05 kHz` in-band vs `4.0 kHz` out-of-band | `100.0000` vs `42.5818` | exact (`≤ 6.4e-13`) | `100.0000` vs `42.5787` | `3.18e-03` | `4e-6` vs `0.01169` |
| Hard clipping | `-9 / -12 / -18 dBFS` | `43.46 / 22.27 / 16.99` | exact (`≤ 7.1e-15`) | `— / — / 16.99` | `7.04e-04` | `2.2e-3 / 9.7e-3 / 2.1e-2` |
| Stereo spatial | `identity / swap (R,L) / pol (L,-R) / mono` | `100.0 / 2.94 / 100.0 / 13.02` | exact (`0`) | `100.0 / 2.94 / 100.0 / 13.02` | `≤ 3.0e-04` | `0 / 0.0782 / 0 / 0.0371` |
| Asymmetry | `awgn20 (x,y)` vs `(y,x)`; `lpf4k`; `gain_-6dB` | `23.51` vs `24.50`; `42.55` vs `29.69`; `38.86` vs `36.97` | exact (`≤ 7.1e-15`) | `23.51` vs `24.50`; —; — | `≤ 3.1e-03` | symmetric on all three |

---

## 3. Open cross-corpus human listening validation (`MEASURED` & `UNMEASURED`)

Full correlation methodology and cluster-bootstrap CIs are reported in [verify2fmodel#295#issuecomment-7838752621](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) (paired with [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948)).

| Corpus (`N`, `K` clusters) | Exposure (`2f`) | `torch2fmodel` Global `\|ρ\|` [95% CI] | Within-trial `\|ρ\|` | Global `\|τ_b\|` [95% CI] | Raw `\|r\|` | P.1401 `r` (LORO) | P.1401 RMSE (LORO) | `torchzimtohrli` Global `\|ρ\|` |
| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: |
| **`mcernak/EARS-EMO-OpenACE`** (`48 kHz` speech codecs, `N=144`, `K=36`, `0` len mismatches) | held-out | `0.7437` `[0.698, 0.791]` | **`0.7889`** | `0.5338` `[0.486, 0.594]` | `0.7569` | `0.7929` (`0.7842`) | `14.34` (`14.60`) | `0.7437` |
| **`NISQA_TEST_FOR`** (`48 kHz` VoIP/noise, `N=240`, `K=240`, `80` len mismatches) | held-out | `0.3328` `[0.200, 0.462]` | `0.0203` | `0.2438` `[0.152, 0.340]` | `0.4499` | `0.4589` (`0.4429`) | `0.769` (`0.777`) | `0.6392` |
| **`NISQA_TEST_P501`** (`48 kHz` P.501 VoIP, `N=240`, `K=4`, `96` len mismatches) | held-out | `0.3896` `[0.300, 0.442]` | `0.0842` | `0.2873` `[0.228, 0.333]` | `0.5252` | `0.5328` (`0.5265`) | `0.862` (`0.866`) | `0.7007` |

**`SEBASS-DB` (`audiolabs-erlangen.de`, source separation) global `|ρ|` (`MEASURED`; Kendall `τ_b`, P.1401 `r`/RMSE, and CIs `UNMEASURED` due to worker timeout before JSON return):**

| `SEBASS-DB` subset | `N` | Exposure (`2f`) | `torch2fmodel` Global `\|ρ\|` | `torchzimtohrli` Global `\|ρ\|` |
| --- | ---: | --- | ---: | ---: |
| `SASSEC` | `168` | **EXPOSED calibration corpus** (Kastner 2024 §7.8.2) | `0.8999` | `0.8797` |
| `SiSEC08` | `140` | held-out | `0.8737` | `0.8414` |
| `SiSEC18` | `120` | held-out | `0.7957` | `0.6858` |
| `SAOC` | `276` | held-out | `0.7838` | `0.8044` |
| `PEASS-DB` | `70` | held-out | `0.4393` | `0.5202` |

**Explicitly `UNMEASURED` regimes:**
- **`WASPAA 2025 Metrics Bake-Off`** (Zenodo `15843080` / `24332144`): `UNMEASURED` — Zenodo returned `HTTP 403 Forbidden` to Modal cloud egress IPs; per policy no anti-bot workaround was attempted.
- **`ODAQ-Collection` full 4-cohort listener statistics**: `UNMEASURED` in this sweep (halted after worker timeout to stay within the spend cap; note our `210`-trial ODAQ numerical parity qualification uses no listener ratings).
- **Mechanistic boundary & discontinuity follow-ups**: Torcoli et al. (2021) `boundary_disabled` / `contiguous_boundary_scan` comparison, sharp-onset `2,043`-sample cliff probe, and targeted 1-ULP frame-detection discontinuity audit remain `UNMEASURED` in [#295](https://github.com/turian/verify2fmodel/issues/295).

---

## 4. Speed and memory frontier (`MEASURED`)

Measured on `48 kHz` mono audio in ephemeral Modal containers (`NVIDIA L4` `sm_89`, `8` allocated vCPU / `16 GiB` RAM, `torch 2.16.0+cu132`, CUDA `13.2`) against persistent single-thread GNU Octave `8.4.0` running pinned McGill `PQevalAudio-v1r0` ([verify2fmodel#295#issuecomment-7838752621](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621)).

| Implementation / device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=8, 5 s` | `B=32, 5 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`torch2fmodel` L4 CUDA (FP64 internal)** | `58.9 ms` (`17.0x`, `7.1 MiB`) | `289.8 ms` (`17.3x`, `15.3 MiB`) | `569.7 ms` (`17.6x`, `25.8 MiB`) | `283.8 ms` (`141.0x`, `118.8 MiB`) | `304.8 ms` (`525.0x`, `470.0 MiB`) | `110.7 ms` (`577.9x`, `436.5 MiB`) | `492.5 ms` (`649.8x`, `939.6 MiB`) | **`974.8 ms` (`656.5x`, `1,566.6 MiB`)** |
| **`torch2fmodel` CPU (`8` thr)** | `43.8 ms` (`22.8x`) | `209.1 ms` (`23.9x`) | `428.9 ms` (`23.3x`) | `489.9 ms` (`81.6x`) | `2,092 ms` (`76.5x`) | `698.4 ms` (`91.6x`) | `3,828 ms` (`83.6x`) | `7,703 ms` (`83.1x`) |
| **`torch2fmodel` CPU (`1` thr)** | `77.3 ms` (`13.0x`) | `353.9 ms` (`14.1x`) | `733.0 ms` (`13.6x`) | — | — | — | — | — |
| **McGill `PQevalAudio-v1r0` Octave (`1` thr)** | `7,982 ms` (`0.13x`) | `40,934 ms` (`0.12x`) | `80,695 ms` (`0.12x`) | — | — | — | — | — |
| **Forward+backward (`torch2fmodel`, L4 CUDA)** | — | `631.2 ms` (`7.92x`, `120.6 MiB`) | — | **`633.8 ms` (`63.1x`, `979.1 MiB`)** | — | — | — | — |

At the shorter `16,384`-sample (`0.341 s` at `48 kHz`, `B = 1`) matched window also benchmarked in [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948), forward+backward on L4 CUDA takes `51.8 ms` (`6.59x` RTF, `11.7 MiB` peak VRAM).

Key practical regimes (`MEASURED`):
- **Single-thread and batched `8`-thread CPU:** `torch2fmodel` on `1`-thread CPU (`13.0x–14.1x` RTF) is `103×–116×` faster than persistent McGill Octave `PQevalAudio-v1r0` (`0.12x–0.13x` RTF); batched `8`-thread CPU reaches `76.5x–91.6x` RTF (`~626×–730×` faster than Octave).
- **Unbatched `B = 1`:** `8`-thread CPU (`22.8x–23.9x` RTF) outperforms NVIDIA L4 CUDA (`17.0x–17.6x` RTF); the root cause (for example, per-call dispatch latency vs FP64 throughput) is `UNMEASURED` (at `5 s`, scaling `B = 1 → 64` increases work `64×` while L4 wall time rises `1.7×`, from `289.8 ms` to `492.5 ms`).
- **Batched scoring & differentiable training on L4:** L4 reaches `656.5x` RTF at `B = 64 × 10 s` (`~5,300×` faster than Octave) with zero batch-extent rejection across all `B ≤ 64, D ≤ 10 s` cells, and forward+backward scales across batch with nearly flat latency (`631.2 ms` at `B = 1 × 5 s` vs `633.8 ms` at `B = 8 × 5 s`, `63.1x` RTF).

---

## 5. Binary64 subnormal decay and FTZ sensitivity (`MEASURED`)

Audited on `torch2fmodel 0.9.4` (Modal AMD Zen 3 CPU and NVIDIA L4 CUDA) and pinned McGill `PQevalAudio-v1r0` (GNU Octave `8.4.0`) in [verify2fmodel#325#issuecomment-7860709802](https://github.com/turian/verify2fmodel/issues/325#issuecomment-7860709802), with detailed ledger notes in [docs/reference-bugs.md](reference-bugs.md#mcgill-modulationstatechange-and-standalone-temporal_spread-binary64-subnormal-decay-and-period-1-fixed-point) and permanent executable Rust claims plus five planted FTZ/threshold negative controls in [`src/bin/modulation-subnormal-claims.rs`](../src/bin/modulation-subnormal-claims.rs) ([PR #334](https://github.com/turian/verify2fmodel/pull/334)):

- **109-band subnormal entry and `0.5 < r < 0.75` fixed-point dichotomy:** On both `42 s` transient-silence and transient-stationary-tone (`984.375 Hz` hop-periodic) witnesses, `ModulationState.change` decays multiplicatively (`difference == 0.0` exact) into IEEE-754 binary64 subnormals across all `109/109` critical bands (`frame 275` on band `108` through `frame 1,795` on band `0`). Because `0.5 < r < 0.75` (`max r <= 0.6727`) rounds `r * 2^-1074` back to `2^-1074` (`0x0000000000000001`), bands `0..=3` trap permanently at that period-1 subnormal fixed point while bands `4..=108` (`r < 0.5`) underflow to `+0.0`. Inside `two_f_model`, `temporal_spread.filtered` stays strictly normal (`>= 0.9628`, `0` subnormals); called standalone with `excitation = 0.0` (`tau_100 = 0.030 s`), band `0` (`r = 0.5133`) traps at `2^-1074` and bands `1..=108` underflow to `+0.0`.
- **Zero FTZ numerical/autograd drift and no hardware slowdown:** Enabling `torch.set_flush_denormal(True)` shifts `AvgModDiff1B`, `ADBB`, `raw 2f`, `clipped 2f`, full `42 s` VJP, and `7 s` HVP by **`0.0` (`0 ULP`)** with zero `NaN`/`Inf`, and neither AMD Zen 3 (`0.98×` compute-bound `25M`-multiply `f64` microbenchmark) nor NVIDIA L4 FP64 (`0.99×`) incurs a binary64 subnormal slowdown.
- **Shared upstream behavior:** McGill `PQevalAudio-v1r0` (Octave `8.4.0`) matches `torch2fmodel 0.9.4` on both `7 s` end-to-end witnesses (`|Δ AvgModDiff1B| <= 1.01e-16`, `|Δ ADBB| = 0.0`, `|Δ 2f| = 0.0`, band `108` subnormal frames `275..289` and `+0.0` at frame `290`) and reproduces the identical `[0, 1, 2, 3]` fixed-point vs `4..=108` underflow split in direct `2,500`-frame `PQmodPatt` replay.

---

[Reference bugs](reference-bugs.md) · [Provenance](provenance.md) · [Implementation comparison](comparison.md) · [Research guide](omnibus.md) · [Back to the project](../README.md)
