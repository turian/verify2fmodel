# Scientific findings and benchmark summary

This page collects our findings for [torch2fmodel](https://github.com/turian/torch2fmodel) on standard conformance, psychoacoustic probes, cross-corpus listening data, and speed and memory. We compare against pinned McGill `PQevalAudio-v1r0`, pinned McGill C `AFsp-v9r0`, and [torchzimtohrli](https://github.com/turian/torchzimtohrli). Every claim below is labelled `MEASURED` (executed runs), `OBSERVED` (byte-verified primary standards or upstream records), or `UNMEASURED` (explicitly untested regimes). We commit no third-party audio or raw listener ratings to this repository. Archival terms and SHA-256 digests live in [docs/provenance.md](provenance.md), and reference defects and Class A/B/C status live in [docs/reference-bugs.md](reference-bugs.md).

## Headline summary

| Area | Headline result (`torch2fmodel 0.9.3` / `0.9.4`) | Primary record |
| --- | --- | --- |
| **Official ITU-R BS.1387 Basic conformance (`16` pairs) & `2^11` Shapley attribution** | `OBSERVED`/`MEASURED`: All `16` pairs are publicly ungated and `32/32` byte-identical between BS.1387-1 and BS.1387-2 (`COPYRIGHT_1.RTF` forbids redistribution). On the currently hosted official ITU archive (`91c756b6…`), pinned McGill MATLAB `PQevalAudio-v1r0` (**`1/16`**: `gcodcla.wav` `+0.0183`; `0/16` after Table 6 fixes), live pinned `GstPEAQ` (`7397e49f`, **`1/16`**: exact same `gcodcla.wav` `+0.0166`, matching McGill within `0.0014–0.0159` DI on `5/6` wildly divergent items and `0.0662` on `ncodsfe` with `+0.52 dB` level offset, corroborating `HSU-ANT/gstpeaq#23`), and McGill C `AFsp-v9r0` (**`1/16`**: `mcodcla.wav` `-0.0185`) all fail `15/16`. Exact `2^11` Shapley attribution (`3.55e-15` NN parity vs Octave) refutes our prior `Total NMRB` conjecture: after patching McGill’s 3 `PQCB.m` edges, `ADBB` matches live `GstPEAQ` within `≤ 0.00014` DI (`\|Δ ADBB\| < 5 × 10⁻⁶` on `12/16` items; `11/16` at `< 10⁻⁶`), `Total NMRB` shrinks `0.0162 → 0.0027` DI, and **`EHSB`** is the sole non-trivial remaining divergence (`+0.0664` on `ncodsfe` vs `GstPEAQ`; `100%` of `AFsp-v9r0` vs McGill MATLAB, max `+0.3474` on `fcodtr2`, all other MOVs `≤ 0.0001`). `torch2fmodel 0.9.4` reproduces McGill `v1r0` within **`2.22e-16`** (`ADBB`) and **`1.42e-14`** (`AvgModDiff1B` and `2f`). | [ITU conformance audit](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029) · [causal ablation receipt](https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849) · [`src/bin/causal-ablation-receipt-claims.rs`](../src/bin/causal-ablation-receipt-claims.rs) · [reference-bugs.md](reference-bugs.md#mcgill-pqevalaudio-v1r0-and-afsp-v9r0-pass-only-116-official-itu-r-bs1387-basic-conformance-items) |
| **Table 6 critical-band transcription audit & SASSEC `182`-pair sensitivity** | `OBSERVED`/`MEASURED`: BS.1387-1 and BS.1387-2 Table 6 have `0/109` differences, while McGill `PQCB.m` (`AFsp-v9r0` `CB/PQCB.h`) hardcodes **four** transcription typos (`fu[28]`, `fl[66]`, `fu[70]`, and center frequency `fc[100]`). Fixing the three band edges jointly shifts `168/182` SASSEC scores (max `0.080375`, ~`99.5%` from `fu[70]`) with **`0/1,092` within-reference** and **`0/16,471` global** rank flips, and shifts ITU `2f` by up to `0.3327` clipped / `0.9016` raw; fixing `fc[100]` alone shifts `2f` by at most **`2.947e-7`**. | [SASSEC sensitivity](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7835855212) · [ITU conformance audit](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029) · [reference-bugs.md](reference-bugs.md#four-mcgill-pqcbm-table-6-frequencies-differ-from-itu-r-bs1387-1-and-bs1387-2) |
| **69-probe psychoacoustic blind-spot suite** | `MEASURED`: L4 CUDA matches CPU within **`6.39e-13`** across `69/69` probes; CPU matches pinned McGill Octave `8.4.0` within `1.05e-02` across `39/39` probes (PCM16 WAV quantization of `preds` in Octave vs unquantized `f32`). Confirms strong simultaneous masking and SNR/LPF/clipping monotonicity alongside four major blind spots/sensitivities: silent-reference `100.0`, polarity/`(L, -R)` `100.0`, `-48 dBFS` quiet-signal floor `100.0`, and severe pure-delay collapse (`> 4` samples). | [Psychoacoustic & benchmark sweep](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) |
| **Open cross-corpus human listening validation, NISQA lag ablation & Torcoli 2021 boundary variants** | `MEASURED` & `UNMEASURED`: Matches `torchzimtohrli` globally on held-out `EARS-EMO-OpenACE` (`\|ρ\| = 0.7437`) while leading within-trial (`0.7889` vs `0.7000`); achieves `0.7013` (`0.6746` no-anchors) on held-out `ODAQ` (`N=210/150`); on held-out `SEBASS-DB`, leads on `SiSEC08` (`0.8737` vs `0.8414`) and `SiSEC18` (`0.7957` vs `0.6858`) while trailing on `SAOC` (`0.7838` vs `0.8044`) and `PEASS-DB` (`0.4393` vs `0.5202`), alongside exposed `SASSEC` (`0.8999`). **Arm A (causal NISQA lag ablation, `MEASURED`):** `100%` of length-mismatched pairs (`80/80` `TEST_FOR`, `96/96` `TEST_P501`) carry global delays `> 4` samp vs `0%` of eq-len pairs; global lag alignment lifts `NISQA_TEST_P501` `0.3896 → 0.6911` (`+0.3015`, 6-estimator range `0.6620–0.6911`, closing **`96.9%`** of the gap to `torchzimtohrli` `0.7007`, beating it on mismatched pairs `0.6259` vs `0.5241`) and lifts `NISQA_TEST_FOR` `0.3328 → 0.4984` (`+0.1656`, 6-estimator range `0.4854–0.4984`, closing **`54.0%`**, remaining `-0.1408` split between non-stationary drift in `88` items [`65` mismatched + `23` eq-len with drift `> 5 ms`] and eq-len noise/codec sensitivity); zero-padding shifts `\|ρ\|` by `≤ 0.0004`. **Arm B (`1,608` trials across `5` corpora, `MEASURED`):** Synthetic `2,043`-sample stereo cliff drops `-2.6051` pts and `boundary_disabled` rescues `silent_ref` `100.0000 → 17.4980`, while real corpora have `0` canonical zero-active-frame items, `contiguous_boundary_scan` is rank-neutral (`\|Δρ\| ≤ 0.00012`), and `boundary_disabled` gives small corpus-dependent shifts (`SASSEC -0.0026`, pooled held-out `SEBASS +0.0037 [+0.0001, +0.0076]`, `P501 +0.0207`). `WASPAA 2025` (Zenodo `403`) and full 4-cohort `ODAQ-Collection` remain `UNMEASURED`. | [Psychoacoustic & benchmark sweep](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) · [causal ablation receipt](https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849) · [`src/bin/causal-ablation-receipt-claims.rs`](../src/bin/causal-ablation-receipt-claims.rs) · [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948) |
| **Speed & memory frontier (Modal L4 + `8` vCPU)** | `MEASURED`: `torch2fmodel` is **`103×–116×`** faster than persistent McGill Octave `PQevalAudio-v1r0` on `1`-thread CPU (`13.0x–14.1x` vs `0.12x–0.13x` RTF), **`~626×–730×`** faster on batched `8`-thread CPU (`76.5x–91.6x` RTF), and **`~5,300×`** faster on L4 CUDA at `B = 64 × 10 s` (**`656.5x` RTF**, `974.8 ms`, `1,566.6 MiB` VRAM). Batched forward+backward on L4 reaches `63.1x` RTF at `B = 8 × 5 s` (`633.8 ms`, `979.1 MiB`). | [Psychoacoustic & benchmark sweep](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) |
| **Binary64 subnormal decay & FTZ sensitivity (`torch2fmodel 0.9.4`)** | `MEASURED`: On silence or hop-periodic stationary tones, `ModulationState.change` enters IEEE-754 binary64 subnormals starting at band `108` (`frame 275`, `>= 5.8 s`) and completing across all `109/109` bands at band `0` (`frame 1,795`, `~38 s`, measured on `42 s` witnesses); under round-to-nearest-even (`0.5 < r < 0.75`, `max r <= 0.6727`), bands `0..=3` trap permanently at the period-1 fixed point `2^-1074` (`0x0000000000000001`) while bands `4..=108` underflow to `+0.0`, mirrored by pinned McGill `PQevalAudio-v1r0` (Octave `8.4.0`). `torch.set_flush_denormal(True)` shifts `AvgModDiff1B`, `ADBB`, `2f`, VJP, and HVP by **`0.0` (`0 ULP`)**, with no AMD Zen 3 (`0.98×`) or NVIDIA L4 FP64 (`0.99×`) slowdown. | [Subnormal & FTZ audit](https://github.com/turian/verify2fmodel/issues/325#issuecomment-7860709802) · [reference-bugs.md](reference-bugs.md#mcgill-modulationstatechange-and-standalone-torch2fmodel-temporal_spread-binary64-subnormal-decay-and-period-1-fixed-point) · [PR #334](https://github.com/turian/verify2fmodel/pull/334) |

---

## 1. ITU-R BS.1387-1 / BS.1387-2 conformance and Table 6 audit (`OBSERVED` / `MEASURED`)

Full provenance, per-file SHA-256 digests, and per-item scores are recorded in [verify2fmodel#294#issuecomment-7837554029](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029), [verify2fmodel#326#issuecomment-7860944849](https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849) (Modal `ap-kEPr01jPEhLnSTgdvQcS7t`, [`src/bin/causal-ablation-receipt-claims.rs`](../src/bin/causal-ablation-receipt-claims.rs)), [docs/provenance.md](provenance.md#itu-r-bs1387-1-and-bs1387-2-conformance-archives), and [docs/reference-bugs.md](reference-bugs.md#mcgill-pqevalaudio-v1r0-and-afsp-v9r0-pass-only-116-official-itu-r-bs1387-basic-conformance-items).

### Conformance summary across all `16` official ITU-R BS.1387 pairs (`|DI - DI_ref| < 0.02`, §7.4)

| Implementation / arm | Status | Passed (`\|ΔDI\| < 0.02`) | Passing item(s) | Max `\|ΔDI\|` (item) | Median `\|ΔDI\|` | Notes |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Pinned McGill MATLAB `PQevalAudio-v1r0` (canonical `PQCB.m`, Octave `8.4.0`, 1-thr) | `MEASURED` | **`1 / 16`** | `gcodcla.wav` (`+0.0183`) | `2.0544` (`ncodsfe.wav`) | `0.0804` | `max \|ΔODG\| = 0.8893`; `ClipMOV = 1` changes `0/16` items |
| McGill MATLAB `PQevalAudio-v1r0` (3 band edges or all 4 Table 6 typos fixed) | `MEASURED` | **`0 / 16`** | — | `2.0545` (`ncodsfe.wav`) | `0.0800` | `gcodcla.wav` shifts `+0.0183 → +0.0221`; `3edge` shifts `DI` by up to `0.01970` (`lcodpip.wav`) |
| **Live pinned `GstPEAQ` Basic (`7397e49f`)** on hosted ITU archive (`91c756b6…`) | **`MEASURED`** | **`1 / 16`** | **`gcodcla.wav` (`+0.0166`)** | `2.1206` (`ncodsfe.wav`) | `0.0734` | Matches McGill within `0.0014–0.0159` DI on `5/6` wildly divergent items (`0.0662` on `ncodsfe`, `+0.52 dB` level offset), consistent with the concern about the hosted ITU WAVs in [the upstream discussion](https://github.com/HSU-ANT/gstpeaq/issues/23#issuecomment-1985096555) |
| Pinned McGill C `AFsp-v9r0` | `MEASURED` | **`1 / 16`** | `mcodcla.wav` (`-0.0185`) | `2.1587` (`ncodsfe.wav`) | — | Agrees with MATLAB `v1r0` on `10/11` MOVs within `≤ 0.0001` Shapley DI; `100%` of divergence (`max +0.3474` on `fcodtr2`) is `EHSB` |
| Upstream published `GstPEAQ` Basic (`HSU-ANT/gstpeaq` 2015 XML) | `OBSERVED` (historical pre-2015 table) | `2 / 16` | `acodsna.wav`, `gcodcla.wav` | `0.762` (`lcodpip.wav`) | — | Live `GstPEAQ` reproduces this 2015 table within `≤ 0.001` DI on `10/16` items at the CLI’s 3-decimal printed precision (`9/16` within `≤ 0.001` at full precision; `ecodsmg.wav` differs by `0.00133`), but drops sharply on `6/16` (`acodsna`, `bcodtri`, `fcodsb1`, `fcodtr2`, `ncodsfe`, `scodclv`) |

### Exact `2^11` Shapley per-MOV DI attribution (Arm C, `MEASURED`)

Using an exact binary64 port of the PEAQ Basic neural network (`max |ΔDI| = 3.55 × 10⁻¹⁵` vs Octave `PQnNet.m`), we computed exact `2^11` Shapley DI attributions across all `11` Basic MOVs and all `16` items ([verify2fmodel#326#issuecomment-7860944849](https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849), locked in [`src/bin/causal-ablation-receipt-claims.rs`](../src/bin/causal-ablation-receipt-claims.rs)). This refutes our earlier `UNMEASURED` `Total NMRB` conjecture. After the three Table 6 edge fixes, `EHSB` is the only Basic MOV with a non-trivial remaining divergence.

| Basic MOV | `McGill − GstLive` `max / mean \|φ_DI\|` | `McGill_3edge − GstLive` `max / mean \|φ_DI\|` | `AFsp − McGill` `max / mean \|φ_DI\|` | Mechanistic attribution |
| --- | --- | --- | --- | --- |
| **`EHSB`** | **`0.0664` / `0.0074`** | **`0.0664` / `0.0074`** | **`0.3474` / `0.1424`** | Sole non-trivial remaining divergence (`ncodsfe` `+0.0664` vs `GstPEAQ`; `100%` of `AFsp` vs MATLAB, `fcodtr2` `+0.3474`) |
| **`ADBB`** *(used by `2f`)* | `0.0191` / `0.0020` | **`0.00014` / `0.00002`** | `0.0001` / `0.0000` | `99.3%` from McGill’s 3 Table 6 edges (`\|Δ ADBB\| < 5 × 10⁻⁶` on `12/16` items; `11/16` at `< 10⁻⁶` after 3-edge fix) |
| **`Total NMRB`** | `0.0162` / `0.0029` | **`0.0027` / `0.0008`** | `0.0000` / `0.0000` | Refutes prior conjecture: `83%` of `McGill − GstLive` gap is from the 3 Table 6 edges (`fcodtr1` `0.0162 → 0.0027`) |
| **`BandwidthRefB` / `BandwidthTestB`** | `0.0067` / `0.0036` (max) | `0.0067` / `0.0036` (max) | `0.0000` / `0.0000` | Minor `< 0.007` DI residual (`scodclv` `+0.0067` / `-0.0036`) |
| **`RelDistFramesB`** | `0.0053` / `0.0008` | `0.0008` / `0.0003` | `0.0000` / `0.0000` | Drops `6.5×` after Table 6 edge fix |
| **`AvgModDiff1B`** *(used by `2f`)* | `0.0043` / `0.0009` | `0.0048` / `0.0005` | `0.0000` / `0.0000` | Agrees closely (`max \|Δ 2f\| = 0.9015` raw on `lcodpip.wav`, `0.3280` clipped on `fcodtr1.wav`, mostly Table 6 edges) |
| **Remaining 4 MOVs** (`AvgModDiff2B`, `WinModDiff1B`, `RmsNoiseLoudB`, `MFPDB`) | `≤ 0.0040` (max) | `≤ 0.0037` (max) | `≤ 0.0000` | `WinModDiff1B`, `RmsNoiseLoudB`, and `MFPDB` all `≤ 0.0006` DI (`MFPDB ≤ 1.51e-7` after 3-edge fix) |

Across all `16` official ITU conformance items (`MEASURED`), `torch2fmodel 0.9.4` matches pinned McGill `PQevalAudio-v1r0` to `≤ 2.220e-16` on `ADBB` and `≤ 1.421e-14` on `AvgModDiff1B` and `2f`, with `0.0` scalar-vs-batch difference. `0.9.3` additionally matched within `≤ 4.441e-16` L4 GPU `ADBB`, `≤ 2.487e-14` CPU / `≤ 3.020e-14` L4 GPU `AvgModDiff1B` across all four `PQCB` arms, and `≤ 2.842e-14` on raw/clipped `2f`. McGill `v1r0`, `AFsp-v9r0`, and live `GstPEAQ` all fail `15/16` on the hosted archive, and PEAQ implementations are not interchangeable. We therefore retain `mcgill_v1r0_audiolabs2020` as the canonical default profile, matching AudioLabs’ April 2020 recalibration.

### Four `PQCB.m` Table 6 discrepancies and SASSEC `182`-pair ranking sensitivity (`OBSERVED` / `MEASURED`)

ITU-R BS.1387-1 (PDF pp. 37–39; printed pp. 37–39) and BS.1387-2 (PDF pp. 38–40; printed pp. 36–38) have `0/109` Table 6 differences (`OBSERVED`). McGill `PQCB.m` (and `AFsp-v9r0` `CB/PQCB.h`, mirrored in `torch2fmodel/_basic_bands.py`) hardcodes four transcription typos, verified bit-for-bit against all 327 ITU Table 6 entries with 19 planted negative controls in [verification/constant_tables.rs](../verification/constant_tables.rs). Each line gives the McGill value, the ITU value, their difference and the analytical value.

- `fu[28]`: `933.113` → `933.119 Hz` (`+0.006 Hz`; analytical `933.119 Hz`)
- `fl[66]`: `3853.817` → `3853.348 Hz` (`-0.469 Hz`; analytical `3853.347 Hz`)
- `fu[70]`: `4643.482` → `4616.482 Hz` (`-27.000 Hz`; analytical `4616.481 Hz`)
- `fc[100]`: `13294.850` → `13296.850 Hz` (`+2.000 Hz`; analytical `13296.848 Hz`)

On the `16` ITU items (`MEASURED`), fixing `fc[100]` alone shifts `DI` by at most `1.003e-7`, `ADBB` by `8.457e-9`, `AvgModDiff1B` by `4.808e-7`, and `2f` by `2.947e-7`, compared with up to `0.01970` DI (`98.5%` of the `±0.02` budget) and `0.3327` clipped / `0.9016` raw `2f` points for the three band-edge typos. The table below covers all `182` SASSEC pairs (`MEASURED`, [verify2fmodel#294#issuecomment-7835855212](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7835855212)). Canonical parity has `0/182` mismatches against the published 3-decimal `ReferenceNumbers.csv`. No arm flips a ranking within a reference.

| Arm (vs canonical McGill `PQCB.m`) | Changed pairs (`clipped`) | Max `\|Δ clipped\|` | Mean / median `\|Δ\|` (`168` non-id) | Within-ref flips (`1,092` pairs) | Global flips (`16,471` pairs) | Tightest margin (`wdrums_inst_sim_3` `Algo1` vs `Algo3`, canon `0.022905`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **All 3 BS.1387-1 edges jointly** | `168 / 182` | **`0.080375`** | `0.009721` / `0.005528` | **`0 / 1,092`** (`min τ_b = 1.0000`) | **`0 / 16,471`** | `0.014333` (`-37.4%`, no flip) |
| Band `70` upper only (`-27.000 Hz`) | `168 / 182` | `0.080724` | `0.009930` / `0.005749` | **`0 / 1,092`** | `1 / 16,471`\* | `0.014524` (`-36.6%`, no flip) |
| Band `66` lower only (`-0.469 Hz`) | `168 / 182` | `0.004248` | `0.000390` / `0.000273` | **`0 / 1,092`** | `0 / 16,471` | `0.022377` (`-2.3%`, no flip) |
| Band `28` upper only (`+0.006 Hz`) | `168 / 182` | `0.000273` | `0.000011` / `0.000005` | **`0 / 1,092`** | `0 / 16,471` | `0.022905` (`+0.0%`, no flip) |

\* The single cross-reference global flip under band-70-only (`orig/male_inst_sim_2.wav :: Algo4` vs `orig/nodrums_inst_sim_2.wav :: Algo4`, gap `+0.000549 → -0.000401`) reverses back to `0` global flips when all three edges are applied jointly.

---

## 2. Deterministic 69-probe psychoacoustic blind-spot suite (`MEASURED`)

We evaluated a `3.0 s` harmonic+chirp+transient probe at `-6 dBFS` and `48 kHz` on `torch2fmodel 0.9.3` (CPU and NVIDIA L4 CUDA), pinned McGill `PQevalAudio-v1r0` (GNU Octave `8.4.0`, single-thread), and `torchzimtohrli 0.9.2` ([verify2fmodel#295#issuecomment-7838752621](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621), paired with [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948)). Across all `69/69` probes, L4 CUDA matches CPU within `6.39e-13`. Across the `39/39` probes run through Octave, CPU matches McGill within `1.05e-02`, typically `~1e-4`–`3e-3`. These differences arise from PCM16 WAV quantization of `preds` in Octave versus unquantized `f32` `preds` in `two_f_model`.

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

### What can an active reference leave out?

We measured [ten ordered comparisons](../verification/spectral_coverage.json)
on deterministic 48 kHz PCM16. We give the reference interval as inclusive
zero-based sample indices. The reference alone sets the frame schedule.

| Reference → estimate | Bounds | Frames | McGill MATLAB v1r0 | McGill C AFsp-v9r0 | torch2fmodel |
| --- | --- | ---: | ---: | ---: | ---: |
| Stereo → right inverted | 0–32767 | 32 | 100 | 100 | 100 |
| Right inverted → stereo | 0–32767 | 32 | 100 | 100 | 100 |
| Stereo → right inverted at ⅛ gain | 0–32767 | 32 | 24.453329342120185 | 24.453266368647704 | 24.453329342120192 |
| Right inverted at ⅛ gain → stereo | 0–32767 | 32 | 21.161690462625273 | 21.16160104379479 | 21.161690462625273 |
| Half active → noise from 33792 | 0–32771 | 32 | 100 | 100 | 100 |
| Noise from 33792 → half active | 0–65535 | 64 | 0 | 0 | 0 |
| Half active → noise from 32768 | 0–32771 | 32 | 9.039195661218457 | 9.039066178665536 | 9.039195661218457 |
| Noise from 32768 → half active | 0–65535 | 64 | 0 | 0 | 0 |
| Short → ⅛ gain | 0–25598 | 24 | 27.213541172089187 | 27.21348383284181 | 27.213541172089187 |
| ⅛ gain → short | 0–25598 | 24 | 23.86594649149884 | 23.865860110353587 | 23.86594649149884 |

We applied the April 2020 AudioLabs calibration in binary64 to both McGill
implementations’ observed ADBB and AvgModDiff1B. The last column gives the
observed clipped scores, identical across both torch2fmodel revisions on
CPU and CUDA. We preserve the distinct AFsp values. Against v1r0, the largest
absolute differences in the Torch features were 4.45 × 10⁻¹⁶ or less for
ADBB and 2.85 × 10⁻¹⁴ or less for AvgModDiff1B.

- **Stereo.** We generated equal left and right channels without reaching
  saturation. Flipping only the right channel made every downmixed sample
  zero. Both features were exactly zero in either order, giving a raw score of
  118.53089282462454. Our [Lean identity](../formal/lean/Model.lean) covers the
  squared magnitude when both bin components change sign, using the real
  multiplication and double-negation laws. FFT execution and rounding remain
  empirical. Attenuating that channel made the change detectable.
- **Trailing noise.** We kept samples 0–32767 active, followed by silence.
  The last qualifying five-sample window ends at 32771. With a hop of 1024,
  the last of 32 frames spans 31744–33791. We replaced the remaining 31744
  samples (48.4375% of the file) with ±32767 counts. Both features stayed zero.
  Extending the same noise into the last 1024 samples of that frame lowered
  the score. Reversing the pair brought the entire tail into the schedule.
  We then changed a single sample from zero to +32767. At 33791 the last
  frame contained that value, but the Hann window multiplied it by zero.
  At 33792 the change never entered that frame. At 33790 the windowed value
  was about 0.000216 and AvgModDiff1B rose to about 2.60 × 10⁻⁷. All three
  clipped scores stayed at 100. These [measurements](../verification/frame_edges.json)
  concern transform inputs. They do not establish which file bytes the OS read.
- **Short clips.** Even with full activity, 25599 samples yield just 24 frames.
  The modulation reducer skips the first 24 frames from file origin, leaving
  AvgModDiff1B zero. ADBB differed from zero in both orders.

We saw `has_active_reference=True` throughout on the development revision.
Eight frames were eligible for modulation on the half-active reference.
Neither signal establishes that the scorer examines every prediction sample.
Listener response is **UNMEASURED**.

#### Reproducing the measurements

In the [Modal run](https://modal.com/apps/turian/main/ap-GJ2yKMWPJXeZpyhCbm04xH)
we wrote the [Rust inputs](../verification/spectral_coverage.rs) as WAVs.
The input hashes cover little-endian interleaved PCM16 payloads. We used
Ubuntu 24.04, one FFTW thread with the estimate planner, and one OpenMP,
MKL and OpenBLAS thread. We checked the following SHA-256 digests before use.

| Input | SHA-256 |
| --- | --- |
| McGill PQevalAudio-v1r0 archive | `3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a` |
| McGill AFsp-v9r0 archive | `5e9c257e301b34e1fef3130046dcf9df100ac2dcf42db138aba6d6dad619b36a` |
| torch2fmodel 0.9.4 wheel | `f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c` |
| [Development package](https://github.com/turian/torch2fmodel/tree/9858270789f7cff30d86d3b5c92ea7db92f8bb88/torch2fmodel) Git tar archive | `ad305234fdf320fff831fb49aac225b01c7af1f5d3c8905548161535994b561c` |

We ran MATLAB source under GNU Octave 8.4.0 with the
[compatibility shims](reference-bugs.md#mcgill-linux-and-octave-84-compatibility-quirks).
We read the printed boundaries, counted columns of `MOVC.MDiff.Mt1B` and
recomputed `PQavgMOVB(MOVC, Nchan, 0)` entries 5 and 7. We ran the stock
AFsp executable, then repeated with two print changes, recording `Np`
and printing MOVs with `%.17g`. The six significant digits of the stock
output agree in every case.

With PyTorch 2.16.0+cu132 on CPU and NVIDIA L4 we used the installed wheel’s
`two_f_model` on normalized binary64 samples with `channel_dim=0` and
`features_batch` and `score_batch` on PCM counts. We separately obtained
`planned_bounds` from `mcgill_frames`. We loaded the development snapshot
under a separate module name and observed `two_f_model_details` with the
same normalized inputs. The temporary observer SHA-256 was
`b89d96903ccd4f28dabb98e788f93d0081b24fa4a337b67e6f4daeceba85968c`.
The [Rust replay](../verification/spectral_coverage.rs) runs in the existing
`score-laws` tests. It checks the frozen evidence without rerunning external
software or qualifying a future wheel.

In a [second L4 run](https://modal.com/apps/turian/main/ap-FXhzzLKofIXpoFKy5Pqoum)
with the same pins we recorded the last two samples entering and leaving
the window multiplication in `PQDFTFrame.m`, AFsp’s `PQ_DFTFrame` and the
Torch `batch._frame_power` and `torch.fft.rfft` calls. We counted 32 test
frames in each mono case. We also replayed the
[stereo frame-6 witness](../adapters/mcgill/README.md) and recorded the
pooled detection values on CPU and CUDA. We read the stereo McGill MOVs
[directly at the driver](https://modal.com/apps/turian/main/ap-dB4pxeImxr5tnRYmTh4his)
to preserve its one-frame warm-up. Recomputing with zero warm-up gives
AvgModDiff1B 0.0000253043 instead of 0.0000371480.
The [receipt](../verification/frame_edges.json) pins both observer hashes
and gives PCM and WAV digests. [Rust](../verification/frame_edges.rs)
reconstructs the payloads, checks the frame samples and compares features
and raw scores to 10⁻¹² absolute error against McGill v1r0.

---

## 3. Open cross-corpus human listening validation (`MEASURED` & `UNMEASURED`)

On held-out corpora, the global `|ρ|` between `torch2fmodel` and listener scores ranges from `0.3328` (`NISQA_TEST_FOR`) to `0.8737` (`SEBASS_SiSEC08`). The two NISQA VoIP corpora are the weakest, and §3.1 traces much of that gap to global delays. Full correlation methodology and cluster-bootstrap CIs are reported in [verify2fmodel#295#issuecomment-7838752621](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) and [verify2fmodel#326#issuecomment-7860944849](https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849) (paired with [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948)). Arm B (`torch2fmodel==0.9.4`) **`MEASURED`** the canonical `SEBASS-DB` and `ODAQ` (`N = 210` / `N = 150`) Kendall, P.1401, and cluster-bootstrap CIs.

| Corpus (`N`, `K` clusters) | Exposure (`2f`) | `torch2fmodel` Global `\|ρ\|` [95% CI] | Within-trial `\|ρ\|` | Global `\|τ_b\|` [95% CI] | Raw `\|r\|` | P.1401 `r` (LORO) | P.1401 RMSE (LORO) | `torchzimtohrli` Global `\|ρ\|` |
| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: |
| **`mcernak/EARS-EMO-OpenACE`** (`48 kHz` speech codecs, `N=144`, `K=36`, `0` len mismatches) | held-out | `0.7437` `[0.6976, 0.7904]` | **`0.7889`** | `0.5338` `[0.4845, 0.5923]` | `0.7569` | `0.7929` (`0.7842`) | `14.34` (`14.60`) | `0.7437` |
| **`NISQA_TEST_FOR`** (`48 kHz` VoIP/noise, `N=240`, `K=240`, `80` len mismatches) | held-out | `0.3328` `[0.200, 0.462]` | `0.0203` | `0.2438` `[0.152, 0.340]` | `0.4499` | `0.4589` (`0.4429`) | `0.769` (`0.777`) | `0.6392` |
| **`NISQA_TEST_P501`** (`48 kHz` P.501 VoIP, `N=240`, `K=4`, `96` len mismatches) | held-out | `0.3896` `[0.300, 0.442]` | `0.0842` | `0.2873` `[0.228, 0.333]` | `0.5252` | `0.5328` (`0.5265`) | `0.862` (`0.866`) | `0.7007` |
| **`ODAQ` with anchors** (`48 kHz` stereo, `N=210`, `K=22`, rev `64f2f2e7`) | held-out | `0.7013` `[0.4856, 0.8053]` | `0.6976` | `0.5244` `[0.3369, 0.6321]` | `0.7353` | `0.7380` (`0.7214`) | `15.79` (`16.21`) | — |
| **`ODAQ` no anchors** (`48 kHz` stereo, `N=150`, `K=22`, rev `64f2f2e7`) | held-out | `0.6746` `[0.5323, 0.7536]` | `0.7200` | `0.5064` `[0.3835, 0.5898]` | `0.7000` | `0.7091` (`0.6904`) | `15.55` (`15.96`) | — |
| **`SEBASS_SASSEC`** (`N=168`, `K=14`, stereo) | **EXPOSED calibration** (Kastner 2024 §7.8.2) | `0.8999` `[0.8646, 0.9250]` | `0.8905` | `0.7218` `[0.6791, 0.7647]` | `0.9021` | `0.9023` (`0.8952`) | `7.37` (`7.62`) | `0.8797` |
| **`SEBASS_SiSEC08`** (`N=140`, `K=14`, stereo) | held-out | `0.8737` `[0.8198, 0.9248]` | `0.8944` | `0.7086` `[0.6520, 0.7824]` | `0.9271` | `0.9339` (`0.9284`) | `6.32` (`6.59`) | `0.8414` |
| **`SEBASS_SiSEC18`** (`N=120`, `K=20`, stereo) | held-out | `0.7957` `[0.6822, 0.8846]` | `0.8543` | `0.6162` `[0.5203, 0.7155]` | `0.8330` | `0.8352` (`0.8183`) | `10.81` (`11.31`) | `0.6858` |
| **`SEBASS_SAOC`** (`N=276`, `K=14`, stereo) | held-out | `0.7838` `[0.7104, 0.8491]` | `0.7699` | `0.5982` `[0.5327, 0.6677]` | `0.8259` | `0.8268` (`0.7940`) | `8.51` (`9.33`) | `0.8044` |
| **`SEBASS_PEASS-DB`** (`N=70`, `K=10`, stereo) | held-out | `0.4393` `[0.2653, 0.5943]` | `0.4036` | `0.3130` `[0.1954, 0.4384]` | `0.6303` | `0.6494` (`0.5724`) | `12.06` (`19.89`) | `0.5202` |
| **`SEBASS` 4 held-out pooled** (`N=606`, `K=58`, stereo) | held-out | `0.6748` `[0.6029, 0.7402]` | `0.7659` | `0.4971` `[0.4375, 0.5574]` | `0.7315` | `0.7330` (`0.7226`) | `11.75` (`11.95`) | — |

### 3.1 Causal attribution of the `-0.31` NISQA VoIP gap (Arm A, `MEASURED`)

Arm A ([verify2fmodel#326#issuecomment-7860944849](https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849), Modal `ap-kEPr01jPEhLnSTgdvQcS7t`, `torch2fmodel==0.9.4`, locked in [`src/bin/causal-ablation-receipt-claims.rs`](../src/bin/causal-ablation-receipt-claims.rs)) tests whether global delays cause `torch2fmodel`’s drop on VoIP corpora. Global lag alignment closes **`96.9%`** of the gap to `torchzimtohrli` on `NISQA_TEST_P501` and **`54.0%`** on `NISQA_TEST_FOR`.

- **Positive controls (`MEASURED`):** Synthetic `3 s` audio shifted by `+1,200` samples (`+25 ms`, raw `2f = 69.31`) and `-4,800` samples (`-100 ms`, raw `2f = 41.78`) recovered the exact integer lag (`+1200`, `-4800`) and scored **`100.0000`** under regularized broadband `gcc_phat`, speech-band `gcc_phat_speech` (`100–3800 Hz`), and `xcorr`.
- **Clean `100%` vs `0%` delay split (`MEASURED`):** Under full speech-band GCC-PHAT, **`100%`** of length-mismatched pairs (`80/80` `NISQA_TEST_FOR`, median `196.9 ms`, max `2,178.8 ms`, `71 > 20 ms`, `29 > 500 ms`; `96/96` `NISQA_TEST_P501`, median `279.5 ms`, max `2,018.0 ms`, `91 > 20 ms`, `17 > 500 ms`) carry global delays `> 4` samples, whereas **`0%`** of equal-length pairs (`0/160` `TEST_FOR`, max `0.083 ms`; `0/144` `TEST_P501`, max `0.062 ms`) exceed `4` samples.
- **Zero-padding control (`MEASURED`):** Replacing `raw_min_trunc` with `raw_zero_pad` shifts `|ρ|` by **`≤ 0.0004`** (`-0.0004 [-0.0013, 0.0000]` on `TEST_FOR`, `+0.0000 [0.0000, +0.0002]` on `TEST_P501`), ruling out truncation length alone.

| Corpus & arm (`torch2fmodel==0.9.4`) | ALL `\|ρ\|` (`Δ` [95% CI]) | ALL `\|τ_b\|` | OOF `r` / RMSE | Eq-len `\|ρ\|` | Mismatch `\|ρ\|` (`Δ` [95% CI]) | Const-lag / Drift `\|ρ\|` (Drift `Δ` CI) |
| --- | --- | ---: | --- | ---: | --- | --- |
| **`NISQA_TEST_P501`** `raw_min_trunc` (`N=240`) | `0.3896` (base) | `0.2873` | `0.5265` / `0.8656` | `0.7297` (`144`) | `-0.0141` (`96`, base) | `0.4867` / `0.0964` |
| **`NISQA_TEST_P501`** `lag_gcc_phat_speech_full` | **`0.6911`** (`+0.3015` `K=60` `[+0.0909, +0.5323]`; `K=4` `[+0.2732, +0.3516]`) | **`0.5029`** | **`0.7305` / `0.6952`** | `0.7300` | **`0.6259`** (`+0.6400` `K=24` `[+0.1981, +1.0155]`) | `0.7370` / `0.5497` (`K=21` `[-0.0715, +0.9514]`) |
| **`NISQA_TEST_FOR`** `raw_min_trunc` (`N=240`) | `0.3328` (base) | `0.2438` | `0.4429` / `0.7768` | `0.4679` (`160`) | `0.1719` (`80`, base) | `0.3361` / `0.2803` |
| **`NISQA_TEST_FOR`** `lag_xcorr_full` | **`0.4984`** (`+0.1656` `K=240` `[+0.0688, +0.2717]`, `p>0 = 1.0`) | **`0.3555`** | **`0.5821` / `0.7043`** | `0.4674` | `0.4564` (`+0.2845` `[+0.0401, +0.5376]`; `500ms` `0.4626`) | `0.5132` / `0.3784` (`[-0.0528, +0.2608]`) |

- **Gap closure & remaining causes (`MEASURED`):** Across all six global lag estimators (`gcc_phat`, `gcc_phat_speech`, and `xcorr` at `±500 ms` and full search), lag-aligned `|ρ|` spans **`0.6620–0.6911`** on `NISQA_TEST_P501` and **`0.4854–0.4984`** on `NISQA_TEST_FOR`. On `NISQA_TEST_P501`, single global lag alignment closes **`96.9%`** of the `-0.3111` gap to `torchzimtohrli` (`0.7007`), and lag-aligned `torch2fmodel` outperforms `torchzimtohrli` on the `96` mismatched pairs (`0.6259` vs `0.5241`). On `NISQA_TEST_FOR`, global lag alignment closes **`54.0%`** of the `-0.3064` gap (`0.6392`), leaving `-0.1408` split between two sources. The first is non-stationary VoIP time-warping. The `88`-item drift subgroup comprises `65` length-mismatched and `23` equal-length pairs with speech-band half-to-half drift `> 5 ms`, and the `80` mismatched pairs have median drift `703.3 ms` and max `8,010.1 ms`. Alignment moves this subgroup from `ρ 0.2803 → 0.3784`, but the `Δρ` CI `[-0.0528, +0.2608]` crosses zero. The second is background-noise/codec sensitivity, visible even on aligned equal-length pairs (`0.4679` vs `torchzimtohrli` `0.6638`).

### 3.2 Torcoli et al. (WASPAA 2021) boundary variants across `5` corpora (`1,608` trials, Arm B, `MEASURED`)

The boundary variants behave very differently on synthetic edge cases and on real corpora. On synthetic controls the arms' scores differ by whole points. On real corpora `contiguous_boundary_scan` is rank-neutral and `boundary_disabled` gives small, corpus-dependent shifts. We reduced all four boundary arms from identical precomputed ear-model frame precursors (`max |Δ canonical − torch2fmodel.two_f_model| = 0.00e+00` everywhere, [verify2fmodel#326#issuecomment-7860944849](https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849), locked in [`src/bin/causal-ablation-receipt-claims.rs`](../src/bin/causal-ablation-receipt-claims.rs)).

- **Synthetic mechanistic controls (`3.0 s`, `140` total frames, `MEASURED`):**
  - *Staggered stereo cliff (`L` active at `0`, `R` delayed `2,047 → 2,048`):* canonical McGill jumps `2,043` samples earlier (`[2043, 143999] → [0, 143999]`, `139 → 140` frames), dropping the score **`-2.6051` points** (`34.9035 → 32.2984`), whereas `contiguous_boundary_scan` (`32.2865 → 32.2984`) and `contiguous_later_channel` (`34.9035 → 34.9204`) remain smooth.
  - *Silent reference & intermittent interference:* `boundary_disabled` rescues `silent_ref (0, active)` from **`100.0000 → 17.4980`** (`140` frames) and drops leading/trailing-silence interference from `51.1138 / 51.6872` (`70` frames) to **`8.6013 / 5.2289`** (`140` frames), while `quiet_ref_subthreshold` (`-60 dBFS`, `20 dB` SNR) still clips to `100.0000` below PEAQ’s loudness floor.
- **Cross-corpus evaluation (`1,608` trials; `0` zero-active-frame items in canonical across all `5` corpora, `MEASURED`):**

| Corpus (`N`, `K`) | `canonical` `\|ρ\|` | `contiguous_boundary_scan` `Δ\|ρ\|` (`max\|Δ2f\|`, chg) | `boundary_disabled` `\|ρ\|` (`Δ` [95% CI]) | `boundary_disabled` OOF `r` (`Δr` [95% CI]) | `boundary_disabled` `max\|Δ2f\|` (bnd-chg) |
| --- | ---: | --- | --- | --- | --- |
| **`EARS-EMO-OpenACE`** (`144`, `K=36`) | `0.7437` | `0.0000` (`0.0000`, `0`) | `0.7437` (`0.0000` `[0.0000, 0.0000]`) | `0.7842` (`[0.0000, 0.0000]`) | `0.0150` (`8/144`) |
| **`SEBASS_SASSEC`** (`168`, `K=14`, EXPOSED) | `0.8999` | `0.0000` (`0.0000`, `0`) | `0.8973` (`-0.0026` `[-0.0073, +0.0005]`) | `0.8933` (`[-0.0054, -0.0003]`) | `4.6796` (`132/168`) |
| **`SEBASS_SiSEC08`** (`140`, `K=14`) | `0.8737` | `0.0000` (`0.0268`, `20`) | `0.8696` (`-0.0041` `[-0.0157, +0.0050]`) | `0.9286` (`[-0.0081, +0.0069]`) | `4.6291` (`110/140`) |
| **`SEBASS_SiSEC18`** (`120`, `K=20`) | `0.7957` | `0.0000` (`0.0000`, `0`) | `0.7945` (`-0.0012` `[-0.0056, +0.0011]`) | `0.8140` (`[-0.0077, +0.0002]`) | `0.8362` (`24/120`) |
| **`SEBASS_SAOC`** (`276`, `K=14`) | `0.7838` | `+0.0001` (`0.0693`, `39`) | `0.7850` (`+0.0012` `[-0.0055, +0.0063]`) | `0.7989` (`[-0.0030, +0.0094]`) | `4.6304` (`217/276`) |
| **`SEBASS_PEASS-DB`** (`70`, `K=10`) | `0.4393` | `0.0000` (`0.0000`, `0`) | `0.4345` (`-0.0049` `[-0.0176, +0.0000]`) | `0.5775` (`[-0.0186, +0.0085]`) | `2.4270` (`28/70`) |
| **`SEBASS` 4 held-out pooled** (`606`, `K=58`) | `0.6748` | `+0.0000` (`0.0693`, `59`\*) | **`0.6785`** (`+0.0037` **`[+0.0001, +0.0076]`**) | **`0.7280`** (`+0.0054` **`[+0.0021, +0.0096]`**) | `4.6304` (`379/606`\*) |
| **`NISQA_TEST_FOR`** (`240`, `K=240`) | `0.3328` | `0.0000` (`0.0000`, `0`) | `0.3323` (`-0.0005` `[-0.0039, +0.0026]`) | `0.4426` (`[-0.0014, +0.0005]`) | `1.1225` (`114/240`) |
| **`NISQA_TEST_P501`** (`240`, `K=4` / `K=60`) | `0.3896` | `0.0000` (`0.0000`, `0`) | **`0.4103`** (`+0.0207`; `K=4` `[+0.0040, +0.0422]`; `K=60` `[-0.0038, +0.0498]`) | `0.5308` (`K=4` `[+0.0022, +0.0063]`) | `5.8202` (`240/240`) |
| **`ODAQ` with anchors** (`210`, `K=22`) | `0.7013` | `+0.0000` (`0.3704`, `7`) | `0.7015` (`+0.0002` `[-0.0003, +0.0011]`) | `0.7213` (`[-0.0003, +0.0001]`) | `0.4747` (`119/210`) |
| **`ODAQ` no anchors** (`150`, `K=22`) | `0.6746` | `+0.0001` (`0.3704`, `3`†) | `0.6746` (`-0.0000` `[-0.0009, +0.0017]`) | `0.6907` (`[-0.0001, +0.0011]`) | `0.4747` (`78/150`†) |

\* `SEBASS` 4-held-out pooled frame-range change counts are summed from the four subset `boundary_diagnostics.n_frame_range_changed` records (`20 + 0 + 39 + 0 = 59` for `contiguous_boundary_scan`, of which `56` shift `|Δ2f| > 10⁻¹²`; `110 + 24 + 217 + 28 = 379` for `boundary_disabled`, of which `375` shift `|Δ2f| > 10⁻¹²`).  
† `arm_b_results.json` records `boundary_diagnostics` on the `210`-trial full `ODAQ` corpus only; `ODAQ` no-anchors (`N=150`) reports `score_shifts_vs_base.n_changed_gt_1e12` (`3` for `contiguous_boundary_scan`; `78` for `boundary_disabled`, of which `75` exceed `10⁻³`). Across all corpora, `contiguous_boundary_scan` stays within `|Δρ| ≤ 0.00012` (`1.002 × 10⁻⁴` on `SEBASS_SAOC`, `1.138 × 10⁻⁴` on `ODAQ` no-anchors).

**Explicitly `UNMEASURED` regimes:**
- **`WASPAA 2025 Metrics Bake-Off`** (Zenodo `15843080` / `24332144`): `UNMEASURED`. Zenodo returned `HTTP 403 Forbidden` to Modal cloud egress IPs. Per policy we attempted no anti-bot workaround.
- **Full 4-cohort `ODAQ-Collection` listener statistics beyond the `210`-trial Zenodo subset**: `UNMEASURED` (the `210`-trial / `150`-no-anchor subset is `MEASURED` above).
- **Targeted 1-ULP frame-detection discontinuity audit**: remains `UNMEASURED`.

---

## 4. Speed and memory frontier (`MEASURED`)

We timed `48 kHz` mono audio in ephemeral Modal containers (`NVIDIA L4` `sm_89`, `8` allocated vCPU / `16 GiB` RAM, `torch 2.16.0+cu132`, CUDA `13.2`) against persistent single-thread GNU Octave `8.4.0` running pinned McGill `PQevalAudio-v1r0` ([verify2fmodel#295#issuecomment-7838752621](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621)). Each cell gives wall time and real-time factor (RTF), plus peak VRAM on CUDA.

| Implementation / device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=8, 5 s` | `B=32, 5 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`torch2fmodel` L4 CUDA (FP64 internal)** | `58.9 ms` (`17.0x`, `7.1 MiB`) | `289.8 ms` (`17.3x`, `15.3 MiB`) | `569.7 ms` (`17.6x`, `25.8 MiB`) | `283.8 ms` (`141.0x`, `118.8 MiB`) | `304.8 ms` (`525.0x`, `470.0 MiB`) | `110.7 ms` (`577.9x`, `436.5 MiB`) | `492.5 ms` (`649.8x`, `939.6 MiB`) | **`974.8 ms` (`656.5x`, `1,566.6 MiB`)** |
| **`torch2fmodel` CPU (`8` thr)** | `43.8 ms` (`22.8x`) | `209.1 ms` (`23.9x`) | `428.9 ms` (`23.3x`) | `489.9 ms` (`81.6x`) | `2,092 ms` (`76.5x`) | `698.4 ms` (`91.6x`) | `3,828 ms` (`83.6x`) | `7,703 ms` (`83.1x`) |
| **`torch2fmodel` CPU (`1` thr)** | `77.3 ms` (`13.0x`) | `353.9 ms` (`14.1x`) | `733.0 ms` (`13.6x`) | — | — | — | — | — |
| **McGill `PQevalAudio-v1r0` Octave (`1` thr)** | `7,982 ms` (`0.13x`) | `40,934 ms` (`0.12x`) | `80,695 ms` (`0.12x`) | — | — | — | — | — |
| **Forward+backward (`torch2fmodel`, L4 CUDA)** | — | `631.2 ms` (`7.92x`, `120.6 MiB`) | — | **`633.8 ms` (`63.1x`, `979.1 MiB`)** | — | — | — | — |

At the shorter `16,384`-sample (`0.341 s` at `48 kHz`, `B = 1`) matched window also benchmarked in [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948), forward+backward on L4 CUDA takes `51.8 ms` (`6.59x` RTF, `11.7 MiB` peak VRAM).

Three regimes matter in practice (`MEASURED`).
- **Single-thread and batched `8`-thread CPU:** `torch2fmodel` on `1`-thread CPU (`13.0x–14.1x` RTF) is `103×–116×` faster than persistent McGill Octave `PQevalAudio-v1r0` (`0.12x–0.13x` RTF). Batched `8`-thread CPU reaches `76.5x–91.6x` RTF (`~626×–730×` faster than Octave).
- **Unbatched `B = 1`:** `8`-thread CPU (`22.8x–23.9x` RTF) outperforms NVIDIA L4 CUDA (`17.0x–17.6x` RTF). At `5 s`, scaling `B = 1 → 64` increases work `64×` while L4 wall time rises `1.7×`, from `289.8 ms` to `492.5 ms`. The root cause, for example per-call dispatch latency versus FP64 throughput, is `UNMEASURED`.
- **Batched scoring & differentiable training on L4:** L4 reaches `656.5x` RTF at `B = 64 × 10 s` (`~5,300×` faster than Octave) with zero batch-extent rejection across all `B ≤ 64, D ≤ 10 s` cells. Forward+backward latency stays nearly flat as the batch grows (`631.2 ms` at `B = 1 × 5 s` vs `633.8 ms` at `B = 8 × 5 s`, `63.1x` RTF).

---

## 5. Binary64 subnormal decay and FTZ sensitivity (`MEASURED`)

Long silence or a hop-periodic stationary tone drives the modulation state into binary64 subnormals in both `torch2fmodel` and McGill. Flushing subnormals to zero leaves every measured feature, score and derivative unchanged to the last bit. We audited `torch2fmodel 0.9.4` (Modal AMD Zen 3 CPU and NVIDIA L4 CUDA) and pinned McGill `PQevalAudio-v1r0` (GNU Octave `8.4.0`) in [verify2fmodel#325#issuecomment-7860709802](https://github.com/turian/verify2fmodel/issues/325#issuecomment-7860709802). Detailed ledger notes are in [docs/reference-bugs.md](reference-bugs.md#mcgill-modulationstatechange-and-standalone-torch2fmodel-temporal_spread-binary64-subnormal-decay-and-period-1-fixed-point). Permanent executable Rust claims and five planted FTZ/threshold negative controls are in [`src/bin/modulation-subnormal-claims.rs`](../src/bin/modulation-subnormal-claims.rs) ([PR #334](https://github.com/turian/verify2fmodel/pull/334)).

- **109-band subnormal entry and `0.5 < r < 0.75` fixed-point dichotomy:** On both `42 s` transient-silence and transient-stationary-tone (`984.375 Hz` hop-periodic) witnesses, `ModulationState.change` decays multiplicatively (`difference == 0.0` exact) into IEEE-754 binary64 subnormals starting at band `108` (`frame 275`, `>= 5.8 s`) and completing across all `109/109` critical bands at band `0` (`frame 1,795`, `~38 s`). Because `0.5 < r < 0.75` (`max r <= 0.6727`) rounds `r * 2^-1074` back to `2^-1074` (`0x0000000000000001`), bands `0..=3` trap permanently at that period-1 subnormal fixed point while bands `4..=108` (`r < 0.5`) underflow to `+0.0`. Inside `two_f_model`, `temporal_spread.filtered` stays strictly normal (`>= 0.9627` — `0.962779…`, `0` subnormals). Calling `torch2fmodel`’s standalone `temporal_spread` helper with `excitation = 0.0` (`tau_100 = 0.030 s`) traps band `0` (`r = 0.5133`) at `2^-1074` while bands `1..=108` underflow to `+0.0`.
- **Zero FTZ numerical/autograd drift and no hardware slowdown:** Enabling `torch.set_flush_denormal(True)` shifts `AvgModDiff1B`, `ADBB`, `raw 2f`, `clipped 2f`, full `42 s` VJP, and `7 s` HVP by **`0.0` (`0 ULP`)** with zero `NaN`/`Inf`, and neither AMD Zen 3 (`0.98×` compute-bound `25M`-multiply `f64` microbenchmark) nor NVIDIA L4 FP64 (`0.99×`) incurs a binary64 subnormal slowdown.
- **Shared upstream behavior:** McGill `PQevalAudio-v1r0` (Octave `8.4.0`) matches `torch2fmodel 0.9.4` on both `7 s` end-to-end witnesses (`|Δ AvgModDiff1B| <= 1.01e-16`, `|Δ ADBB| = 0.0`, `|Δ 2f| = 0.0`, band `108` subnormal frames `275..289` and `+0.0` at frame `290`) and reproduces the identical `[0, 1, 2, 3]` fixed-point vs `4..=108` underflow split in direct `2,500`-frame `PQmodPatt` replay.

---

[Reference bugs](reference-bugs.md) · [Provenance](provenance.md) · [Implementation comparison](comparison.md) · [Research guide](omnibus.md) · [Back to the project](../README.md)
