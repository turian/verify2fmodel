# What can we share with a verifier result?

We start with our method, a synthetic recipe, input hashes and a link to
the measurement. For example, we can reproduce the [threshold at 200 and
201](../formal/rust/tests/boundaries.rs) from five signed integers per
channel. We need only the [Rust crate](../formal/rust), the [pinned
compiler](../rust-toolchain.toml) and the test. No recording is involved.

The [public source decision](https://github.com/turian/verify2fmodel/issues/23#issuecomment-7725113103)
covers this GitHub repository. We review each fixture download, release,
Pages build and archive or DOI deposit separately. The [research preview](https://github.com/turian/verify2fmodel/issues/17)
stays private. Our [license](../LICENSE) covers original code under Apache-2.0.
The [third-party notice](../THIRD_PARTY_NOTICES.md) preserves upstream terms.
A digest identifies bytes. It gives us no additional permission to distribute them.

## What travels with each result?

For a **new verifier export** we propose to **keep** the minimum needed to
explain the result and **exclude** material the reader can obtain elsewhere.
We withhold **unresolved** items until we have a basis for the proposed use.
The linked manifests and scripts give the exact revisions and SHA-256 values
where available.

| Origin and evidence | Disposition |
| --- | --- |
| Our Rust model, Lean statements and proofs, scripts and synthetic tests. The [input manifest](../formal/inputs.sha256) pins the Rust crate, the gate and scanner challenges and the definitions they import. The Rust crate and `PcmBounds.lean` started from [the original first slice](https://github.com/turian/torch2fmodel/tree/8cc7ebf8492bcc21d8666a0f827bbbcfbb6be525/experiments/first-slice). We added the challenges later. | **Keep** original source, [citation](../CITATION.cff), license, notices and the verifier commit. The hashes cover only the listed files. |
| We pin [Charon, Aeneas, Lean, Mathlib and the extraction compiler](../extraction.toml). The [extractor](../formal/aeneas/extract.rs) reports translation hashes. | **Keep** pins, commands, translation hashes and proof verdicts. **Exclude** binaries, caches and vendored dependencies under their own terms. Redistribution of generated Lean and intermediate `.llbc` files is **unresolved**. We can regenerate them on the [extraction runner](../.github/workflows/extraction.yml). |
| Our [synthetic stereo generator](../adapters/release/replay.rs) and [WAV hashes and expected values](../adapters/release/check.rs). The [trace digest and attribution](../adapters/release/README.md) identify the McGill Basic v1r0 observation on Octave 8.4.0. | **Keep** the recipe, hashes and attributed comparison summary. The [synthetic replay summary](../results/torch2fmodel/0.9.0/independent.json) records two aggregate features, the scores, digests, controls and the hosted runner’s installation path. We retain this exact public JSON to check the producer digest. **Exclude** individual frame observations and TSV files. Separate distribution of the historical trace is **unresolved**. |
| The product's [0.9.0 archive decision](https://github.com/turian/torch2fmodel/issues/78#issuecomment-7730917953) covers 109 frequency triples from Peter Kabal's McGill `PQCB.m` and five [April 2020 AudioLabs coefficients](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams). | **Keep** the [numerical attribution](https://github.com/turian/torch2fmodel/blob/7d41aacdf1c23d6891f7e429d2929910298824c2/THIRD_PARTY_NOTICES.md) and [producer and distribution digests](../results/torch2fmodel/0.9.0/qualification.json) for the tested wheel and sdist. **Exclude** product archives. A standalone table export is **unresolved**. |
| [PyEvalAudio and audioeval-rs](https://github.com/turian/torch2fmodel/blob/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f/experiments/six-pairs/inputs.json) and [other upstream programs](https://github.com/turian/torch2fmodel/blob/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f/experiments/six-pairs/alternatives.py) have separate source pins and terms. The [Octave observer](https://github.com/turian/torch2fmodel/blob/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f/experiments/first-slice/mcgill/trace.py) combines `wavread.m`, `mcgill_compat.m`, filename aliases and a modified McGill driver. | **Exclude** upstream programs, binaries and the assembled shim directory. Redistribution of the modified driver is **unresolved**. We use the [workflow's original download and pinned observer](../.github/workflows/odaq.yml) for permitted replay. |

## Which measurements can we reproduce?

**SASSEC.** The [archive review and hashes](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925)
identify CC BY-NC-SA 2.0 for the audio and CC BY-NC-SA 4.0 for the
subjective grades. We exclude both. We found no separate grant in the
model target archive for `ReferenceNumbers.csv`. We withhold the CSV and
derived per-pair traces. We keep the [product's aggregate comparison](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7727091275)
with its denominators and wheel hash. Reproducing all 182 comparisons
requires the [publisher inputs and product procedure](https://github.com/turian/torch2fmodel/blob/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f/experiments/six-pairs/README.md#full-audioeval-rs-comparison).

**ODAQ v1 and BSU.** We credit Torcoli et al., Fraunhofer IIS and Netflix,
and Dick et al. for the BSU addendum. The [study inventory](https://github.com/turian/verifyzimtohrli/blob/917b503ec04293dfcba449989b3929c828a42d9c/docs/odaq.md#inputs-and-permissions)
records CC BY 4.0 for listening data. Each processed recording inherits its
source terms. The full set includes noncommercial material. For permitted
noncommercial research we use the [two publisher archives and pinned decoder](../adapters/odaq/README.md#reuse-private-inputs-offline).
We keep credits and both notices with the private stage. Before reuse we [check the stage](../adapters/odaq/check_stage.rs)
and require both notices to match the [recorded digests](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925).
[Testing the notices with synthetic files](https://github.com/turian/verify2fmodel/pull/68)
does not establish that a complete private stage passed the new check.

We exclude audio, stage manifests, grades, individual scores and traces.
We keep reviewed [aggregate fields](../adapters/odaq/receipt.rs) with
their scope. A full candidate comparison requires 210 entries, 194 distinct
decoded pairs and 22 references. Without the private inputs we mark that
comparison **unmeasured**. We label installation, pilot and timing results
separately. We apply the same rule to benchmark tables, retaining measured
coverage, configuration and digests and withholding raw rows and logs.

### ITU-R BS.1387-1 and BS.1387-2 conformance archives

The 16 official ITU-R BS.1387 PEAQ conformance pairs (`32` stereo 48 kHz 16-bit
PCM RIFF/WAVE files) and primary standard texts are publicly accessible from ITU
without an access gate (`OBSERVED`,
[verify2fmodel#294#issuecomment-7837554029](https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029)).
The BS.1387-1 component URL (`R-REC-BS.1387-1-200111-S!!ZIP-E.zip`) serves a
RAR archive (`Rar!`) despite its `.zip` extension. The BS.1387-2 component URL
is a standard ZIP that repackages the exact same `32` WAV files (`32/32`
`SHA-256` byte-identical via `bsdtar`, zero diffs).

| Artifact | Public URL (`HTTP 200 OK`) | Size (bytes) | `SHA-256` |
| --- | --- | ---: | --- |
| ITU-R BS.1387-2 (05/2023) components ZIP | `https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-2-202305-I!!ZIP-E.zip` | `65,169,089` | `91c756b61393686b057d579b501d454fe9b8a50f041b5a2bc4225a72b0fbd43a` |
| ITU-R BS.1387-1 (11/2001) components (RAR misnamed `.zip`) | `https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S!!ZIP-E.zip` | `43,427,474` | `402b81ab1f31e84955130ede0a44a6971acc93cd9b76331c6b8a4696a10900c3` |
| ITU-R BS.1387-1 (11/2001) PDF | `https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S!!PDF-E.pdf` | `775,770` | `1a5da5f3cf550ff01438530145ef1988c2fc01463f66d9355e868b35213655b1` |
| ITU-R BS.1387-2 (05/2023; 2026 editorial amendment) PDF | `https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-2-202305-I!!PDF-E.pdf` | `2,244,530` | `a6ab29c0ad2cc2f87eec416df4bbc30479eda109d050266b17c28e7510dabb58` |
| McGill MATLAB `PQevalAudio-v1r0` | `https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz` | `16,827` | `3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a` |
| McGill C `AFsp-v9r0` | `https://www.mmsp.ece.mcgill.ca/Documents/Downloads/AFsp/AFsp-v9r0.tar.gz` | `1,548,031` | `5e9c257e301b34e1fef3130046dcf9df100ac2dcf42db138aba6d6dad619b36a` |
| Kabal Technical Report (`Version 2: 2003-12-08`) | `https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf` | `497,055` | `ec66459e9d49450420bb3624e073cb52939362b0a59cc6cd53f9465e9d23d722` |

**Non-redistribution terms (`COPYRIGHT_1.RTF`).** Both ITU component archives
include `COPYRIGHT_1.RTF`, acknowledging EBU (for selected EBU SQAM tracks) and
Dolby Laboratories (for the Pitch Pipe recording) and stating that the test
items *"can only be used for the purposes of testing and evaluating of
measurement systems according to the PEAQ standard as part of the Recommendation
ITU-R BS.1387"* and that *"Any other use is not permitted and will be considered
as copyright infringement."* **Disposition.** We **exclude** all 32 WAV files
from Git repositories, releases, and public exports. We permit only ephemeral
download-and-verify conformance runs and retain only the archive/file
digests and aggregate summaries, recorded in
[docs/reference-bugs.md](reference-bugs.md#mcgill-pqevalaudio-v1r0-and-afsp-v9r0-pass-only-116-official-itu-r-bs1387-basic-conformance-items).

## Before we publish

We use the [export review](https://github.com/turian/verify2fmodel/issues/3)
and [visibility checklist](https://github.com/turian/verify2fmodel/issues/26)
for the exact proposed destination. This inventory records scope. The
export manifest, dry run and negative controls remain open.

1. We list each selected path, origin, revision, digest, terms, credit,
   destination and disposition. We keep the mapping to private originals
   outside the export. We exclude private issue links and attachments.
2. We stage only listed files in an empty directory. We inspect rendered
   pages, downloads, JSON, JavaScript payloads, assets and source maps.
   We reproduce one allowed example without credentials or private links.
   In separate copies we add a restricted path and an unlisted generated
   download. The export check must reject each.
3. Before a visibility change we review all reachable history, branches,
   tags, wiki history, issue and PR text, comments, discussions, attachments,
   releases and assets. We inspect Actions workflows, logs, annotations,
   summaries, artifacts and caches. If we cannot account for the history,
   we limit the proposal to a clean, selected export.
4. We record the reviewed commit and separate authorization. From the repository
   root we run `target/debug/source-visibility check` after `cargo build --locked --bins`.
   The [visibility tool](../.github/source-visibility.rs) uses the GitHub CLI
   to check the repository identity, default branch and public visibility
   without changing them. We also verify anonymous access to repository
   `1497301439`, its README and [roadmap](https://github.com/turian/verify2fmodel/issues/1),
   then check the intended public files and confirm withheld material is
   absent. We record the URLs, scope and outcome with the release.

[Research guide](omnibus.md) · [Release runbook](release.md)
