//! The sources that `./context` prints for this verifier. `scripts/context.rs` fetches,
//! checks and prints them, and is the same in turian/verifyzimtohrli.
use super::{Request, Result, archive, pdf, sha256, section};
use std::{fs, io};

pub const OPTIONS: &str = "-h --help --model --pdf --paper --kabal --standard --reference --mcgill --study --comparisons --sources --repo --all";
pub const HELP: &str = "usage: context [-h] [--model] [--pdf PDF] [--paper] [--standard] [--reference]
               [--study] [--comparisons] [--sources] [--repo] [--all]

Print selected audit sources together as UTF-8 text for private review.

options:
  -h, --help            show this help message and exit
  --model               April 2020 McGill calibration
  --pdf PDF             also read a local PDF, e.g. Kastner and Herre (2019)
  --paper, --kabal      Kabal report v2 (needs pdftotext)
  --standard            ITU-R BS.1387-1 (needs pdftotext)
  --reference, --mcgill
                        McGill PQevalAudio Basic v1r0
  --study               Torcoli et al. (2021) PDF text
  --comparisons         audioeval-rs 2f and PyEvalAudio
  --sources             model, three public PDFs and all three implementations
  --repo                verifier files at the local Git HEAD
  --all                 combine --sources and --repo
";

/// The option that takes a value.
pub const VALUED: Option<&str> = Some("--pdf");

pub fn parts(request: &Request) -> Result<Vec<String>> {
    let mut parts = Vec::new();
    if let Some(path) = &request.value {
        let data = fs::read(path).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => {
                format!("context: [Errno 2] No such file or directory: '{path}'")
            }
            _ => format!("context: {path}: {e}"),
        })?;
        parts.push(format!(
            "===== Reader-supplied PDF =====\nSHA-256 {}\n\n{}",
            sha256(&data)?,
            pdf(&data)?
        ));
    }
    if request.has("--model") || request.sources {
        parts.push(
            "===== AudioLabs · April 2020 McGill calibration · our transcription =====
https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams
Original model (2019) https://doi.org/10.1109/WASPAA.2019.8937179

x = -0.0282 * AvgModDiff1 - 0.8628
raw = 56.1345 / (1 + x*x) - 27.1451 * ADB + 86.3515
score = min(100, max(0, raw))"
                .to_owned(),
        );
    }
    if request.has("--study") || request.sources {
        parts.push(section(
            "Torcoli, Kastner and Herre (2021) · arXiv v1 · extracted PDF text",
            "https://arxiv.org/pdf/2110.11438v1",
            "bde62f73c1691db494b9499662eb08a47c4e239d7002e775e624d3d6c9df8b61",
            pdf,
        )?);
    }
    if request.has("--paper") || request.has("--kabal") || request.sources {
        parts.push(section(
            "Peter Kabal · Interpretation of ITU-R BS.1387 · report v2 · extracted PDF text",
            "https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf",
            "ec66459e9d49450420bb3624e073cb52939362b0a59cc6cd53f9465e9d23d722",
            pdf,
        )?);
    }
    if request.has("--standard") || request.sources {
        parts.push(section(
            "ITU-R BS.1387-1 (2001) · extracted PDF text",
            "https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf",
            "1a5da5f3cf550ff01438530145ef1988c2fc01463f66d9355e868b35213655b1",
            pdf,
        )?);
    }
    if request.has("--reference") || request.has("--mcgill") || request.sources {
        parts.push(section(
            "Peter Kabal · McGill PQevalAudio Basic v1r0",
            "https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz",
            "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a",
            |data| archive(data, Some(&|n| n.ends_with(".m") || n.ends_with("/README"))),
        )?);
    }
    if request.has("--comparisons") || request.sources {
        parts.push(section(
            "Comparison · audioeval-rs · 2f crate and power table generators",
            "https://codeload.github.com/valadaptive/audioeval-rs/tar.gz/bc70c427edd30b88ae4ff166aed37781fc072e0b",
            "a0b9039afc338dea57c79b9850fea98060fdad5579be79ab629079d64be14929",
            |data| archive(data, Some(&|n| n.contains("/crates/2f/") || n.contains("/scripts/pow_two_f"))),
        )?);
        parts.push(section(
            "Comparison · PyEvalAudio · 2f package and SASSEC notebook",
            "https://codeload.github.com/peladeaucome/PyEvalAudio/tar.gz/f6850b207a15d5722ae988b1eb169e2f8a7ba68e",
            "aa21afdb88f9538f18dcb3a7977bac4c5d2bcdc4bd8403ae20b54cd61903bd57",
            |data| archive(data, Some(&|n| (n.contains("/Installation/PyEvalAudio/") && n.ends_with(".py")) || n.ends_with("/test_csv.ipynb"))),
        )?);
    }
    Ok(parts)
}
