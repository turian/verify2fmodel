#![forbid(unsafe_code)]
//! CLI entry point for end-to-end `torch2fmodel` waveform directional-derivative,
//! Richardson kink, branch-fingerprint, feature-gradient share, and VJP
//! isolation claims.
//!
//! Usage:
//! - `waveform-gradient-claims inputs`
//! - `waveform-gradient-claims check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]`
//! - `waveform-gradient-claims --controls`

#[path = "../../verification/waveform_gradient.rs"]
mod waveform_gradient;

#[cfg(test)]
#[path = "../../verification/numerical_claims.rs"]
mod numerical_claims;

use std::io::{self, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inputs") => {
            if args.len() != 1 {
                eprintln!("Usage: waveform-gradient-claims inputs");
                return ExitCode::FAILURE;
            }
            let bytes = waveform_gradient::canonical_recipe_bytes();
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            if let Err(err) = lock.write_all(&bytes) {
                eprintln!("FAIL write recipe: {err}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Some("check") => {
            let flags: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            let opts = match waveform_gradient::parse_check_args(&flags) {
                Ok(parsed) => parsed,
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    return ExitCode::FAILURE;
                }
            };
            let buf = match waveform_gradient::read_observation(io::stdin().lock()) {
                Ok(buf) => buf,
                Err(err) => {
                    eprintln!("FAIL read stdin: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match waveform_gradient::run_check_with_options(&opts, &buf) {
                Ok(msg) => {
                    println!("{msg}");
                    ExitCode::SUCCESS
                }
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("--controls") => {
            if args.len() != 1 {
                eprintln!("Usage: waveform-gradient-claims --controls");
                return ExitCode::FAILURE;
            }
            match waveform_gradient::run_planted_controls() {
                Ok(count) => {
                    println!(
                        "PASS waveform-gradient-claims baseline and {count} planted negative controls passed"
                    );
                    ExitCode::SUCCESS
                }
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!(
                "Usage: waveform-gradient-claims <inputs|check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]|--controls>"
            );
            ExitCode::FAILURE
        }
    }
}
