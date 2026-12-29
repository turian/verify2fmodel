//! Shared architecture coverage and byte identity. Model-specific observations
//! go directly to the same Rust readers used by the release checks.
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::Path;
use std::process::ExitCode;
use verifier::hex::to_hex;

mod capabilities;
// What this product observes, and the readers of those observations.
mod observations;
#[path = "verifier.rs"]
mod verifier;
use Problem::*;
use observations::Index;

#[derive(Debug, PartialEq)]
enum Problem {
    Blocked(String),
    Failed(String),
}
type Check<T> = Result<T, Problem>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    schema: String,
    cells: Vec<Cell>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    sku: String,
    cc: String,
    names: Vec<String>,
    #[serde(default)]
    substitutes: Vec<String>,
    #[serde(default)]
    advisory: bool,
}

fn digest(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

/// Write generated waveforms, unless this machine generated other bytes than we pinned.
fn emit(bytes: &[u8], pin: &str) -> Check<()> {
    if digest(bytes) != pin {
        return Err(Blocked("waveform generation drifted".into()));
    }
    std::io::stdout()
        .lock()
        .write_all(bytes)
        .map_err(|e| Blocked(format!("writing inputs: {e}")))
}

fn pinned(path: &Path, pin: &str, limit: u64) -> Check<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|_| Blocked(format!("unreadable {}", path.display())))?;
    if bytes.is_empty() || bytes.len() as u64 > limit || digest(&bytes) != pin {
        return Err(Blocked(format!(
            "size or digest mismatch for {}",
            path.display()
        )));
    }
    Ok(bytes)
}

impl Index {
    // The adapter permits only fixed filenames or names from the checked matrix.
    fn attachment(&self, dir: &Path, name: &str) -> Check<Value> {
        let hash = self
            .files
            .get(name)
            .ok_or_else(|| Blocked(format!("missing {name}")))?;
        let data = pinned(&dir.join(name), hash, 4 << 20)?;
        observations::unique(&data).ok_or_else(|| Blocked(format!("invalid JSON in {name}")))
    }
}

struct Coverage {
    policy: Policy,
    seen: BTreeSet<String>,
    /// Whether the index also holds a run on two L40S devices.
    isolated: bool,
    warnings: Vec<String>,
}

impl Coverage {
    fn new() -> Self {
        Self {
            // JSON syntax is the portable subset of the shared YAML policy.
            policy: serde_json::from_str(include_str!("gpu-matrix.yaml")).expect("checked matrix"),
            seen: BTreeSet::new(),
            isolated: false,
            warnings: Vec::new(),
        }
    }

    fn record(&mut self, sku: &str, name: &str, cc: &str) -> Check<()> {
        let cell = self
            .policy
            .cells
            .iter()
            .find(|c| c.sku == sku)
            .ok_or_else(|| Blocked(format!("unknown requested cell {sku}")))?;
        if self.seen.contains(sku) {
            return Err(Blocked(format!("duplicate {sku}")));
        }
        if cell.cc != cc {
            return Err(Failed(format!(
                "{sku} expected CC {}, observed {cc}",
                cell.cc
            )));
        }
        if cell.substitutes.iter().any(|n| n == name) {
            self.warnings.push(format!("{name} substituted for {sku}"));
        } else if !cell.names.iter().any(|n| n == name) {
            return Err(Failed(format!("unexpected device {name} for {sku}")));
        }
        self.seen.insert(sku.to_owned());
        Ok(())
    }

    fn complete(&self) -> Check<()> {
        let absent: Vec<_> = self
            .policy
            .cells
            .iter()
            .filter(|cell| !cell.advisory && !self.seen.contains(&cell.sku))
            .map(|cell| cell.sku.as_str())
            .collect();
        if !absent.is_empty() {
            return Err(Blocked(format!(
                "missing GPU observations: {}",
                absent.join(", ")
            )));
        }
        Ok(())
    }
}

fn scan(wheel: &[u8]) -> Check<()> {
    capabilities::check(wheel).map_err(|msg| Blocked(msg.into()))?;
    println!(
        "Checked static GPU capabilities for {}. Runtime unverified.",
        observations::PRODUCT
    );
    Ok(())
}

fn verify(dir: &Path, index_hash: &str, wheel: &Path, observations_only: bool) -> Check<Coverage> {
    let data = pinned(&dir.join("sweep.json"), index_hash, 32 << 10)?;
    // Serde alone would also take the fields as a positional array.
    let index: Index = observations::parse_record(&data)
        .map_err(|_| Blocked("invalid sweep index".into()))?;
    let mut coverage = Coverage::new();
    if index.schema != coverage.policy.schema || index.product != observations::PRODUCT {
        return Err(Blocked("wrong matrix version or product".into()));
    }
    let wheel = pinned(wheel, &index.wheel_sha256, 32 << 20)?;
    observations::replay(dir, &index, &wheel, &mut coverage)?;
    coverage.complete()?;
    if !observations_only {
        scan(&wheel)?;
    }
    Ok(coverage)
}

fn run(args: &[String]) -> Check<()> {
    let [dir, index_hash, wheel, rest @ ..] = args else {
        return Err(Blocked(
            "verify-gpu-sweep DIR INDEX_SHA256 WHEEL [--observations-only]".into(),
        ));
    };
    let observations_only = match rest {
        [] => false,
        [option] if option == "--observations-only" => true,
        _ => return Err(Blocked("unexpected GPU sweep arguments".into())),
    };
    let coverage = verify(
        Path::new(dir),
        index_hash,
        Path::new(wheel),
        observations_only,
    )?;
    for warning in coverage.warnings {
        eprintln!("WARN {warning}");
    }
    if !coverage.seen.contains("B300") {
        eprintln!("WARN advisory B300 unmeasured");
    }
    eprintln!(
        "Checked {} GPU observations against {}",
        coverage.seen.len(),
        coverage.policy.schema
    );
    if !observations_only {
        // Neither product currently emits the remaining bound observations.
        // A successful partial replay must never silently open the release gate.
        let devices = if coverage.isolated {
            ""
        } else {
            "two L40S devices, "
        };
        return Err(Blocked(format!(
            "{} Full sweep requires a bound run, L40S ODAQ and sanitizer evidence, {devices}old-runtime and driver-580 controls. Reuse unsupported.",
            observations::LIMIT
        )));
    }
    println!(
        "Checked architecture observations only. {} Full release unverified.",
        observations::LIMIT
    );
    Ok(())
}

pub(super) fn cli(args: &[String]) -> Option<ExitCode> {
    let result = match args.first()?.as_str() {
        "verify-gpu-sweep" => run(&args[1..]),
        "verify-gpu-wheel" => match &args[1..] {
            [wheel, hash] => pinned(Path::new(wheel), hash, 32 << 20).and_then(|data| scan(&data)),
            _ => Err(Blocked("verify-gpu-wheel WHEEL WHEEL_SHA256".into())),
        },
        name if args.len() == 1 => {
            let (bytes, pin) = observations::generated(name)?;
            emit(&bytes, pin)
        }
        _ => return None,
    };
    Some(match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failed(msg)) => {
            eprintln!("FAIL {msg}");
            ExitCode::FAILURE
        }
        Err(Blocked(msg)) => {
            eprintln!("BLOCKED {msg}");
            ExitCode::from(2)
        }
    })
}

#[cfg(test)]
mod tests;
