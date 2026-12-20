use super::super::{cuda_matrix, json};
use super::{Blocked, Check, Coverage, Failed, Index, Path, Value};

pub(super) const PRODUCT: &str = "torch2fmodel";
pub(super) const LIMIT: &str = "Legacy CUDA summaries do not bind the observer revision.";

pub(super) fn unique(bytes: &[u8]) -> Option<Value> {
    json(std::str::from_utf8(bytes).ok()?).ok()
}

pub(super) fn replay(dir: &Path, index: &Index, coverage: &mut Coverage) -> Check<()> {
    if index.observer_commit.is_some() || index.files.len() != 2 {
        return Err(Blocked("unexpected observer claim or attachment".into()));
    }
    let gpu = index.attachment(dir, "cuda.json")?;
    let manifest = index.attachment(dir, "qualification.json")?;
    if gpu["runtime"]["sha256"].as_str() != Some(index.wheel_sha256.as_str()) {
        return Err(Blocked("CUDA evidence refers to another wheel".into()));
    }
    let rows = gpu["modal_sweep"]
        .as_array()
        .ok_or_else(|| Blocked("missing modal_sweep".into()))?;
    for row in rows {
        let runtime = &row["runtime"];
        coverage.record(
            row["sku"].as_str().unwrap_or_default(),
            runtime["gpu"].as_str().unwrap_or_default(),
            runtime["compute_capability"].as_str().unwrap_or_default(),
        )?;
    }
    // The product reader additionally pins the complete measured runtime
    // profiles. A policy substitution cannot relax those narrower checks.
    let failed = cuda_matrix::check(&gpu, &manifest).map_err(Blocked)?;
    if failed != 0 {
        return Err(Failed(format!(
            "{failed}/{} CUDA configurations failed",
            rows.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bundle;
    use super::*;

    #[test]
    fn archived_failures_and_wrong_artifact_never_pass() {
        let gpu = include_bytes!("../../results/torch2fmodel/0.9.5/cuda.json");
        let manifest = include_bytes!("../../results/torch2fmodel/0.9.5/qualification.json");
        let mut bundle = Bundle::new();
        bundle.add("cuda.json", gpu);
        bundle.add("qualification.json", manifest);
        bundle.use_documented_index();
        let mut coverage = Coverage::new();
        assert_eq!(
            replay(&bundle.dir, &bundle.index, &mut coverage),
            Err(Failed("8/8 CUDA configurations failed".into()))
        );
        assert!(coverage.complete().is_ok());
        bundle.add("unexpected.json", b"{}");
        assert!(matches!(
            replay(&bundle.dir, &bundle.index, &mut Coverage::new()),
            Err(Blocked(_))
        ));
        bundle.index.files.remove("unexpected.json");
        bundle.index.observer_commit = Some("a".repeat(40));
        assert!(matches!(
            replay(&bundle.dir, &bundle.index, &mut Coverage::new()),
            Err(Blocked(_))
        ));
        bundle.index.observer_commit = None;
        bundle.index.wheel_sha256 = "a".repeat(64);
        assert_eq!(
            replay(&bundle.dir, &bundle.index, &mut Coverage::new()),
            Err(Blocked("CUDA evidence refers to another wheel".into()))
        );
    }
}
