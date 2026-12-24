use super::*;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct Bundle {
    pub(super) dir: PathBuf,
    pub(super) index: Index,
}

impl Bundle {
    pub(super) fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gpu-sweep-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("wheel"), b"synthetic wheel").unwrap();
        Self {
            dir,
            index: Index {
                schema: "gpu-architectures-v1".into(),
                product: observations::PRODUCT.into(),
                wheel_sha256: digest(b"synthetic wheel"),
                observer_commit: None,
                files: BTreeMap::new(),
            },
        }
    }

    pub(super) fn add(&mut self, name: &str, data: &[u8]) {
        fs::write(self.dir.join(name), data).unwrap();
        self.index.files.insert(name.into(), digest(data));
    }

    pub(super) fn use_documented_index(&mut self) {
        let bytes = include_bytes!("../../verification/gpu-sweep-example.json");
        let guide = include_str!("../../docs/gpu-sweep.md");
        assert!(guide.contains(digest(bytes).as_str()));
        let index: Index = serde_json::from_value(observations::unique(bytes).unwrap()).unwrap();
        assert_eq!(index.schema, self.index.schema);
        assert_eq!(index.product, self.index.product);
        assert_eq!(index.files, self.index.files);
        self.index = index;
    }

    pub(super) fn args(&self) -> Vec<String> {
        let data = serde_json::to_vec(&serde_json::json!({
            "schema":self.index.schema, "product": self.index.product,
            "wheel_sha256": self.index.wheel_sha256,
            "observer_commit":self.index.observer_commit,
            "files":self.index.files
        }))
        .unwrap();
        fs::write(self.dir.join("sweep.json"), &data).unwrap();
        vec![
            self.dir.to_str().unwrap().into(),
            digest(&data),
            self.dir.join("wheel").to_str().unwrap().into(),
        ]
    }
}

impl Drop for Bundle {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.dir).unwrap();
    }
}

#[test]
fn scan_requires_the_reviewed_bytes_and_the_expected_inventory() {
    let bundle = Bundle::new();
    let wheel = bundle.dir.join("wheel");
    let bytes = capabilities::fixture(|_| {});
    fs::write(&wheel, &bytes).unwrap();
    let mut args = vec![
        "verify-gpu-wheel".into(),
        wheel.to_str().unwrap().into(),
        digest(&bytes),
    ];
    assert_eq!(cli(&args), Some(ExitCode::SUCCESS));
    let changed = capabilities::fixture(|files| {
        files.insert("extra.so".into(), "extension".into());
    });
    fs::write(wheel, &changed).unwrap();
    assert_eq!(cli(&args), Some(ExitCode::from(2)));
    args[2] = digest(&changed);
    assert_eq!(cli(&args), Some(ExitCode::from(2)));
}

#[test]
fn edited_index_wheel_and_raw_bytes_block_independently() {
    let mut bundle = Bundle::new();
    bundle.add("cell.json", br#"{"score":1}"#);
    assert_eq!(
        bundle.index.attachment(&bundle.dir, "cell.json").unwrap()["score"],
        1
    );
    fs::write(bundle.dir.join("cell.json"), br#"{"score":0}"#).unwrap();
    assert!(bundle.index.attachment(&bundle.dir, "cell.json").is_err());
    let args = bundle.args();
    fs::write(bundle.dir.join("sweep.json"), "{}").unwrap();
    assert!(matches!(run(&args),Err(Blocked(msg)) if msg.contains("digest mismatch")));
    let args = bundle.args();
    fs::write(&args[2], b"rebuilt").unwrap();
    assert!(matches!(run(&args),Err(Blocked(msg)) if msg.contains("digest mismatch")));
    assert!(observations::unique(br#"{"x":{"value":1,"value":2}}"#).is_none());
}

#[test]
fn seven_distinct_architectures_and_only_declared_substitutions() {
    let mut coverage = Coverage::new();
    assert_eq!(coverage.policy.cells.len(), 8);
    assert!(coverage.record("A100-40GB", "NVIDIA A30", "8.0").is_err());
    assert!(coverage.record("L40S", "NVIDIA L4", "8.9").is_err());
    assert!(coverage.record("H200", "NVIDIA H200", "8.0").is_err());
    assert!(coverage.record("T4", "Tesla T4", "7.0").is_err());
    for (sku, name, cc) in [
        ("T4", "Tesla T4", "7.5"),
        ("A10", "NVIDIA A10G", "8.6"),
        ("A100-40GB", "NVIDIA A100 80GB PCIe", "8.0"),
        ("L40S", "NVIDIA L40S", "8.9"),
        ("H200", "NVIDIA H100 80GB HBM3", "9.0"),
        ("B200", "NVIDIA B200", "10.0"),
        (
            "RTX-PRO-6000",
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "12.0",
        ),
    ] {
        assert!(coverage.complete().is_err());
        coverage.record(sku, name, cc).unwrap();
    }
    assert!(coverage.complete().is_ok());
    assert_eq!(coverage.warnings.len(), 2);
    assert!(coverage.record("A10", "NVIDIA A10", "8.6").is_err());
    assert!(coverage.record("B300", "NVIDIA B200", "10.3").is_err());
    coverage
        .record("B300", "NVIDIA B300 SXM6 AC", "10.3")
        .unwrap();
}

#[test]
fn stale_product_and_unverified_reuse_are_not_accepted() {
    let mut bundle = Bundle::new();
    bundle.index.product = "other-product".into();
    assert!(matches!(run(&bundle.args()), Err(Blocked(reason)) if reason.contains("product")));
    let data=br#"{"schema":"gpu-architectures-v1","product":"x","wheel_sha256":"","files":{},"reuse":"previous-release"}"#;
    let mut args = bundle.args();
    fs::write(bundle.dir.join("sweep.json"), data).unwrap();
    args[1] = digest(data);
    assert_eq!(run(&args), Err(Blocked("invalid sweep index".into())));
    args.push("--reuse".into());
    assert!(matches!(run(&args),Err(Blocked(reason)) if reason.contains("arguments")));
}

#[test]
fn a_positional_index_is_not_evidence() {
    let bundle = Bundle::new();
    let mut args = bundle.args();
    // The named index passes its reader and stops at the missing observations.
    assert_ne!(run(&args), Err(Blocked("invalid sweep index".into())));
    let index = &bundle.index;
    let data = serde_json::to_vec(&serde_json::json!([
        index.schema, index.product, index.wheel_sha256, index.observer_commit, index.files
    ]))
    .unwrap();
    assert!(serde_json::from_slice::<Index>(&data).is_ok());
    fs::write(bundle.dir.join("sweep.json"), &data).unwrap();
    args[1] = digest(&data);
    assert_eq!(run(&args), Err(Blocked("invalid sweep index".into())));
}
