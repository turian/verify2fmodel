//! Review the package's static CUDA surface without importing the candidate.
//! This conservative source guard is separate from archive authentication
//! and from observing dynamic code generation or runtime library loading.
use std::collections::BTreeSet;
use std::io::{Cursor, Read};
use zip::ZipArchive;

const PACKAGE: &str = "torch2fmodel";
// The product candidate advances before the verifier package version.
pub(crate) const VERSION: &str = "0.9.6";
pub(crate) const MODULES: &[&str] = &[
    "__init__.py",
    "_basic_bands.py",
    "batch.py",
    "detection.py",
    "excitation.py",
    "frames.py",
    "functional.py",
    "metric.py",
    "modulation.py",
    "power.py",
    "read_plan.py",
    "reducers.py",
    "score.py",
    "temporal.py",
    "waveform.py",
];
pub(crate) const FILE: &str = "gpu-capabilities.json";
pub(crate) const MANIFEST: &str = concat!(
    r#"{"schema":"gpu-capabilities-v1","tier":"base","kernels":[]}"#,
    "\n"
);

fn inventory() -> BTreeSet<String> {
    let info = format!("{PACKAGE}-{VERSION}.dist-info");
    let mut names = BTreeSet::new();
    for name in MODULES.iter().copied().chain(["py.typed", FILE]) {
        names.insert(format!("{PACKAGE}/{name}"));
    }
    for name in [
        "METADATA",
        "WHEEL",
        "RECORD",
        "licenses/LICENSE",
        "licenses/THIRD_PARTY_NOTICES.md",
    ] {
        names.insert(format!("{info}/{name}"));
    }
    names
}

fn source(code: &str) -> Result<(), &'static str> {
    if code.contains("__global__") {
        return Err("undeclared CUDA kernel");
    }
    if code.is_empty()
        || code.contains('\0')
        || [
            "triton",
            "cupy",
            "cpp_extension",
            "load_library",
            "nvrtc",
            "cuda.bindings",
            "cuLaunchKernel",
            "cuModuleLoad",
        ]
        .iter()
        .any(|s| code.contains(s))
    {
        return Err("unexpected GPU loader surface");
    }
    Ok(())
}

pub(crate) fn check(bytes: &[u8]) -> Result<(), &'static str> {
    let invalid = "invalid GPU wheel";
    let mut wheel = ZipArchive::new(Cursor::new(bytes)).map_err(|_| invalid)?;
    if wheel.has_duplicate_names() || wheel.offset() != 0 || !wheel.comment().is_empty() {
        return Err(invalid);
    }
    let mut required = inventory();
    let prefix = format!("{PACKAGE}/");
    let info = format!("{PACKAGE}-{VERSION}.dist-info/");
    for i in 0..wheel.len() {
        let mut file = wheel.by_index(i).map_err(|_| invalid)?;
        let path = file.name().map_err(|_| invalid)?.into_owned();
        let kind = file.unix_mode().unwrap_or(0) & 0o170000;
        if file.is_dir()
            && matches!(kind, 0 | 0o040000)
            && (path == prefix || path == info || path == format!("{info}licenses/"))
        {
            continue;
        }
        if !matches!(kind, 0 | 0o100000) || file.is_dir() || !required.remove(&path) {
            return Err("unexpected GPU wheel member");
        }
        let Some(name) = path.strip_prefix(&prefix) else {
            continue;
        };
        let size = file.size();
        let mut text = String::new();
        const LIMIT: u64 = 1 << 20;
        if size > LIMIT
            || file
                .by_ref()
                .take(LIMIT + 1)
                .read_to_string(&mut text)
                .map_err(|_| invalid)? as u64
                != size
        {
            return Err(invalid);
        }
        match name {
            FILE if text != MANIFEST => return Err("incorrect GPU capability manifest"),
            "py.typed" if !text.is_empty() => return Err("invalid PEP 561 marker"),
            FILE | "py.typed" => (),
            _ => source(&text)?,
        }
    }
    if !required.is_empty() {
        return Err("incomplete GPU wheel inventory");
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn fixture(
    edit: impl FnOnce(&mut std::collections::BTreeMap<String, String>),
) -> Vec<u8> {
    use std::io::Write;
    use zip::{ZipWriter, write::SimpleFileOptions};
    let mut files = std::collections::BTreeMap::new();
    for name in inventory() {
        let text = match name.rsplit('/').next().unwrap() {
            "py.typed" => "",
            FILE => MANIFEST,
            _ => "# fixture",
        };
        files.insert(name, text.to_string());
    }
    edit(&mut files);
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    for (path, text) in files {
        zip.start_file(path, SimpleFileOptions::default()).unwrap();
        zip.write_all(text.as_bytes()).unwrap();
    }
    zip.finish().unwrap().into_inner()
}

#[test]
fn wheel_controls() {
    check(&fixture(|_| {})).unwrap();
    let manifest = format!("{PACKAGE}/{FILE}");
    let missing = fixture(|files| {
        files.remove(&manifest);
    });
    assert_eq!(check(&missing), Err("incomplete GPU wheel inventory"));
    let changed = fixture(|files| {
        files.insert(manifest, MANIFEST.replace("base", "custom"));
    });
    assert_eq!(check(&changed), Err("incorrect GPU capability manifest"));
    let extra = fixture(|files| {
        files.insert(format!("{PACKAGE}/extra.cubin"), "binary".into());
    });
    assert_eq!(check(&extra), Err("unexpected GPU wheel member"));
    for code in [
        "__global__ void extra(",
        "import triton",
        "from cuda.bindings import nvrtc",
    ] {
        let extra = fixture(|files| {
            files.insert(format!("{PACKAGE}/functional.py"), code.into());
        });
        assert!(check(&extra).is_err());
    }
    check(&fixture(|_| {})).unwrap();
}
