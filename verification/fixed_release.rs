//! The published release with every fix that our claims pin, in one place for all of them.

/// The release whose known failures the claims pin, and the published release with every fix.
const KNOWN_VERSION: &str = "0.9.6";
pub const FIXED_VERSION: &str = "0.9.9";
pub const FIXED_WHEEL: &str = "1d16b6187e6ac03475a2fc148d8b12df54d73dfe57c591d0c39e5f2412e8358c";

/// The version and wheel to require of an observation that names version `seen`. A claim
/// that pins a known failure also accepts the published fix, and nothing else.
pub fn release<'a>(seen: &str, version: &'a str, wheel: &'a str) -> (&'a str, &'a str) {
    if version == KNOWN_VERSION && seen == FIXED_VERSION {
        (FIXED_VERSION, FIXED_WHEEL)
    } else {
        (version, wheel)
    }
}

#[test]
fn only_a_known_failure_accepts_the_published_fix_and_each_version_keeps_its_wheel() {
    let known = (KNOWN_VERSION, "known wheel");
    let accepts = |claim: (&str, &str), version: &str, wheel: &str| {
        release(version, claim.0, claim.1) == (version, wheel)
    };
    assert!(accepts(known, KNOWN_VERSION, known.1));
    assert!(accepts(known, FIXED_VERSION, FIXED_WHEEL));
    // Neither release may stand in for the other, and other claims accept no fix.
    assert!(!accepts(known, FIXED_VERSION, known.1));
    assert!(!accepts(known, KNOWN_VERSION, FIXED_WHEEL));
    assert!(!accepts(("0.9.5", "older wheel"), FIXED_VERSION, FIXED_WHEEL));
}

#[test]
fn the_wheel_is_the_one_in_the_record_of_its_version() {
    let record = format!("{}/results/torch2fmodel/{FIXED_VERSION}/checksums.sha256", env!("CARGO_MANIFEST_DIR"));
    let line = format!("{FIXED_WHEEL}  torch2fmodel-{FIXED_VERSION}-py3-none-any.whl");
    assert!(std::fs::read_to_string(record).unwrap().lines().any(|row| row == line));
}
