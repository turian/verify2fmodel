//! The published release with every fix that our claims pin, in one place for all of them.

/// The release whose known failures the claims pin, and the published release with every fix.
const KNOWN_VERSION: &str = "0.9.6";
pub const FIXED_VERSION: &str = "0.9.8";
pub const FIXED_WHEEL: &str = "beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded";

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
