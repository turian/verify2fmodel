//! The steps both evidence readers require. Keep this file dependency-free:
//! src/bin/suite.rs compiles it with rustc alone, and scripts/release.rs shares it.
//!
//! Each contract lists every named step of its workflow in order. The release
//! reader's tests compare both and fail when a workflow and its contract differ.

pub struct Contract {
    #[allow(dead_code)] // The release reader finds runs by file, except in its tests.
    pub workflow: &'static str,
    pub file: &'static str,
    pub job: &'static str,
    /// The newest release whose workflow predates the step, then the step name.
    /// An empty release marks a step that every release ran.
    pub steps: &'static [(&'static str, &'static str)],
}

/// Published releases, oldest first. A release listed here keeps the steps its own
/// workflow ran. Every other revision must satisfy the whole current contract.
/// To add a step after a new release, append that release here and name it in the step's row.
pub const RELEASES: [(&str, &str); 7] = [
    ("0.9.0", "78e072795641a4d87e7fdb0d93218912ee6674e9"),
    ("0.9.1", "10f331dfca8156dfed67886561eb3f04374724d3"),
    ("0.9.2", "2b6f01413d0fc645afaf354f58ae7ec8d27bb262"),
    ("0.9.3", "aa6647538567fad8d734f24d3047a349d70d39bb"),
    ("0.9.4", "9d0a7f2e91c319a95e333282139483cc9f2fea06"),
    ("0.9.5", "f3e4de396cd88525443e5cf7c74b261e68f9ad85"),
    ("0.9.6", "4027c278849eea331e97e2326c8dcb72dd9714fb"),
];

/// A pull request run may record this step as skipped when none of its inputs changed.
#[allow(dead_code)] // The release reader reads main pushes, which never skip.
pub const REPLAY: &str = "Replay the model and reject a weaker theorem in a clean sandbox";

pub const BOUNDARIES: Contract = Contract {
    workflow: "Replay the pinned boundary model",
    file: "boundaries.yml",
    job: "boundaries",
    steps: &[
        ("0.9.5", "Check all tracked Markdown links"),
        ("", "Install pinned Rust and build the verifier tools"),
        ("", "Check the read-only release evidence reader"),
        ("", "Check the software citation and update policy"),
        ("", "Check the source context and repository export"),
        ("0.9.1", "Test the installed-wheel reader's clip checks"),
        ("", "Check detection and clipping margins in six pinned traces"),
        ("", "Check the offline ODAQ comparison controls"),
        ("", "Install pinned Lean and stage Bubblewrap"),
        ("0.9.1", "Check Lake package metadata and independent consumer import"),
        ("0.9.1", "Install 32-bit multilib support from signed Ubuntu sources"),
        ("", "Check the source digests, Rust fixtures, Lean statements and threshold mutation"),
        ("0.9.4", "Audit Lean axioms, escapes, comparator policy and theorem inventory"),
        ("", REPLAY),
    ],
};

pub const EXTRACTION: Contract = Contract {
    workflow: "Rust five-sample gate extraction",
    file: "extraction.yml",
    job: "Check the extracted PCM16 gate and its mutation in Lean",
    steps: &[
        ("", "Read the extraction pins separately from the core toolchains"),
        ("", "Stage the paired Charon and Aeneas binaries"),
        ("", "Check the compiler used by Charon"),
        ("", "Build the release's Lean backend in the temporary directory"),
        ("", "Replay the source, extraction, equality counterexample and restoration"),
        ("0.9.4", "Replay the extracted theorems across all six Lean Comparator kernels"),
        ("0.9.6", "Replay the publication endpoints and historical forward scan"),
    ],
};

impl Contract {
    pub fn steps_at(&self, revision: &str) -> impl Iterator<Item = &'static str> {
        let release = RELEASES.iter().position(|&(_, sha)| sha == revision);
        self.steps.iter().filter_map(move |&(before, name)| {
            let last_without = RELEASES.iter().position(|&(version, _)| version == before);
            let predates = matches!((release, last_without), (Some(r), Some(w)) if r <= w);
            (!predates).then_some(name)
        })
    }
}
