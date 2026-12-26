//! Differential checks of the production ODAQ receipt and clipped-score readers.
//! We restate their rules here. The pins they compare against stay shared, as do
//! the reader's `sha256_hex` and the `serde_json` parser.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[path = "../../../adapters/odaq/candidate.rs"]
mod candidate;
#[path = "../../../adapters/odaq/checks.rs"]
mod checks;
#[path = "../../../verification/fixtures.rs"]
mod fixtures;
#[path = "../../../adapters/odaq/output.rs"]
#[allow(dead_code)]
mod output;
#[path = "../../../adapters/odaq/receipt.rs"]
mod receipt;
#[path = "../../../adapters/odaq/source.rs"]
mod source;

mod receipt_rule;
mod score_rule;

use arbitrary::Unstructured;

/// One libFuzzer case for each reader. A disagreement panics.
pub fn receipt_case(data: &[u8]) {
    let case = receipt_rule::case(&mut Unstructured::new(data));
    let observed = case.observe();
    assert_eq!(
        observed,
        case.expected(None),
        "receipt reader disagrees: {case:?}"
    );
}

pub fn score_case(data: &[u8]) {
    let case = score_rule::case(&mut Unstructured::new(data));
    let observed = case.observe();
    assert_eq!(
        observed,
        case.expected(None),
        "score reader disagrees: {case:?}"
    );
}

/// Fixed pseudo-random inputs, so a run is repeatable without libFuzzer.
fn inputs(count: u64, length: usize) -> impl Iterator<Item = Vec<u8>> {
    let mut state = 0x2f2f_2f2f_2f2f_2f2f_u64;
    (0..count).map(move |_| {
        let size = length / 8;
        (0..size)
            .flat_map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()
            })
            .collect()
    })
}

/// Require agreement with each rule, both verdicts, and a visible disagreement
/// for every planted wrong rule on the same inputs.
pub fn controls() {
    receipt_rule::archived_receipts_get_the_expected_verdict();
    receipt_rule::editing_the_largest_integer_does_not_overflow();
    let cases: Vec<_> = inputs(20_000, 512)
        .map(|data| receipt_rule::case(&mut Unstructured::new(&data)))
        .map(|case| (case.observe(), case))
        .collect();
    report("receipt", &cases, receipt_rule::PLANTED, |case, planted| {
        case.expected(planted)
    });
    let cases: Vec<_> = inputs(100_000, 64)
        .map(|data| score_rule::case(&mut Unstructured::new(&data)))
        .map(|case| (case.observe(), case))
        .collect();
    report("score", &cases, score_rule::PLANTED, |case, planted| {
        case.expected(planted)
    });
}

fn report<C: std::fmt::Debug, P: Copy + std::fmt::Debug>(
    name: &str,
    cases: &[(bool, C)],
    planted: &[P],
    expected: impl Fn(&C, Option<P>) -> bool,
) {
    for (observed, case) in cases {
        assert_eq!(
            *observed,
            expected(case, None),
            "{name} reader disagrees: {case:?}"
        );
    }
    let accepted = cases.iter().filter(|(observed, _)| *observed).count();
    assert!(
        accepted > 0 && accepted < cases.len(),
        "{name}: one verdict only"
    );
    println!("{name}: {} cases agree, {accepted} accepted", cases.len());
    for &wrong in planted {
        let caught = cases
            .iter()
            .filter(|(observed, case)| *observed != expected(case, Some(wrong)))
            .count();
        assert!(caught > 0, "{name}: planted rule {wrong:?} was not caught");
        println!("{name}: planted rule {wrong:?} disagrees on {caught} cases");
    }
}
