//! Kani runs the boundary scanner on every PCM16 stereo input up to `N` samples
//! and compares it with a second reading of the rules. Kani also reports
//! panics, out-of-bounds reads and arithmetic overflow on these inputs.
//!
//! `N` samples fit in the first 2,048-sample block, so block traversal is outside
//! this check. `make kani` runs it; see `scripts/kani_gate.rs`.
#![allow(dead_code)]

#[path = "../rust/src/lib.rs"]
mod model;
#[path = "../../verification/observe.rs"]
mod observe;

use model::{McGillStart, Start};

const N: usize = 8;

/// The second reading: a window qualifies when its magnitudes total over 200.
fn loud(samples: &[i16]) -> bool {
    samples.iter().map(|&x| u32::from(x.unsigned_abs())).sum::<u32>() > 200
}

/// Start of the first complete window of one channel.
fn first(channel: &[i16]) -> Option<usize> {
    (0..channel.len().saturating_sub(4)).find(|&i| loud(&channel[i..i + 5]))
}

/// Inclusive end of the last complete window of one channel.
fn last(channel: &[i16]) -> Option<usize> {
    (0..channel.len().saturating_sub(4)).rfind(|&i| loud(&channel[i..i + 5])).map(|i| i + 4)
}

/// McGill's forward report for one channel of a file that fits in one block.
/// Below five samples it sums the whole channel.
fn report(channel: &[i16]) -> Option<usize> {
    if channel.len() < 5 {
        loud(channel).then_some(0)
    } else {
        first(channel)
    }
}

/// Two channels of one common length up to `N`, with arbitrary samples.
fn input() -> ([i16; N], [i16; N], usize) {
    let n: usize = kani::any();
    kani::assume(n <= N);
    (kani::any(), kani::any(), n)
}

#[kani::proof]
#[kani::unwind(10)]
fn publication_start() {
    let (left, right, n) = input();
    let (left, right) = (&left[..n], &right[..n]);
    let expected = first(left).into_iter().chain(first(right)).min();
    // Every start in these inputs lies in the first hop, so the frame is zero.
    assert_eq!(
        model::publications_start(left, right),
        Ok(expected.map(|sample| Start { sample, frame: 0 })),
        "publication start differs"
    );
    kani::cover!(n == N && expected == Some(N - 5));
    kani::cover!(n == N && expected.is_none());
}

#[kani::proof]
#[kani::unwind(10)]
fn publication_end() {
    let (mut left, mut right, n) = input();
    let (left, right) = (&mut left[..n], &mut right[..n]);
    let expected = last(left).into_iter().chain(last(right)).max();
    left.reverse();
    right.reverse();
    assert_eq!(
        model::publications_end_from_reversed(left, right),
        Ok(expected),
        "publication end differs"
    );
    kani::cover!(n == N && expected == Some(N - 1));
    kani::cover!(n == 5 && expected == Some(4));
}

#[kani::proof]
#[kani::unwind(10)]
fn historical_start() {
    let (left, right, n) = input();
    let (left, right) = (&left[..n], &right[..n]);
    let (left_start, right_start) = (report(left), report(right));
    // `None` orders below every `Some`, so this is the later report.
    let expected = match left_start.max(right_start) {
        Some(sample) => McGillStart::Hit {
            start: Start { sample, frame: 0 },
            block_start: 0,
            left_start,
            right_start,
        },
        None => McGillStart::ZeroSentinel,
    };
    assert_eq!(model::mcgill_start(left, right), Ok(expected), "historical start differs");
    kani::cover!(n == 4 && left_start == Some(0));
    kani::cover!(left_start == Some(0) && right_start == Some(N - 5));
}

/// The historical end and frame list as `verification/observe.rs` composes them.
/// McGill searches backward and keeps the latest end in the block, `[0, 0]`
/// without one. A file this short holds no whole frame.
#[kani::proof]
#[kani::unwind(10)]
fn historical_boundary() {
    let (mut left, mut right, n) = input();
    kani::assume(n >= 5);
    let (left, right) = (&mut left[..n], &mut right[..n]);
    let start = report(left).max(report(right)).unwrap_or(0);
    let end = last(left).into_iter().chain(last(right)).max().unwrap_or(0);
    let (got_start, got_end, frames) = observe::historical_boundary(left, right);
    assert_eq!(got_start, start, "historical start differs");
    assert_eq!(got_end, end, "historical end differs");
    assert!(frames.is_empty(), "frame list differs");
    kani::cover!(start == 0 && end == N - 1);
}

/// Every sample range: frame `k` is retained exactly when it is not before the
/// start's hop and `1024 k + 1023`, the last sample of its first hop, is not
/// after the inclusive end. `end` indexes a sample, so it is below `usize::MAX`.
#[kani::proof]
fn retained_frames() {
    let start: usize = kani::any();
    let end: usize = kani::any();
    let k: usize = kani::any();
    kani::assume(end < usize::MAX);
    let expected = k >= start / 1024
        && k.checked_mul(1024)
            .and_then(|sample| sample.checked_add(1023))
            .is_some_and(|sample| sample <= end);
    assert_eq!(
        observe::retained_frames(start, end).contains(&k),
        expected,
        "frame list differs"
    );
    kani::cover!(expected && k > 0);
    kani::cover!(!expected && k == start / 1024);
}

#[kani::proof]
#[kani::unwind(10)]
fn mismatched_lengths() {
    let left: [i16; N] = kani::any();
    let right: [i16; N] = kani::any();
    let a: usize = kani::any();
    let b: usize = kani::any();
    kani::assume(a <= N && b <= N && a != b);
    let (left, right) = (&left[..a], &right[..b]);
    assert_eq!(model::publications_start(left, right), Err(model::LengthMismatch));
    assert_eq!(model::publications_end_from_reversed(left, right), Err(model::LengthMismatch));
    assert_eq!(model::mcgill_start(left, right), Err(model::LengthMismatch));
    kani::cover!(a == 0 && b == N);
}
