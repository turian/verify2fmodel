//! Differential sweeps of both boundary profiles against naive references.
//!
//! We state each reference from its documented rule, not from `src/lib.rs`.
//! The publication reference follows `starts` and `bounds` in
//! `formal/lean/PcmBounds.lean`. A window is five consecutive samples of one
//! channel. It qualifies when its magnitude sum exceeds 200 PCM counts. The
//! start is the first qualifying window, its frame is the first 2,048-sample
//! frame on the 1,024-sample grid that contains it, and the end is the last
//! sample of the last qualifying window.
//!
//! The McGill reference follows the `boundary` row of `verification/README.md`
//! and the `mcgill_start` contract. Blocks of up to 2,048 samples begin at
//! multiples of 2,044 and are visited in order while they begin before EOF.
//! Within a block each channel reports its first complete qualifying window.
//! A block of one to four samples reports its start when its whole magnitude
//! sum exceeds 200, the short-input convention. The first block with any
//! report wins and selects the later report. Its frame is the hop that
//! contains it. Without a report the result is the zero sentinel. This
//! reference shares the block-traversal structure of `src/lib.rs`; independent
//! McGill evidence comes from running the original program (see `docs/omnibus.md`).

#![forbid(unsafe_code)]

use pcm_start::{
    LengthMismatch, McGillStart, Start, five_sample_hit, mcgill_start,
    publications_end_from_reversed, publications_start,
};

fn magnitude(x: i16) -> u32 {
    u32::from(x.unsigned_abs())
}

fn sum(samples: &[i16]) -> u32 {
    let mut total = 0;
    for &x in samples {
        total += magnitude(x);
    }
    total
}

/// One channel has a complete qualifying window at `i`.
fn window(channel: &[i16], i: usize) -> bool {
    i + 5 <= channel.len() && sum(&channel[i..i + 5]) > 200
}

fn qualifies(left: &[i16], right: &[i16], i: usize) -> bool {
    window(left, i) || window(right, i)
}

fn publication(left: &[i16], right: &[i16]) -> Option<Start> {
    let sample = (0..left.len()).find(|&i| qualifies(left, right, i))?;
    let frame = (0..).find(|&f: &usize| 1024 * f + 2048 > sample).unwrap();
    Some(Start { sample, frame })
}

fn publication_end(left: &[i16], right: &[i16]) -> Option<usize> {
    (0..left.len())
        .rev()
        .find(|&i| qualifies(left, right, i))
        .map(|i| i + 4)
}

/// One channel's report in the block `[begin, end)`.
fn report(channel: &[i16], begin: usize, end: usize) -> Option<usize> {
    if end - begin < 5 {
        return (sum(&channel[begin..end]) > 200).then_some(begin);
    }
    (begin..end - 4).find(|&i| window(channel, i))
}

fn mcgill(left: &[i16], right: &[i16]) -> McGillStart {
    let n = left.len();
    let mut begin = 0;
    while begin < n {
        let end = n.min(begin + 2048);
        let (left_start, right_start) = (report(left, begin, end), report(right, begin, end));
        // `None` orders below every `Some`, so this is the later report.
        if let Some(sample) = left_start.max(right_start) {
            return McGillStart::Hit {
                start: Start {
                    sample,
                    frame: sample / 1024,
                },
                block_start: begin,
                left_start,
                right_start,
            };
        }
        begin += 2044;
    }
    McGillStart::ZeroSentinel
}

fn exchange(result: McGillStart) -> McGillStart {
    match result {
        McGillStart::Hit {
            start,
            block_start,
            left_start,
            right_start,
        } => McGillStart::Hit {
            start,
            block_start,
            left_start: right_start,
            right_start: left_start,
        },
        McGillStart::ZeroSentinel => McGillStart::ZeroSentinel,
    }
}

/// The nonzero samples of each channel, for failure messages.
fn witness(left: &[i16], right: &[i16]) -> String {
    let nonzero = |channel: &[i16]| -> Vec<(usize, i16)> {
        channel
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, x)| x != 0)
            .collect()
    };
    format!(
        "N={} left={:?} right={:?}",
        left.len(),
        nonzero(left),
        nonzero(right)
    )
}

fn check(left: &[i16], right: &[i16]) {
    let first = publication(left, right);
    let historical = mcgill(left, right);
    assert_eq!(
        publications_start(left, right),
        Ok(first),
        "publication profile differs from the reference, {}",
        witness(left, right)
    );
    assert_eq!(
        mcgill_start(left, right),
        Ok(historical),
        "McGill profile differs from the reference, {}",
        witness(left, right)
    );
    let reversed = |channel: &[i16]| -> Vec<i16> { channel.iter().rev().copied().collect() };
    assert_eq!(
        publications_end_from_reversed(&reversed(left), &reversed(right)),
        Ok(publication_end(left, right)),
        "publication end differs from the reference, {}",
        witness(left, right)
    );
    assert_eq!(
        publications_start(right, left),
        Ok(first),
        "publication profile depends on channel order, {}",
        witness(left, right)
    );
    assert_eq!(
        mcgill_start(right, left),
        Ok(exchange(historical)),
        "McGill profile depends on channel order, {}",
        witness(left, right)
    );
    intended_differences(left, right, first, historical);
}

/// The two references differ only as documented. We restate each difference
/// as a property instead of deriving it from either reference.
fn intended_differences(
    left: &[i16],
    right: &[i16],
    first: Option<Start>,
    historical: McGillStart,
) {
    if left.len() < 5 {
        // No complete window exists. McGill tests each channel's whole prefix.
        assert_eq!(first, None);
        let loud = |channel: &[i16]| (sum(channel) > 200).then_some(0);
        let expected = if loud(left).or(loud(right)).is_some() {
            McGillStart::Hit {
                start: Start {
                    sample: 0,
                    frame: 0,
                },
                block_start: 0,
                left_start: loud(left),
                right_start: loud(right),
            }
        } else {
            McGillStart::ZeroSentinel
        };
        assert_eq!(historical, expected, "short input, {}", witness(left, right));
        return;
    }
    match (first, historical) {
        (None, McGillStart::ZeroSentinel) => {}
        (
            Some(first),
            McGillStart::Hit {
                start,
                block_start,
                left_start,
                right_start,
            },
        ) => {
            // The earliest window fixes the block. McGill keeps the later
            // channel report in that block, never a report from a later block.
            let earlier = match (left_start, right_start) {
                (Some(l), Some(r)) => l.min(r),
                (Some(i), None) | (None, Some(i)) => i,
                (None, None) => panic!("hit without a channel report"),
            };
            let context = || witness(left, right);
            assert_eq!(block_start, first.sample / 2044 * 2044, "block, {}", context());
            assert_eq!(earlier, first.sample, "earlier report, {}", context());
            assert!(
                first.sample <= start.sample && start.sample < block_start + 2044,
                "later report outside the block, {}",
                context()
            );
            // Publication frames include the preceding hop. McGill aligns down.
            let hop = first.sample / 1024;
            assert_eq!(first.frame, hop.saturating_sub(1), "{}", context());
            assert_eq!(start.frame, start.sample / 1024, "{}", context());
        }
        (first, historical) => panic!(
            "profiles disagree on activity: {first:?} {historical:?}, {}",
            witness(left, right)
        ),
    }
}

/// Only the window that starts at `onset` holds both samples, 100 + 101 = 201.
fn impulse_pair(channel: &mut [i16], onset: usize) {
    channel[onset] = 100;
    channel[onset + 4] = -101;
}

/// Window starts within six samples of each block start 2,044·k and block end
/// 2,048 + 2,044·k, for k ≤ 2 (and the start of the fourth block).
fn clusters() -> Vec<Vec<usize>> {
    [[0_usize, 0], [2044, 2048], [4088, 4092], [6132, 6136]]
        .iter()
        .map(|&[first, last]| (first.saturating_sub(6)..=last + 6).collect())
        .collect()
}

struct SplitMix(u64);

impl SplitMix {
    fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.draw() % n as u64) as usize
    }
}

/// Every two-channel input of length `n` over the two alphabets.
fn exhaustive(n: usize, left_alphabet: &[i16], right_alphabet: &[i16]) -> usize {
    let mut digits = vec![0_usize; 2 * n];
    let (mut left, mut right) = (vec![0_i16; n], vec![0_i16; n]);
    let mut count = 0;
    loop {
        for i in 0..n {
            left[i] = left_alphabet[digits[i]];
            right[i] = right_alphabet[digits[n + i]];
        }
        check(&left, &right);
        count += 1;
        let mut k = 0;
        loop {
            if k == 2 * n {
                return count;
            }
            let base = if k < n {
                left_alphabet.len()
            } else {
                right_alphabet.len()
            };
            digits[k] += 1;
            if digits[k] < base {
                break;
            }
            digits[k] = 0;
            k += 1;
        }
    }
}

#[test]
fn every_complete_window_lies_in_exactly_one_block() {
    // The 4-sample overlap between blocks is what lets a 2,044 stride see
    // every window, including those that straddle a block end.
    for n in 0..=2 * 2044 + 2048 + 8 {
        let mut owners = vec![0_u8; n];
        let mut begin = 0;
        while begin < n {
            let end = n.min(begin + 2048);
            if end - begin < 5 && begin > 0 {
                // A short tail lies inside the previous block's last window.
                assert!(end - (begin - 2044) >= 5 && end - 5 <= begin, "N={n}");
            }
            for owner in &mut owners[begin..end.saturating_sub(4).max(begin)] {
                *owner += 1;
            }
            begin += 2044;
        }
        for (i, &count) in owners.iter().enumerate() {
            assert_eq!(count, u8::from(i + 5 <= n), "N={n} window start {i}");
        }
    }

    // Drive both scanners across every complete window of blocks 0 and 1 and
    // the handoff into block 2, checking that each isolated window is claimed
    // by its unique block `⌊i / 2044⌋ · 2044`.
    let n = 2044 + 2048 + 5;
    let mut left = vec![0_i16; n];
    let silent = vec![0_i16; n];
    for i in 0..=n - 5 {
        impulse_pair(&mut left, i);
        let expected_block = i / 2044 * 2044;
        assert_eq!(
            publications_start(&left, &silent),
            Ok(Some(Start {
                sample: i,
                frame: (i / 1024).saturating_sub(1),
            })),
            "publication start at {i}"
        );
        assert_eq!(
            mcgill_start(&left, &silent),
            Ok(McGillStart::Hit {
                start: Start {
                    sample: i,
                    frame: i / 1024,
                },
                block_start: expected_block,
                left_start: Some(i),
                right_start: None,
            }),
            "McGill block owner at {i}"
        );
        left[i] = 0;
        left[i + 4] = 0;
    }

    // At each block boundary, the previous block contains `b - 1`, excludes `b`,
    // and already covers any 1..4-sample tail after `b`.
    for b in [2044_usize, 4088, 6132] {
        let len = b + 5;
        let (mut left, mut right) = (vec![0_i16; len], vec![0_i16; len]);
        impulse_pair(&mut left, b - 2044);
        impulse_pair(&mut right, b - 1);
        assert_eq!(
            mcgill_start(&left, &right),
            Ok(McGillStart::Hit {
                start: Start {
                    sample: b - 1,
                    frame: (b - 1) / 1024,
                },
                block_start: b - 2044,
                left_start: Some(b - 2044),
                right_start: Some(b - 1),
            }),
            "last window of block ending before {b}"
        );
        right[b - 1] = 0;
        right[b + 3] = 0;
        impulse_pair(&mut right, b);
        assert_eq!(
            mcgill_start(&left, &right),
            Ok(McGillStart::Hit {
                start: Start {
                    sample: b - 2044,
                    frame: (b - 2044) / 1024,
                },
                block_start: b - 2044,
                left_start: Some(b - 2044),
                right_start: None,
            }),
            "first window of block {b} must not lie in the previous block"
        );
        for tail in 1..5 {
            let tail_len = b + tail;
            let mut loud = vec![0_i16; tail_len];
            loud[tail_len - 1] = 201;
            let quiet = vec![0_i16; tail_len];
            assert_eq!(
                mcgill_start(&loud, &quiet),
                Ok(McGillStart::Hit {
                    start: Start {
                        sample: tail_len - 5,
                        frame: (tail_len - 5) / 1024,
                    },
                    block_start: b - 2044,
                    left_start: Some(tail_len - 5),
                    right_start: None,
                }),
                "short tail length {tail_len}"
            );
        }
    }
}

#[test]
fn onsets_near_block_edges() {
    let clusters = clusters();
    let silent = vec![0_i16; 6160];
    for &onset in clusters.concat().iter() {
        for n in [onset + 5, onset + 9, 6160] {
            let mut loud = vec![0_i16; n];
            impulse_pair(&mut loud, onset);
            check(&loud, &silent[..n]);
            check(&silent[..n], &loud);
        }
    }
    // Different onsets in the two channels, within one cluster or reaching the next.
    for (k, cluster) in clusters.iter().enumerate() {
        let mut partners = cluster.clone();
        if let Some(next) = clusters.get(k + 1) {
            partners.extend([next[0], next[next.len() - 1]]);
        }
        for &a in cluster {
            for &b in &partners {
                let n = a.max(b) + 9;
                let (mut left, mut right) = (vec![0_i16; n], vec![0_i16; n]);
                impulse_pair(&mut left, a);
                impulse_pair(&mut right, b);
                check(&left, &right);
            }
        }
    }
}

#[test]
fn lengths_near_block_ends() {
    const LOUDNESS: [i16; 7] = [0, 40, -41, 100, -101, 201, i16::MIN];
    let mut rng = SplitMix(0x2f_2044);
    for n in (0..=5).chain(2044..=2053).chain(4088..=4100) {
        let silent = vec![0_i16; n];
        let mut cases = vec![
            [silent.clone(), silent.clone()],
            [vec![41_i16; n], silent.clone()],
            [vec![40_i16; n], vec![-40_i16; n]],
        ];
        if n > 0 {
            let mut last = silent.clone();
            last[n - 1] = 201;
            let mut first = silent.clone();
            first[0] = i16::MIN;
            cases.push([last.clone(), silent.clone()]);
            cases.push([first, last]);
            for _ in 0..24 {
                let mut pair = [silent.clone(), silent.clone()];
                for channel in &mut pair {
                    for _ in 0..rng.below(4) {
                        let i = if rng.below(2) == 0 {
                            rng.below(n)
                        } else {
                            n - 1 - rng.below(n.min(12))
                        };
                        channel[i] = LOUDNESS[rng.below(LOUDNESS.len())];
                    }
                }
                cases.push(pair);
            }
        }
        if n >= 6 {
            let (mut a, mut b) = (silent.clone(), silent.clone());
            impulse_pair(&mut a, n - 5);
            impulse_pair(&mut b, n - 6);
            cases.push([a.clone(), silent.clone()]);
            cases.push([a, b]);
        }
        for [left, right] in &cases {
            check(left, right);
        }
    }
}

#[test]
fn exhaustive_short_inputs() {
    // Prefix sums of 200 and 201, the signed minimum and both signs.
    let short = [0, 100, -101, 201, i16::MIN];
    let complete = [0, 100, -101];
    let sparse = [0, -101];
    let mut total = 0;
    for n in 0..=4 {
        total += exhaustive(n, &short, &short);
    }
    total += exhaustive(5, &complete, &complete);
    total += exhaustive(6, &complete, &sparse);
    total += exhaustive(7, &sparse, &sparse);
    assert_eq!(
        total,
        1 + 25 + 625 + 15_625 + 390_625 + 59_049 + 729 * 64 + 16_384
    );
}

#[test]
fn threshold_table_on_both_profiles() {
    assert!(five_sample_hit(i16::MIN, i16::MIN, i16::MIN, i16::MIN, i16::MIN));
    let both = |left: &[i16], right: &[i16]| {
        let historical = match mcgill_start(left, right) {
            Ok(McGillStart::Hit { start, .. }) => Some(start.sample),
            Ok(McGillStart::ZeroSentinel) => None,
            Err(LengthMismatch) => panic!("length mismatch"),
        };
        let first = publications_start(left, right).unwrap().map(|s| s.sample);
        check(left, right);
        (first, historical)
    };
    for (samples, total) in [
        ([40, -40, 40, -40, 39], 199),
        ([-40, 40, -40, 40, -40], 200),
        ([40, -40, 40, -40, -41], 201),
    ] {
        assert_eq!(sum(&samples), total);
        // The first window, the last start in block 0, the first in block 1
        // and the last window that block 1 still contains.
        for onset in [0, 2043, 2044, 4087] {
            let mut loud = vec![0_i16; onset + 5];
            loud[onset..].copy_from_slice(&samples);
            let silent = vec![0_i16; onset + 5];
            let hit = (total > 200).then_some(onset);
            assert_eq!(both(&loud, &silent), (hit, hit), "sum {total} at {onset}");
            assert_eq!(both(&silent, &loud), (hit, hit), "sum {total} at {onset}");
        }
    }
    // Five signed minima sum to 163,840. A single `i16::MIN` (magnitude 32,768)
    // already exceeds 200, so the first window reaching index 2049 starts at 2045.
    assert_eq!(both(&[i16::MIN; 5], &[0; 5]), (Some(0), Some(0)));
    let mut late = vec![0_i16; 2054];
    late[2049..].fill(i16::MIN);
    assert_eq!(both(&late, &vec![0_i16; 2054]), (Some(2045), Some(2045)));
    // Fewer than five samples: no complete window, but McGill tests each
    // channel's whole prefix without pooling the two channels.
    let short: [(&[i16], &[i16], Option<usize>); 6] = [
        (&[i16::MIN; 4], &[0; 4], Some(0)),
        (&[50, 50, 50, 50], &[0; 4], None),
        (&[50, 50, 50, -51], &[0; 4], Some(0)),
        (&[100, 100], &[-100, 100], None),
        (&[0, 0], &[100, -101], Some(0)),
        (&[200], &[200], None),
    ];
    for (left, right, expected) in short {
        assert_eq!(both(left, right), (None, expected), "{left:?} {right:?}");
    }
}

#[test]
fn mismatched_and_minimal_lengths() {
    // Each scanner compares lengths before it indexes the right channel. The
    // cursors stay at least five samples before the end of a block, so the
    // `usize` subtractions in the scanners cannot wrap.
    let loud = [i16::MIN; 6];
    for (a, b) in [(0, 1), (1, 0), (4, 5), (5, 4), (5, 6), (6, 5)] {
        let (left, right) = (&loud[..a], &loud[..b]);
        assert_eq!(publications_start(left, right), Err(LengthMismatch));
        assert_eq!(publications_end_from_reversed(left, right), Err(LengthMismatch));
        assert_eq!(mcgill_start(left, right), Err(LengthMismatch));
    }
    // The reflected end at both extremes of a five-sample input.
    let silent = [0; 5];
    assert_eq!(publications_end_from_reversed(&[201, 0, 0, 0, 0], &silent), Ok(Some(4)));
    assert_eq!(publications_end_from_reversed(&silent, &[0, 0, 0, 0, 201]), Ok(Some(4)));
    assert_eq!(publications_end_from_reversed(&silent, &silent), Ok(None));
    for n in 0..5 {
        assert_eq!(publications_end_from_reversed(&loud[..n], &loud[..n]), Ok(None));
    }
}
