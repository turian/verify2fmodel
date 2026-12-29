//! Compare the actual discrete decision to an independently ordered oracle.
#![forbid(unsafe_code)]
// The readers name the verifier crate. We give them the same calibration and hex sources.
#[cfg(feature = "readers")]
extern crate self as verify2fmodel;
#[cfg(feature = "readers")]
#[path = "../../src/calibration.rs"]
mod calibration;
#[cfg(feature = "readers")]
pub use calibration::april_2020_raw;
#[cfg(feature = "readers")]
#[path = "../../src/hex.rs"]
pub mod hex;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../adapters/margins/check.rs"]
mod margins;
#[allow(dead_code)]
#[path = "../../formal/rust/src/lib.rs"]
mod model;
#[cfg(feature = "readers")]
#[allow(dead_code)]
pub mod readers;

fn magnitude(samples: &[i16]) -> u64 {
    samples.iter().map(|&x| u64::from(x.unsigned_abs())).sum()
}

/// Every complete window starts in exactly one 2044-sample block. Find each
/// channel's first window in the whole file, then discard a later block's hit,
/// instead of scanning block by block as the model does.
pub fn check_mcgill(left: &[i16], right: &[i16]) {
    let found = [left, right].map(|channel| {
        if channel.len() < 5 {
            return (magnitude(channel) > 200).then_some(0);
        }
        channel.windows(5).position(|w| magnitude(w) > 200)
    });
    let expected = match found.into_iter().flatten().min() {
        None => model::McGillStart::ZeroSentinel,
        Some(first) => {
            let block = first / 2044;
            let [left_start, right_start] = found.map(|hit| hit.filter(|k| k / 2044 == block));
            let sample = left_start.max(right_start).unwrap();
            model::McGillStart::Hit {
                start: model::Start {
                    sample,
                    frame: sample / 1024,
                },
                block_start: block * 2044,
                left_start,
                right_start,
            }
        }
    };
    assert_eq!(model::mcgill_start(left, right), Ok(expected));
}

pub fn check(input: [i16; 5], offset: u16) {
    let sum: u64 = input.iter().map(|&x| u64::from(x.unsigned_abs())).sum();
    let [a, b, c, d, e] = input;
    assert_eq!(model::five_sample_hit(a, b, c, d, e), sum > 200);
    // Include both sides of the 2048-sample frame boundary.
    let mut channel = vec![0; usize::from(offset % 4098)];
    channel.extend(input);
    let other = vec![0; channel.len()];
    let starts = channel.windows(5).enumerate().filter_map(|(k, window)| {
        (window
            .iter()
            .map(|&x| u64::from(x.unsigned_abs()))
            .sum::<u64>()
            > 200)
            .then_some(k)
    });
    let first = starts.clone().next();
    let end = starts.last().map(|k| k + 4);
    for (l, r) in [(&channel, &other), (&other, &channel)] {
        let hit = model::publications_start(l, r).unwrap();
        assert_eq!(
            hit.map(|h| (h.sample, h.frame)),
            first.map(|k| (k, (k / 1024).saturating_sub(1)))
        );
    }
    channel.reverse();
    for (l, r) in [(&channel, &other), (&other, &channel)] {
        assert_eq!(model::publications_end_from_reversed(l, r).unwrap(), end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::array::uniform5;
    use proptest::prelude::*;

    #[test]
    fn distinguishes_an_inclusive_threshold() {
        check([-40; 5], 2044);
        let inclusive = [-40_i16; 5].iter().map(|x| x.unsigned_abs()).sum::<u16>() >= 200;
        assert_ne!(model::five_sample_hit(-40, -40, -40, -40, -40), inclusive);
        check([0, 0, 0, 0, 201], 2048);
        check([i16::MIN; 5], 4096);
    }

    #[test]
    fn last_window_of_a_block_wins_but_the_next_block_does_not() {
        let mut left = [0; 2049];
        left[2043] = 201; // First window starts at 2039.
        for (loud, sample) in [(2047_usize, 2043), (2048, 2039)] {
            let mut right = [0; 2049];
            right[loud] = i16::MIN;
            check_mcgill(&left, &right);
            // Taking the later channel start without the block limit would return 2044.
            let start = model::mcgill_start(&left, &right).unwrap().source_start();
            assert_eq!(start.sample, sample);
        }
        check_mcgill(&[], &[]);
        check_mcgill(&[201], &[0]);
        check_mcgill(&[-40; 5], &[40; 5]);
    }

    proptest! {
        #[test]
        fn mcgill_boundaries(
            length in prop_oneof![0usize..8, 2040usize..2060, 4084usize..4104, 0usize..6200],
            bursts in proptest::collection::vec((
                any::<bool>(),
                prop_oneof![0usize..8, 2036usize..2056, 4080usize..4100, 0usize..6200],
                prop_oneof![
                    any::<[i16; 5]>(),
                    uniform5(-48i16..=48),
                    Just([-40; 5]),
                    Just([i16::MIN, 0, 0, 0, 0]),
                ],
            ), 0..4),
        ) {
            let mut channels = [vec![0i16; length], vec![0i16; length]];
            for (right, start, burst) in bursts {
                for (slot, x) in channels[usize::from(right)].iter_mut().skip(start).zip(burst) {
                    *slot = x;
                }
            }
            check_mcgill(&channels[0], &channels[1]);
        }

        #[test]
        fn probability_words_have_one_spelling(
            bits in prop_oneof![
                any::<u64>(),
                0u64..4, // Zero and the smallest subnormal values.
                0x3fe0_0000_0000_0000_u64 - 4..0x3fe0_0000_0000_0004,
                0x3ff0_0000_0000_0000_u64 - 4..0x3ff0_0000_0000_0004,
                0x7ff0_0000_0000_0000_u64 - 4..0x7ff0_0000_0000_0004,
                0x8000_0000_0000_0000_u64..0x8000_0000_0000_0004,
            ],
            edit in 0u8..6,
            at in 0usize..16,
            c in prop_oneof![Just('+'), Just('-'), Just('A'), Just(' '), Just('\r'), any::<char>()],
        ) {
            let mut word = format!("{bits:016x}");
            match edit {
                0 => word.insert(at, c),
                1 => { word.remove(at); }
                2 => word.replace_range(at..=at, &c.to_string()),
                3 => word.make_ascii_uppercase(),
                _ => {}
            }
            // Nonnegative binary64 words sort as integers, so 1.0 is the largest probability.
            let expected = u64::from_str_radix(&word, 16)
                .ok()
                .filter(|b| *b <= 1.0_f64.to_bits() && format!("{b:016x}") == word);
            prop_assert_eq!(margins::probability(&word).ok().map(f64::to_bits), expected);
        }

        #[test]
        fn pcm(samples in prop_oneof![any::<[i16; 5]>(), uniform5(-48i16..=48)], offset in any::<u16>()) {
            check(samples, offset);
        }
    }
}
