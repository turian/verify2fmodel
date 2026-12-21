//! We check a native model of the McGill v1r0 Basic backward search on decoded
//! PCM16. The pinned library supplies the magnitude and historical forward rule.
//! The backward loop here is outside the extracted five-sample gate proof.

#![forbid(unsafe_code)]

use pcm_start::{
    LengthMismatch, mcgill_start, pcm_magnitude, publications_end_from_reversed,
};

/// Last inclusive hit within a nonempty block, in block-local coordinates.
fn channel_end(block: &[i16]) -> Option<usize> {
    let width = block.len().min(5);
    block
        .windows(width)
        .rposition(|w| w.iter().copied().map(pcm_magnitude).sum::<i32>() > 200)
        .map(|start| start + width - 1)
}

/// Both channels start at sample zero and arrive in original time order.
/// Return the zero-based inclusive upper sample, keeping silence distinct
/// from a true hit at zero. A file of 1–4 samples uses its whole length.
fn mcgill_end(left: &[i16], right: &[i16]) -> Result<Option<usize>, LengthMismatch> {
    if left.len() != right.len() {
        return Err(LengthMismatch);
    }
    let mut limit = left.len();
    while limit > 0 {
        let begin = limit - limit.min(2048);
        let left_end = channel_end(&left[begin..limit]);
        let right_end = channel_end(&right[begin..limit]);
        if let Some(local) = left_end.max(right_end) {
            let upper = begin + local;
            return Ok(Some(upper));
        }
        // A full block owns 2044 ends. In a file of length ≥ 5, a residual
        // prefix of 1–4 samples lies in the already tested window [0, 5).
        // Its nonnegative magnitude sum cannot exceed that window's sum.
        if limit <= 2044 {
            break;
        }
        limit -= 2044;
    }
    Ok(None)
}

/// We enumerate *all* complete ends in file order with independent arithmetic.
fn greatest_complete_end(left: &[i16], right: &[i16]) -> Option<usize> {
    assert_eq!(left.len(), right.len());
    assert!(left.len() >= 5);
    (4..left.len())
        .filter(|&end| {
            [left, right].into_iter().any(|channel| {
                (end - 4..=end)
                    .map(|i| u32::from(channel[i].unsigned_abs()))
                    .sum::<u32>()
                    > 200
            })
        })
        .max()
}

#[test]
fn nine_sample_reverse_endpoint() {
    // McGill helper observation "prefix-9" from turian/torch2fmodel,
    // caae23d0e2046f1e86032c62e6b5f87d99bfbe46, experiments/first-slice/results/
    // blacksmith-49215899305.json. We replay the PCM values in
    // experiments/frame-pilot/block_law.py without decoding a WAV here.
    // Original WAV SHA-256 7a99a7a4789e875040b00791955655284b2039a13251b27d77acefbf807323b5.
    let mut left = [0; 9];
    let mut right = [0; 9];
    left[0] = 400;
    right[8] = 400;
    let low = mcgill_start(&left, &right).unwrap().source_start().sample;
    assert_eq!(low, 4);
    check(&left, &right, Some(8));
    let high = mcgill_end(&left, &right);
    assert_eq!(high, Ok(Some(8)), "prefix-9 inclusive upper endpoint");
    assert_eq!(mcgill_end(&right, &left), high, "swap the two channels");

    // Reflecting the later *reversed* channel start selects the earlier
    // original-time end. Both intervals produce empty half-open frame ranges.
    left.reverse();
    right.reverse();
    let reversed_low = mcgill_start(&left, &right).unwrap().source_start().sample;
    let reflected = left.len() - 1 - reversed_low;
    assert_eq!((low, reflected), (4, 4));
    for upper in [high.unwrap().unwrap(), reflected] {
        assert!((low / 1024..(upper + 1) / 1024).is_empty());
    }
}

#[test]
fn short_and_mismatched_inputs() {
    assert_eq!(mcgill_end(&[201], &[]), Err(LengthMismatch));
    assert_eq!(mcgill_end(&[], &[201]), Err(LengthMismatch));
    assert_eq!(mcgill_end(&[], &[]), Ok(None));
    assert_eq!(mcgill_end(&[0], &[0]), Ok(None));
    assert_eq!(mcgill_end(&[32767], &[0]), Ok(Some(0)));
    assert_eq!(mcgill_end(&[0; 2], &[201, 0]), Ok(Some(1)));
    assert_eq!(mcgill_end(&[100, -1, 100], &[0; 3]), Ok(Some(2)));
    assert_eq!(mcgill_end(&[50; 4], &[50; 4]), Ok(None));
    assert_eq!(mcgill_end(&[0; 4], &[50, 50, 50, -51]), Ok(Some(3)));
}

fn rev(samples: &[i16]) -> Vec<i16> {
    samples.iter().copied().rev().collect()
}

#[track_caller]
fn check(left: &[i16], right: &[i16], expected: Option<usize>) {
    let n = left.len();
    assert_eq!(greatest_complete_end(left, right), expected, "whole file, N={n}");
    assert_eq!(mcgill_end(left, right), Ok(expected), "backward blocks, N={n}");
    assert_eq!(mcgill_end(right, left), Ok(expected), "backward blocks swap, N={n}");
    let rev_left = rev(left);
    let rev_right = rev(right);
    assert_eq!(
        publications_end_from_reversed(&rev_left, &rev_right),
        Ok(expected),
        "publications_end_from_reversed, N={n}"
    );
    assert_eq!(
        publications_end_from_reversed(&rev_right, &rev_left),
        Ok(expected),
        "publications_end_from_reversed channel swap, N={n}"
    );
}

#[test]
fn complete_window_endpoints() {
    check(&[0; 5], &[0; 5], None);
    check(&[40; 5], &[-40; 5], None);
    check(&[101, 0, 0, 0, 0], &[0, 0, 0, 0, -100], None);
    check(&[0; 6], &[0, 40, -40, 40, -40, 41], Some(5));
    check(&[i16::MIN, 0, 0, 0, 0, 0], &[0; 6], Some(4));
    // Only the last cursor visited by the backward scan qualifies.
    check(&[i16::MIN, 0, 0, 0, 0, 0, 0, 0, 0], &[0; 9], Some(4));

    // Only the window containing both impulses qualifies. Its end moves
    // from the second backward block to the first at sample 2048.
    for end in [2047, 2048] {
        let mut left = [0; 4092];
        left[end - 4] = 100;
        left[end] = -101;
        check(&left, &[0; 4092], Some(end));
    }
    for n in 2045..=2048 {
        let mut left = [0; 2048];
        left[0] = 200;
        check(&left[..n], &[0; 2048][..n], None);
        left[0] = 201;
        check(&left[..n], &[0; 2048][..n], Some(4));
    }

    // Same revision, experiments/frame-pilot/reference.jsonl, pilot-01.
    // Original WAV SHA-256 9edd317fbcb0670ebc0416ff5b857b404750316245ca041b9e055ec7c5ef3503.
    let mut right = [0; 6149];
    right[2044] = i16::MIN;
    right[4099] = 201;
    check(&[0; 6149], &right, Some(4103));
}

#[test]
fn publications_end_from_reversed_short_and_mismatched() {
    for (left, right) in [
        (&[201][..], &[][..]),
        (&[], &[201]),
        (&[0; 5], &[0; 6]),
        (&[0; 6], &[0; 5]),
    ] {
        assert_eq!(
            publications_end_from_reversed(left, right),
            Err(LengthMismatch)
        );
    }

    // Empty input agrees on None.
    assert_eq!(publications_end_from_reversed(&[], &[]), Ok(None));
    assert_eq!(mcgill_end(&[], &[]), Ok(None));

    // For N in 1..=4, no complete five-sample window exists: publications_end_from_reversed
    // always returns Ok(None), whereas mcgill_end sums the available prefix and returns
    // Ok(Some(N - 1)) when the prefix sum exceeds 200.
    for n in 1..=4 {
        let zeros = vec![0_i16; n];
        let at_threshold = vec![50_i16; n];
        assert_eq!(mcgill_end(&zeros, &zeros), Ok(None));
        assert_eq!(publications_end_from_reversed(&zeros, &zeros), Ok(None));
        assert_eq!(mcgill_end(&at_threshold, &at_threshold), Ok(None));
        assert_eq!(
            publications_end_from_reversed(&at_threshold, &at_threshold),
            Ok(None)
        );

        for pos in 0..n {
            for sample in [201_i16, -201, i16::MIN] {
                let mut active = vec![0_i16; n];
                active[pos] = sample;
                let rev_active = rev(&active);
                assert_eq!(mcgill_end(&active, &zeros), Ok(Some(n - 1)));
                assert_eq!(mcgill_end(&zeros, &active), Ok(Some(n - 1)));
                assert_eq!(publications_end_from_reversed(&rev_active, &zeros), Ok(None));
                assert_eq!(publications_end_from_reversed(&zeros, &rev_active), Ok(None));
            }
        }
    }

    // For N in 5..=9, publications_end_from_reversed agrees with both mcgill_end
    // and greatest_complete_end across every sample position and threshold edge.
    for n in 5..=9 {
        let zeros = vec![0_i16; n];
        check(&zeros, &zeros, None);

        let equal = vec![40_i16; n];
        let neg_equal = vec![-40_i16; n];
        check(&equal, &neg_equal, None);

        for pos in 0..n {
            let expected = Some((pos + 4).min(n - 1));
            for sample in [201_i16, -201, i16::MIN] {
                let mut impulse = vec![0_i16; n];
                impulse[pos] = sample;
                check(&impulse, &zeros, expected);
            }
        }

        for end in 4..n {
            let mut split = vec![0_i16; n];
            split[end - 4] = 100;
            split[end] = -101;
            check(&split, &zeros, Some(end));

            // Equality at 200 across the five-sample span remains inactive.
            split[end] = -100;
            check(&split, &zeros, None);
        }
    }

    // On prefix-9 (left[0] = 400, right[8] = 400), publications_end_from_reversed
    // selects the later original-time end (8) and is symmetric across channels.
    let mut left = [0_i16; 9];
    let mut right = [0_i16; 9];
    left[0] = 400;
    right[8] = 400;
    check(&left, &right, Some(8));
}

#[test]
fn publications_end_from_reversed_block_boundaries_and_i16_min() {
    let lengths = (2043..=2050).chain(4087..=4093);
    for n in lengths {
        let zeros = vec![0_i16; n];
        check(&zeros, &zeros, None);

        // Threshold equality at file start, block stride edges and file end stays None.
        for pos in [0, 2044, n - 1] {
            if pos < n {
                let mut eq = vec![0_i16; n];
                eq[pos] = -200;
                check(&eq, &zeros, None);
            }
        }

        // Single-impulse hits (including i16::MIN) near start, block edges and end.
        let mut probes = vec![0, 1, 4, 2042, 2043, 2044, 2045, n - 1];
        if n > 4087 {
            probes.extend([4086, 4087, 4088]);
        }
        probes.retain(|&p| p < n);
        probes.sort_unstable();
        probes.dedup();

        for pos in probes {
            let expected = Some((pos + 4).min(n - 1));
            for sample in [201_i16, -201, i16::MIN] {
                let mut left = vec![0_i16; n];
                left[pos] = sample;
                check(&left, &zeros, expected);
            }
        }

        // Five consecutive i16::MIN values (sum 5 * 32768 = 163840) must not overflow.
        for start in [0, 2043, n - 5] {
            if start + 5 <= n {
                let mut min_block = vec![0_i16; n];
                min_block[start..start + 5].fill(i16::MIN);
                check(&min_block, &zeros, Some((start + 8).min(n - 1)));
            }
        }

        // Split-window hits straddling backward block transitions.
        for end in [2047, 2048, 2049, 4091, 4092] {
            if end < n {
                let mut split = vec![0_i16; n];
                split[end - 4] = 100;
                split[end] = -101;
                check(&split, &zeros, Some(end));
            }
        }

        // Asymmetric two-channel hits select the later original-time end in either order.
        let late_pos = (n - 1).min(2044);
        let mut early = vec![0_i16; n];
        let mut late = vec![0_i16; n];
        early[0] = i16::MIN;
        late[late_pos] = -201;
        check(&early, &late, Some((late_pos + 4).min(n - 1)));
    }
}
