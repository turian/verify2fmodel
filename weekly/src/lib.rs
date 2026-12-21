//! Compare the actual discrete decision to an independently ordered oracle.
#![forbid(unsafe_code)]
#[allow(dead_code)]
#[path = "../../formal/rust/src/lib.rs"]
mod model;

pub fn check(input: [i16; 5], offset: u16) {
    let sum: u64 = input.iter().map(|&x| u64::from(x.unsigned_abs())).sum();
    let [a, b, c, d, e] = input;
    assert_eq!(model::five_sample_hit(a, b, c, d, e), sum > 200);
    // Include both sides of the 2048-sample frame boundary.
    let mut channel = vec![0; usize::from(offset % 4098)];
    channel.extend(input);
    let other = vec![0; channel.len()];
    let starts = channel.windows(5).enumerate().filter_map(|(k, window)| {
        (window.iter().map(|&x| u64::from(x.unsigned_abs())).sum::<u64>() > 200).then_some(k)
    });
    let first = starts.clone().next();
    let end = starts.last().map(|k| k + 4);
    for (l, r) in [(&channel, &other), (&other, &channel)] {
        let hit = model::publications_start(l, r).unwrap();
        assert_eq!(hit.map(|h| (h.sample, h.frame)), first.map(|k| (k, (k / 1024).saturating_sub(1))));
    }
    channel.reverse();
    for (l, r) in [(&channel, &other), (&other, &channel)] {
        assert_eq!(model::publications_end_from_reversed(l, r).unwrap(), end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use proptest::array::uniform5;

    #[test]
    fn distinguishes_an_inclusive_threshold() {
        check([-40; 5], 2044);
        let inclusive = [-40_i16; 5].iter().map(|x| x.unsigned_abs()).sum::<u16>() >= 200;
        assert_ne!(model::five_sample_hit(-40, -40, -40, -40, -40), inclusive);
        check([0, 0, 0, 0, 201], 2048);
        check([i16::MIN; 5], 4096);
    }

    proptest! {
        #[test]
        fn pcm(samples in prop_oneof![any::<[i16; 5]>(), uniform5(-48i16..=48)], offset in any::<u16>()) {
            check(samples, offset);
        }
    }
}
