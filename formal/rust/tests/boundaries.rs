use pcm_start::{McGillStart, Start, mcgill_start, pcm_magnitude, publications_start};

#[test]
fn strict_equality() {
    let equal = [-40; 5];
    assert_eq!(publications_start(&equal, &equal), Ok(None), "equality at 200 must be inactive");
    assert_eq!(mcgill_start(&equal, &equal), Ok(McGillStart::ZeroSentinel));
    assert_eq!(pcm_magnitude(i16::MIN), 32768);
    let right = [0, 0, 0, 0, -201];
    assert_eq!(publications_start(&equal, &right), Ok(Some(Start { sample: 0, frame: 0 })));
}

#[test]
fn later_hit_in_the_first_active_block() {
    let mut left = [0; 8192];
    left[2048..].fill(400);
    for (onset, sample, frame) in [(4091, 4087, 3), (4092, 2044, 1)] {
        let mut right = [0; 8192];
        right[onset..].fill(400);
        assert_eq!(mcgill_start(&left, &right).unwrap().source_start(), Start { sample, frame });
        assert_eq!(publications_start(&left, &right), Ok(Some(Start { sample: 2044, frame: 0 })));
    }
}
