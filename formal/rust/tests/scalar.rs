use pcm_start::five_sample_hit;

#[test]
fn complete_windows() {
    for (samples, sum, expected) in [
        ([-39, 40, -40, 40, -40], 199, false),
        ([-40, 40, -40, 40, -40], 200, false),
        ([-41, 40, -40, 40, -40], 201, true),
        ([i16::MIN, 0, 0, 0, 0], 32768, true),
        ([40; 5], 200, false),
    ] {
        let [a, b, c, d, e] = samples;
        let total: u32 = samples
            .into_iter()
            .map(|x| u32::from(x.unsigned_abs()))
            .sum();
        assert_eq!(total, sum);
        let actual = five_sample_hit(a, b, c, d, e);
        assert_eq!(
            actual, expected,
            "sum={sum} expected={expected} actual={actual}"
        );
    }
}
