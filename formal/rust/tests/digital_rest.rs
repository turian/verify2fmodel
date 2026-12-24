//! A generated experiment: where does a quiet input first become
//! indistinguishable from a digital rest?
//!
//! The recipe is <https://github.com/turian/verify2fmodel/issues/112>. Samples
//! are in PCM16 steps and divided by 32,768 for arithmetic. A digital rest here
//! is our caller's rule, not a rule of any paper or of McGill: a source zero
//! with a source zero beside it stays zero, and every other sample has the
//! whole-recording mean subtracted. We observe no scorer, so retained frames
//! and scores are unmeasured.

#![forbid(unsafe_code)]

use pcm_start::{Start, mcgill_start, publications_end_from_reversed, publications_start};

const LEN: usize = 65_536;
const STEP: f64 = 1.0 / 32_768.0;
const TINY: f64 = 1.0 / (1_u64 << 30) as f64;

/// The source in PCM16 steps. `delta` sits at 8197 and `-delta` at 8198.
fn source(delta: f64) -> Vec<f64> {
    let mut x = vec![0.0; LEN];
    x[8192..8200].copy_from_slice(&[16384.0, -1.0, 0.0, 1.0, 1.0, delta, -delta, -1.0]);
    // Every member is a binary32 value, so a float source can hold it.
    assert!(x.iter().all(|&v| f64::from(v as f32) == v));
    x
}

fn rests(x: &[f64]) -> Vec<bool> {
    (0..x.len())
        .map(|i| x[i] == 0.0 && ((i > 0 && x[i - 1] == 0.0) || x.get(i + 1) == Some(&0.0)))
        .collect()
}

/// Subtract the whole-recording mean in binary64, in PCM16 steps.
fn center64(x: &[f64]) -> Vec<f64> {
    let mean = x.iter().map(|&v| v * STEP).sum::<f64>() / x.len() as f64;
    x.iter().map(|&v| (v * STEP - mean) / STEP).collect()
}

/// The same in binary32.
fn center32(x: &[f64]) -> Vec<f64> {
    let normal: Vec<f32> = x.iter().map(|&v| (v * STEP) as f32).collect();
    let mean = normal.iter().sum::<f32>() / normal.len() as f32;
    normal.iter().map(|&v| f64::from(v - mean) / STEP).collect()
}

/// The caller's preparation: decide the rests from the source, then center.
fn prepare(x: &[f64], center: fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
    let rest = rests(x);
    let centered = center(x);
    centered
        .into_iter()
        .zip(rest)
        .map(|(v, rest)| if rest { 0.0 } else { v })
        .collect()
}

/// The first sample whose values differ, with both values in PCM16 steps.
fn first_difference(a: &[f64], b: &[f64]) -> Option<(usize, f64, f64)> {
    assert_eq!(a.len(), b.len());
    (0..a.len())
        .find(|&i| a[i].to_bits() != b[i].to_bits())
        .map(|i| (i, a[i], b[i]))
}

#[test]
fn whole_recording_rest_survives_both_crops() {
    let x = source(0.0);
    assert_eq!(x.iter().sum::<f64>() / LEN as f64, 0.25);
    for center in [center32, center64] {
        let y = prepare(&x, center);
        // The adjacent zeros stay. The crossing at 8194 is an isolated zero.
        assert_eq!((y[8197], y[8198], y[8194]), (0.0, 0.0, -0.25));
        // Cut the prepared recording just after 8197, and separately at 8198.
        assert_eq!(y[..8198].last(), Some(&0.0));
        assert_eq!(y[8198..].first(), Some(&0.0));
        // Cropping first loses the neighbor that made each sample a rest.
        assert!(!rests(&x[..8198])[8197]);
        assert!(!rests(&x[8198..])[0]);
    }
}

#[test]
fn centering_in_binary32_hides_the_tiny_pair() {
    let zero = source(0.0);
    for delta in [TINY, -TINY] {
        let tiny = source(delta);
        assert_eq!(
            first_difference(&prepare(&tiny, center64), &prepare(&zero, center64)),
            Some((8197, delta - 0.25, 0.0))
        );
        // The source rule still tells them apart after binary32 subtraction,
        // because it looked at the source. The values alone no longer do.
        let (a, b) = (center32(&tiny), center32(&zero));
        assert_eq!((a[8197], a[8198]), (-0.25, -0.25));
        assert_eq!(first_difference(&a, &b), None);
        assert!(!rests(&tiny)[8197] && !rests(&tiny)[8198]);
        assert!(rests(&zero)[8197] && rests(&zero)[8198]);
        // Binary64 keeps both members apart from each other.
        let exact = center64(&tiny);
        assert_eq!((exact[8197], exact[8198]), (delta - 0.25, -delta - 0.25));
        // Negative control: a rest mask read back from the centered values
        // calls the tiny pair two original zeros.
        let inferred = |y: &[f64]| (y[8197] == -0.25, y[8198] == -0.25);
        assert_eq!(inferred(&a), (true, true));
        assert_eq!(inferred(&exact), (false, false));
    }
    // A full step resolves in both widths.
    for delta in [1.0, -1.0] {
        let x = source(delta);
        for center in [center32, center64] {
            let y = prepare(&x, center);
            assert_eq!((y[8197], y[8198]), (delta - 0.25, -delta - 0.25));
        }
    }
}

#[test]
fn each_channel_keeps_its_own_rests() {
    let (rest, tiny) = (source(0.0), source(TINY));
    let active: Vec<f64> = (0..LEN)
        .map(|i| if i % 64 < 32 { 1000.0 } else { -1000.0 })
        .collect();
    let stereo = |a: &[f64], b: &[f64]| [prepare(a, center64), prepare(b, center64)];
    let differing = |a: [Vec<f64>; 2], b: [Vec<f64>; 2]| {
        [0, 1].map(|c| first_difference(&a[c], &b[c]).map(|d| d.0))
    };
    assert_eq!(
        differing(stereo(&tiny, &active), stereo(&rest, &active)),
        [Some(8197), None]
    );
    assert_eq!(
        differing(stereo(&active, &tiny), stereo(&active, &rest)),
        [None, Some(8197)]
    );
}

#[test]
fn pcm16_projection_and_activity_windows_cannot_see_the_pair() {
    let project = |x: &[f64]| {
        x.iter()
            .map(|&v| v.round_ties_even() as i16)
            .collect::<Vec<_>>()
    };
    let rest = project(&source(0.0));
    assert_eq!(project(&source(TINY)), rest);
    let silent = vec![0; LEN];
    for delta in [0.0, 1.0] {
        let pcm = project(&source(delta));
        let count = pcm.iter().filter(|&&v| v != 0).count();
        assert_eq!(count, if delta == 0.0 { 5 } else { 7 });
        // Neither the resolved pair nor the rest moves the activity windows.
        let start = Some(Start {
            sample: 8188,
            frame: 6,
        });
        assert_eq!(publications_start(&pcm, &silent), Ok(start));
        assert_eq!(
            mcgill_start(&pcm, &silent).unwrap().source_start().sample,
            8188
        );
        let reversed: Vec<_> = pcm.iter().rev().copied().collect();
        assert_eq!(
            publications_end_from_reversed(&reversed, &silent),
            Ok(Some(8196))
        );
    }
}

/// Scale by `gain`, saturate at full scale and count the saturations.
fn clip(x: f64, gain: f64) -> (f64, usize) {
    let scaled = x * gain;
    (scaled.clamp(-1.0, 1.0), usize::from(scaled.abs() > 1.0))
}

#[test]
fn undoing_the_gain_hides_the_saturation() {
    let (clipped, count) = clip(0.75, 2.0);
    let (untouched, none) = clip(0.5, 1.0);
    assert_eq!(clipped / 2.0, untouched);
    assert_eq!((count, none), (1, 0));
    // Reconstructing the count from the final sample finds nothing.
    assert_eq!(clip(clipped / 2.0, 1.0).1, 0);
}
