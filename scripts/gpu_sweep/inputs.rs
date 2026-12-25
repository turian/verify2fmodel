//! The signals we hand the GPU observer. Every sample is a small dyadic number,
//! so binary32 holds it exactly and no platform math library takes part.

pub(super) const SAMPLES: usize = 48_000;

/// Uniform steps of 1/1024 in [-0.5, 0.5) from a 32-bit linear congruence.
fn noise(mut state: u32) -> Vec<f32> {
    (0..SAMPLES)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 22) as i32 - 512) as f32 / 1024.0
        })
        .collect()
}

/// Three cases of (reference, degraded, gradient direction): added noise, a
/// two-sample average, and an identical pair. The reference level steps between
/// full and quarter gain every 100 ms so the modulation features have work.
pub(super) fn waves() -> Vec<u8> {
    let mut reference = noise(1);
    for (i, x) in reference.iter_mut().enumerate() {
        if i / 4800 % 2 == 1 {
            *x /= 4.0;
        }
    }
    let added: Vec<f32> = reference
        .iter()
        .zip(noise(2))
        .map(|(&x, n)| x + n / 32.0)
        .collect();
    let averaged: Vec<f32> = (0..SAMPLES)
        .map(|i| (reference[i] + reference[i.saturating_sub(1)]) / 2.0)
        .collect();
    let direction = noise(3);
    [&added, &averaged, &reference]
        .into_iter()
        .flat_map(|degraded| [&reference, degraded, &direction])
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect()
}
