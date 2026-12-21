//! Synthetic PCM16 shared by the saved traces and live FFT probe.
pub(crate) fn samples(name: &str) -> Vec<i16> {
    let length = match name {
        "short" | "quiet" => 25_599,
        "stereo" | "stereo-invert" | "stereo-attenuate" => 32_768,
        "half" | "late" | "early" => 65_536,
        _ => panic!("unknown fixture {name}"),
    };
    let mut pcm = Vec::new();
    let mut seed = 37u32;
    for i in 0..length {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let magnitude = (seed >> 19) as i16 + 400;
        let x = if seed & 0x10000 == 0 {
            magnitude
        } else {
            -magnitude
        };
        let noise = if seed & 0x8000 == 0 {
            i16::MAX
        } else {
            -i16::MAX
        };
        match name {
            "stereo" => pcm.extend([x, x]),
            "stereo-invert" => pcm.extend([x, -x]),
            "stereo-attenuate" => pcm.extend([x, -x / 8]),
            "quiet" => pcm.push(x / 8),
            "late" if i >= 33_792 => pcm.push(noise),
            "early" if i >= 32_768 => pcm.push(noise),
            _ if i >= 32_768 => pcm.push(0),
            _ => pcm.push(x),
        }
    }
    pcm
}
