//! Isolate the real calibration from the code generating its inputs.
#[path = "../src/calibration.rs"]
mod model;

fn main() {
    for &(modulation, adb) in std::hint::black_box(&[
        (0.0, 0.0),
        (1.0e-12, 1.0),
        (1.25, 4.375),
        (128.0, 3.25),
        (1000.0, 0.125),
    ]) {
        let raw = model::april_2020_raw(modulation, adb).expect("finite calibration");
        println!("{:016x}", raw.to_bits());
    }
}
