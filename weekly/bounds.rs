//! Kani checks the same production source as the extraction workflow.
#![allow(dead_code)]
#[path = "../formal/rust/src/lib.rs"]
mod model;

#[kani::proof]
fn decision() {
    let [a, b, c, d, e]: [i16; 5] = kani::any();
    let magnitude = |x: i16| i64::from(x).abs();
    let sum = magnitude(a) + magnitude(b) + magnitude(c) + magnitude(d) + magnitude(e);
    assert_eq!(model::five_sample_hit(a, b, c, d, e), sum > 200);
    kani::cover!(sum == 200);
    kani::cover!(a == i16::MIN);
}
