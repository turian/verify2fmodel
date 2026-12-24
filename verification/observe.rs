// Example submitter. We receive only the stage and input bytes, never expected values.
#[path = "../formal/rust/src/lib.rs"]
mod scanner;
// Kani compiles this file as edition 2015, which needs the explicit import.
use std::convert::TryInto;
use std::io::{self, Read};

/// McGill's inclusive sample range and its retained frames, for equal lengths of
/// at least five samples. Reverses both slices in place.
pub fn historical_boundary(
    left: &mut [i16],
    right: &mut [i16],
) -> (usize, usize, std::ops::Range<usize>) {
    let start = scanner::mcgill_start(left, right).unwrap().source_start().sample;
    left.reverse();
    right.reverse();
    // The high end is the latest qualifying complete-window end. We do not
    // reflect the forward McGill rule.
    let end = scanner::publications_end_from_reversed(left, right).unwrap().unwrap_or(0);
    (start, end, retained_frames(start, end))
}

pub fn retained_frames(start: usize, end: usize) -> std::ops::Range<usize> {
    start / 1024..(end + 1) / 1024
}

fn main() {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let stage = std::env::args().nth(1).expect("stage");
    if stage == "calibration" {
        let x = f64::from_le_bytes(bytes[..8].try_into().unwrap());
        let d = f64::from_le_bytes(bytes[8..].try_into().unwrap());
        let offset = 0.0282 * x + 0.8628;
        let raw = 56.1345 / (1.0 + offset * offset) - 27.1451 * d + 86.3515;
        println!(r#"{{"raw":{raw},"clipped":{}}}"#, raw.clamp(0.0, 100.0));
        return;
    }

    assert_eq!(bytes.len() % 4, 0);
    let (mut left, mut right): (Vec<_>, Vec<_>) = bytes
        .chunks_exact(4)
        .map(|p| (i16::from_le_bytes([p[0], p[1]]), i16::from_le_bytes([p[2], p[3]])))
        .unzip();
    if stage == "window" {
        let start = scanner::publications_start(&left, &right)
            .unwrap()
            .map_or("null".to_owned(), |s| s.sample.to_string());
        println!(r#"{{"start":{start}}}"#);
        return;
    }

    assert_eq!(stage, "boundary");
    assert!(left.len() >= 5);
    let (start, end, frames) = historical_boundary(&mut left, &mut right);
    let retained = frames
        .map(|frame| frame.to_string())
        .collect::<Vec<_>>()
        .join(",");
    println!(r#"{{"start":{start},"end":{end},"retained":[{retained}]}}"#);
}
