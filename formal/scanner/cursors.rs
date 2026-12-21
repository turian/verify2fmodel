//! Native observations for the unmodified, altered and restored extractions.
use pcm_start::{McGillStart, mcgill_start, publications_start};

fn main() {
    let pulse = [0, 0, 0, 0, 0, 201];
    let last = publications_start(&pulse, &[0; 6]).unwrap().map(|s| s.sample);
    let first = [201, 0, 0, 0, 0, 0];
    let McGillStart::Hit { start, left_start: Some(0), right_start, block_start: 0 }
        = mcgill_start(&first, &pulse).unwrap() else { panic!("missing channel hits") };
    let mut edge = [0; 1030];
    edge[1028] = 201;
    let hop = publications_start(&edge, &edge).unwrap().unwrap();
    assert_eq!(hop.sample, 1024);
    println!("{last:?} {} {} {right_start:?}", start.sample, hop.frame);
}
