#![no_main]
use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|bytes: &[u8]| {
    let mut source = Unstructured::new(bytes);
    if let Ok((samples, offset)) = <([i16; 5], u16)>::arbitrary(&mut source) {
        weekly_numerics::check(samples, offset);
    }
});
