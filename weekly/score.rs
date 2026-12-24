//! libFuzzer entry for the score reader's differential check.
#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| weekly_numerics::readers::score_case(data));
