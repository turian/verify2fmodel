//! libFuzzer entry for the receipt reader's differential check.
#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| weekly_numerics::readers::receipt_case(data));
