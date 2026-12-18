//! Independent Rust verifier claim and planted-mistake negative controls for
//! the `verify2fmodel` PCM16 full-scale `+1.0` saturation, tight `[-1, 1]`
//! ULP/non-finite guard, and signed-minimum `-32768` magnitude safety slice of
//! <https://github.com/turian/verifyzimtohrli/issues/366>.
//!
//! Authority:
//! - `torch2fmodel/functional.py` (`two_f_model` normalized `[-1, 1]` guard,
//!   `32768` scaling, nearest-even rounding, and `+32767` upper saturation).
//! - `torch2fmodel/waveform.py` & `torch2fmodel/batch.py` (`[-32768, 32767]`
//!   PCM-count contract).
//! - `torch2fmodel/frames.py` & `formal/rust/src/lib.rs` (widening `i16` before
//!   `abs` so `-32768` has magnitude `32768` and never overflows signed 16-bit
//!   arithmetic).
//! - Live `torch2fmodel 0.9.3` CPU and CUDA verification recorded on Modal
//!   `L4:2` (`ap-zA422btUkRlu6MZzcmyiLv` / `sb-iTKIlJLENiWa17bFc60Dod`).

use std::process::ExitCode;

/// Normalized `float32` domain guard matching `(x.abs() <= 1).all()`.
/// Rejects `NaN` because `NaN <= 1.0` is `false` in IEEE-754.
fn is_valid_normalized_f32(x: f32) -> bool {
    x.abs() <= 1.0_f32
}

/// Normalized `float64` domain guard matching `(x.abs() <= 1).all()`.
fn is_valid_normalized_f64(x: f64) -> bool {
    x.abs() <= 1.0_f64
}

/// PCM-count `float64` range guard matching `(x >= -32768) & (x <= 32767)`.
fn is_valid_pcm_count_f64(x: f64) -> bool {
    (-32_768.0_f64..=32_767.0_f64).contains(&x)
}

/// Reference target quantization matching `torch2fmodel/functional.py`:
/// `(target.double() * 32768).round().clamp_max(32767).short()`.
fn quantize_target_pcm16(x: f64) -> Result<i16, String> {
    if !is_valid_normalized_f64(x) {
        return Err(format!("Normalized sample {x:?} is outside [-1, 1]"));
    }
    let clamped = (x * 32_768.0_f64).round_ties_even().min(32_767.0_f64);
    debug_assert!((-32_768.0_f64..=32_767.0_f64).contains(&clamped));
    Ok(clamped as i32 as i16)
}

/// Continuous prediction PCM-count scaling matching `torch2fmodel/functional.py`:
/// `(preds.double() * 32768).clamp_max(32767)`.
fn scale_estimate_pcm_counts(x: f64) -> Result<f64, String> {
    if !is_valid_normalized_f64(x) {
        return Err(format!("Normalized sample {x:?} is outside [-1, 1]"));
    }
    Ok((x * 32_768.0_f64).min(32_767.0_f64))
}

/// Widened magnitude of a signed PCM16 sample so `-32768` yields `32768`.
fn widened_pcm16_magnitude(sample: i16) -> u32 {
    i32::from(sample).unsigned_abs()
}

/// Five-sample activity gate on widened PCM16 magnitudes (`sum > 200`).
fn five_sample_activity_hit(window: [i16; 5]) -> (u32, bool) {
    let mut sum = 0_u32;
    for sample in window {
        sum += widened_pcm16_magnitude(sample);
    }
    (sum, sum > 200)
}

fn verify_domain_guard(
    check_f32: impl Fn(f32) -> bool,
    check_f64: impl Fn(f64) -> bool,
) -> Result<(), String> {
    let min_subnormal_f32 = f32::from_bits(1);
    let max_subnormal_f32 = f32::from_bits(0x007f_ffff);
    let one_minus_ulp_f32 = f32::from_bits(0x3f7f_ffff); // 1 - 2^-24
    let one_plus_ulp_f32 = f32::from_bits(0x3f80_0001); // 1 + 2^-23
    assert_eq!(one_minus_ulp_f32, 1.0_f32 - 2.0_f32.powi(-24));
    assert_eq!(one_plus_ulp_f32, 1.0_f32 + 2.0_f32.powi(-23));

    for &(label, val) in &[
        ("+1.0_f32", 1.0_f32),
        ("-1.0_f32", -1.0_f32),
        ("+0.0_f32", 0.0_f32),
        ("-0.0_f32", -0.0_f32),
        ("+32767/32768_f32", 32_767.0_f32 / 32_768.0_f32),
        ("-32767/32768_f32", -32_767.0_f32 / 32_768.0_f32),
        ("+(1 - 2^-24)_f32", one_minus_ulp_f32),
        ("-(1 - 2^-24)_f32", -one_minus_ulp_f32),
        ("+2^-149_f32", min_subnormal_f32),
        ("-2^-149_f32", -min_subnormal_f32),
        ("+max_subnormal_f32", max_subnormal_f32),
        ("-max_subnormal_f32", -max_subnormal_f32),
    ] {
        if !check_f32(val) {
            return Err(format!("in-domain sample {label} was wrongly rejected"));
        }
    }

    for &(label, val) in &[
        ("+(1 + 2^-23)_f32", one_plus_ulp_f32),
        ("-(1 + 2^-23)_f32", -one_plus_ulp_f32),
        ("+Inf_f32", f32::INFINITY),
        ("-Inf_f32", f32::NEG_INFINITY),
        ("qNaN_f32", f32::NAN),
        ("-qNaN_f32", -f32::NAN),
    ] {
        if check_f32(val) {
            return Err(format!("out-of-domain sample {label} was silently accepted"));
        }
    }

    let min_subnormal_f64 = f64::from_bits(1);
    let max_subnormal_f64 = f64::from_bits(0x000f_ffff_ffff_ffff);
    let one_minus_ulp_f64 = f64::from_bits(0x3fef_ffff_ffff_ffff); // 1 - 2^-53
    let one_plus_ulp_f64 = f64::from_bits(0x3ff0_0000_0000_0001); // 1 + 2^-52
    assert_eq!(one_minus_ulp_f64, 1.0_f64 - 2.0_f64.powi(-53));
    assert_eq!(one_plus_ulp_f64, 1.0_f64 + 2.0_f64.powi(-52));

    for &(label, val) in &[
        ("+1.0_f64", 1.0_f64),
        ("-1.0_f64", -1.0_f64),
        ("+0.0_f64", 0.0_f64),
        ("-0.0_f64", -0.0_f64),
        ("+32767/32768_f64", 32_767.0_f64 / 32_768.0_f64),
        ("-32767/32768_f64", -32_767.0_f64 / 32_768.0_f64),
        ("+(1 - 2^-53)_f64", one_minus_ulp_f64),
        ("-(1 - 2^-53)_f64", -one_minus_ulp_f64),
        ("+2^-1074_f64", min_subnormal_f64),
        ("-2^-1074_f64", -min_subnormal_f64),
        ("+max_subnormal_f64", max_subnormal_f64),
        ("-max_subnormal_f64", -max_subnormal_f64),
    ] {
        if !check_f64(val) {
            return Err(format!("in-domain sample {label} was wrongly rejected"));
        }
    }

    for &(label, val) in &[
        ("+(1 + 2^-23)_f64", f64::from(one_plus_ulp_f32)),
        ("-(1 + 2^-23)_f64", -f64::from(one_plus_ulp_f32)),
        ("+(1 + 2^-52)_f64", one_plus_ulp_f64),
        ("-(1 + 2^-52)_f64", -one_plus_ulp_f64),
        ("+Inf_f64", f64::INFINITY),
        ("-Inf_f64", f64::NEG_INFINITY),
        ("qNaN_f64", f64::NAN),
        ("-qNaN_f64", -f64::NAN),
    ] {
        if check_f64(val) {
            return Err(format!("out-of-domain sample {label} was silently accepted"));
        }
    }

    Ok(())
}

fn verify_pcm16_quantizer(quantize: impl Fn(f64) -> Result<i16, String>) -> Result<(), String> {
    let cases: [(&str, f64, i16); 10] = [
        ("+1.0 saturates to +32767 (never wraps to -32768)", 1.0, 32_767),
        ("-1.0 maps exactly to -32768", -1.0, -32_768),
        ("+0.0 maps to 0", 0.0, 0),
        ("-0.0 maps to 0", -0.0, 0),
        ("32767/32768 maps to +32767", 32_767.0 / 32_768.0, 32_767),
        ("-32767/32768 maps to -32767", -32_767.0 / 32_768.0, -32_767),
        (
            "32767.5/32768 rounds ties-to-even to 32768 then saturates to +32767",
            32_767.5 / 32_768.0,
            32_767,
        ),
        (
            "32766.5/32768 rounds ties-to-even to +32766",
            32_766.5 / 32_768.0,
            32_766,
        ),
        ("0.5/32768 rounds ties-to-even to 0", 0.5 / 32_768.0, 0),
        ("1.5/32768 rounds ties-to-even to 2", 1.5 / 32_768.0, 2),
    ];
    for (label, input, expected) in cases {
        let observed = quantize(input)
            .map_err(|err| format!("{label}: unexpected error {err}"))?;
        if observed != expected {
            return Err(format!(
                "{label}: expected {expected}, observed {observed}"
            ));
        }
    }

    // Confirm +1.0 + 1 ULP (float32) is rejected.
    let one_plus_ulp_f32 = f64::from(f32::from_bits(0x3f80_0001));
    if quantize(one_plus_ulp_f32).is_ok() {
        return Err("quantizer accepted +(1 + 2^-23)".into());
    }
    if quantize(-one_plus_ulp_f32).is_ok() {
        return Err("quantizer accepted -(1 + 2^-23)".into());
    }
    Ok(())
}

fn verify_estimate_scaler(scale: impl Fn(f64) -> Result<f64, String>) -> Result<(), String> {
    for &(label, input, expected) in &[
        ("+1.0 continuous estimate saturates at 32767.0", 1.0_f64, 32_767.0_f64),
        (
            "32767.5/32768 continuous estimate saturates at 32767.0",
            32_767.5_f64 / 32_768.0_f64,
            32_767.0_f64,
        ),
        ("-1.0 continuous estimate equals -32768.0", -1.0_f64, -32_768.0_f64),
        ("0.5 continuous estimate equals 16384.0", 0.5_f64, 16_384.0_f64),
    ] {
        let observed = scale(input).map_err(|err| format!("{label}: unexpected error {err}"))?;
        if !is_valid_pcm_count_f64(observed) {
            return Err(format!(
                "{label}: scaled estimate {observed} violates PCM-count range [-32768, 32767]"
            ));
        }
        if observed.to_bits() != expected.to_bits() {
            return Err(format!(
                "{label}: expected {expected}, observed {observed}"
            ));
        }
    }
    Ok(())
}

fn verify_signed_minimum_activity(
    eval_window: impl Fn([i16; 5]) -> (i64, bool),
) -> Result<(), String> {
    let (sum_min, active_min) = eval_window([-32_768, -32_768, -32_768, -32_768, -32_768]);
    if sum_min != 163_840 {
        return Err(format!(
            "five -32768 samples must sum to 163840 (never overflow abs(-32768)), observed {sum_min}"
        ));
    }
    if !active_min {
        return Err("five -32768 samples must be active (> 200), observed inactive".into());
    }
    if sum_min > i64::from(i32::MAX) {
        return Err(format!("sum {sum_min} exceeds signed 32-bit accumulator"));
    }

    let (sum_single, active_single) = eval_window([0, 0, -32_768, 0, 0]);
    if sum_single != 32_768 || !active_single {
        return Err(format!(
            "single -32768 sample must yield magnitude 32768 and active=true, observed ({sum_single}, {active_single})"
        ));
    }

    let (sum_eq, active_eq) = eval_window([-40, 40, -40, 40, -40]);
    if sum_eq != 200 || active_eq {
        return Err(format!(
            "boundary sum 200 must stay inactive, observed ({sum_eq}, {active_eq})"
        ));
    }
    Ok(())
}

fn run_planted_controls() -> Result<usize, String> {
    // Positive baseline checks.
    verify_domain_guard(is_valid_normalized_f32, is_valid_normalized_f64)?;
    verify_pcm16_quantizer(quantize_target_pcm16)?;
    verify_estimate_scaler(scale_estimate_pcm_counts)?;
    verify_signed_minimum_activity(|w| {
        let (s, hit) = five_sample_activity_hit(w);
        (i64::from(s), hit)
    })?;

    let mut caught = 0usize;

    // Planted control 1: unclamped +1.0 quantization wraps +32768 -> -32768 in i16!
    let unclamped_quantize = |x: f64| -> Result<i16, String> {
        if !is_valid_normalized_f64(x) {
            return Err("out of range".into());
        }
        Ok(((x * 32_768.0_f64).round_ties_even() as i32) as i16)
    };
    assert_eq!(unclamped_quantize(1.0).unwrap(), -32_768);
    let err = verify_pcm16_quantizer(unclamped_quantize)
        .expect_err("unclamped +1.0 -> -32768 wrap mutant must fail");
    if !err.contains("expected 32767, observed -32768") {
        return Err(format!("unexpected wrap control error: {err}"));
    }
    caught += 1;

    // Planted control 2: unclamped continuous prediction emits 32768.0 > 32767.0.
    let unclamped_scale = |x: f64| -> Result<f64, String> {
        if !is_valid_normalized_f64(x) {
            return Err("out of range".into());
        }
        Ok(x * 32_768.0_f64)
    };
    let err = verify_estimate_scaler(unclamped_scale)
        .expect_err("unclamped continuous estimate mutant must fail");
    if !err.contains("violates PCM-count range [-32768, 32767]") {
        return Err(format!("unexpected estimate scaler control error: {err}"));
    }
    caught += 1;

    // Planted control 3: buggy `!(x.abs() > 1.0)` guard silently accepts NaN!
    let err = verify_domain_guard(|x| !(x.abs() > 1.0_f32), |x| !(x.abs() > 1.0_f64))
        .expect_err("NaN-accepting guard mutant must fail");
    if !err.contains("qNaN_f32 was silently accepted") {
        return Err(format!("unexpected NaN guard control error: {err}"));
    }
    caught += 1;

    // Planted control 4: loose epsilon guard silently accepts +(1 + 2^-23).
    let err = verify_domain_guard(
        |x| x.abs() <= 1.0_f32 + 1e-6_f32,
        |x| x.abs() <= 1.0_f64 + 1e-6_f64,
    )
    .expect_err("loose-epsilon guard mutant must fail");
    if !err.contains("+(1 + 2^-23)_f32 was silently accepted") {
        return Err(format!("unexpected loose-epsilon control error: {err}"));
    }
    caught += 1;

    // Planted control 5: unguarded signed 16-bit wrapping_abs(-32768) == -32768
    // yields negative window sum -163840 <= 200 (false silence!).
    let wrapping_i16_eval = |w: [i16; 5]| -> (i64, bool) {
        let sum: i64 = w.iter().map(|&s| i64::from(s.wrapping_abs())).sum();
        (sum, sum > 200)
    };
    assert_eq!(wrapping_i16_eval([-32_768; 5]), (-163_840, false));
    let err = verify_signed_minimum_activity(wrapping_i16_eval)
        .expect_err("wrapping i16::abs(-32768) mutant must fail");
    if !err.contains("observed -163840") {
        return Err(format!("unexpected wrapping abs control error: {err}"));
    }
    caught += 1;

    // Restore and confirm positive controls still pass.
    verify_domain_guard(is_valid_normalized_f32, is_valid_normalized_f64)?;
    verify_pcm16_quantizer(quantize_target_pcm16)?;
    verify_estimate_scaler(scale_estimate_pcm_counts)?;
    verify_signed_minimum_activity(|w| {
        let (s, hit) = five_sample_activity_hit(w);
        (i64::from(s), hit)
    })?;

    Ok(caught)
}

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        None | Some("--controls") => match run_planted_controls() {
            Ok(count) => {
                println!(
                    "PASS pcm16-saturation-claims verified full-scale saturation, tight [-1, 1] ULP/NaN guards, -32768 widening, and {count} planted negative controls"
                );
                ExitCode::SUCCESS
            }
            Err(reason) => {
                eprintln!("FAIL {reason}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("Usage: pcm16-saturation-claims [--controls]");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_saturation_and_signed_minimum_controls_all_pass() {
        let count = run_planted_controls().expect("pcm16 saturation controls must pass");
        assert_eq!(count, 5);
    }

    #[test]
    fn widened_magnitude_handles_all_i16_extremes_without_overflow() {
        assert_eq!(widened_pcm16_magnitude(i16::MIN), 32_768);
        assert_eq!(widened_pcm16_magnitude(i16::MAX), 32_767);
        assert_eq!(widened_pcm16_magnitude(0), 0);
        assert_eq!(widened_pcm16_magnitude(-1), 1);
    }
}
