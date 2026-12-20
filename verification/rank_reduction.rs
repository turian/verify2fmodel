//! Independent arithmetic for gathered metric states. We test fixed binary64
//! inputs with exact sums or just two operands, so backend ordering is immaterial.
//! The distributed runtime tests in the Torch repository check sync and rollback.

#[derive(Debug, PartialEq)]
enum Failure {
    InvalidRank(usize),
    CountOverflow,
    SumOverflow,
}

// A slice on a 64-bit host holds fewer than 2^64 signed counts. Their
// nonnegative mathematical total fits in u128 even if it exceeds i64 twice.
// The Lean theorem metric_rank_prefix_bound covers this count check only.
fn expected(ranks: &[(i64, f64)]) -> Result<(i64, f64), Failure> {
    let mut count = 0_u128;
    let mut sum = 0.0;
    for (index, &(n, value)) in ranks.iter().enumerate() {
        if n < 0 || !value.is_finite() || value < 0.0 || (n == 0 && value != 0.0) {
            return Err(Failure::InvalidRank(index));
        }
        count += n as u128;
        sum += value;
    }
    if !sum.is_finite() {
        return Err(Failure::SumOverflow);
    }
    let count = i64::try_from(count).map_err(|_| Failure::CountOverflow)?;
    Ok((count, sum))
}

#[test]
fn a_positive_wrapped_count_can_hide_overflow() {
    let max = i64::MAX;
    let valid = [(max - 1, 1.0), (1, 1.0), (0, 0.0)];
    assert_eq!(expected(&valid), Ok((max, 2.0)));
    assert_eq!(
        expected(&[(max, 1.0), (1, 1.0)]),
        Err(Failure::CountOverflow)
    );
    let ranks = [(max, 1.0); 3];
    // Planted mistake: reduce in int64 and check only the final sign.
    let wrapped = ranks.iter().fold(0_i64, |acc, &(n, _)| acc.wrapping_add(n));
    assert_eq!(wrapped, max - 2);
    assert_eq!(expected(&ranks), Err(Failure::CountOverflow));
    assert_eq!(expected(&valid), Ok((max, 2.0)));
}

#[test]
fn finite_local_states_can_have_an_infinite_global_sum() {
    let huge = (1, 1e308);
    assert_eq!(expected(&[huge, (0, 0.0)]), Ok(huge));
    // Checking the inputs alone would admit both ranks.
    assert!(huge.1.is_finite());
    assert_eq!(huge.1 + huge.1, f64::INFINITY);
    assert_eq!(expected(&[huge, huge]), Err(Failure::SumOverflow));
    assert_eq!(expected(&[huge, (0, 0.0)]), Ok(huge));
}

#[test]
fn invalid_rank_counts_cannot_cancel_before_validation() {
    for invalid in [(-1, 0.0), (0, 1.0), (1, f64::NAN), (1, -1.0)] {
        assert_eq!(
            expected(&[(1, 1.0), invalid]),
            Err(Failure::InvalidRank(1))
        );
    }
}
