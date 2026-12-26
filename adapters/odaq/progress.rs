//! Report only aggregate work, after each successful group.
use serde_json::Value;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

// Latest timestamp representable with a four-digit UTC year (9999-12-31 23:59:59 UTC).
const MAX_ETA_SECONDS: u64 = 253_402_300_799;

fn duration(seconds: f64) -> String {
    let s = if seconds.is_finite() && seconds > 0.0 {
        seconds.ceil() as u64
    } else {
        0
    };
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

// The system clock gives seconds since 1970. Keep the estimate independent of local time.
fn utc(seconds: u64) -> String {
    // Howard Hinnant's O(1) civil-from-days formula avoids linear loops and year overflow.
    let z = (seconds / 86_400) as i128 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i128 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i128::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {} UTC",
        duration((seconds % 86_400) as f64)
    )
}

static OUTPUT_FAILED: AtomicBool = AtomicBool::new(false);

/// Print one line without `println!`, which panics when the reader has gone away and
/// would lose hours of replay. The driver reports a failed write once its receipt is safe.
pub fn say(message: &str) {
    let mut out = io::stdout();
    if writeln!(out, "{message}").and_then(|()| out.flush()).is_err() {
        OUTPUT_FAILED.store(true, Ordering::Relaxed);
    }
}

pub fn output_failed() -> bool {
    OUTPUT_FAILED.load(Ordering::Relaxed)
}

pub struct Progress {
    phase: String,
    total: usize,
    parallel: bool,
    initial: usize,
    work: Vec<u64>,
    start: Instant,
}

impl Progress {
    pub fn new(phase: &str, total: usize, parallel: bool, completed: usize) -> Self {
        let initial = completed.min(total);
        let progress = Self {
            phase: phase.to_owned(),
            total,
            parallel,
            initial,
            work: (0..=(total - initial) as u64).collect(),
            start: Instant::now(),
        };
        say(&progress.initial_message());
        progress
    }

    fn initial_message(&self) -> String {
        format!(
            "{} {}/{} | estimating after the first group",
            self.phase, self.initial, self.total
        )
    }

    /// Plan the remaining groups before scoring. Keep only cumulative costs at group ends.
    pub fn plan(&mut self, groups: impl IntoIterator<Item = impl AsRef<[Value]>>) {
        let mut planned = vec![0u64; self.work.len()];
        let mut count = 0usize;
        let mut cost = 0u64;
        for group in groups {
            let group = group.as_ref();
            if group.is_empty() {
                continue;
            }
            let prev_cost = cost;
            let sizes = group
                .iter()
                .map(|p| p["samples_per_channel"].as_u64().unwrap_or(0));
            // Scalar scoring visits every sample. Each parallel wave waits for its longest pair.
            let step = if self.parallel {
                sizes.max().unwrap_or(0)
            } else {
                sizes.fold(0u64, u64::saturating_add)
            };
            cost = cost.saturating_add(step);
            let Some(next) = count.checked_add(group.len()) else {
                self.start = Instant::now();
                return;
            };
            if next >= planned.len() {
                self.start = Instant::now();
                return;
            }
            planned[count + 1..next].fill(prev_cost);
            planned[next] = cost;
            count = next;
        }
        if count == self.total - self.initial {
            self.work = planned;
        }
        self.start = Instant::now();
    }

    pub fn update(&mut self, completed: usize) {
        let elapsed = self.start.elapsed().as_secs_f64();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        say(&self.message(completed, elapsed, now));
    }

    fn message(&self, completed: usize, elapsed: f64, now: f64) -> String {
        let count = completed
            .saturating_sub(self.initial)
            .min(self.work.len() - 1);
        let done = self.work[count];
        let work = *self.work.last().unwrap_or(&0);
        let mut message = format!(
            "{} {completed}/{} | elapsed {}",
            self.phase,
            self.total,
            duration(elapsed)
        );
        if done >= work {
            message.push_str(" | phase finished");
        } else if elapsed.is_finite() && elapsed > 0.0 && done > 0 {
            let remaining = elapsed * work.saturating_sub(done) as f64 / done as f64;
            let eta = now + remaining;
            if remaining.is_finite()
                && remaining >= 0.0
                && eta.is_finite()
                && eta >= 0.0
                && eta.ceil() <= MAX_ETA_SECONDS as f64
            {
                let finish = utc(eta.ceil() as u64);
                message.push_str(&format!(
                    " | remaining ~{} | ETA {finish}",
                    duration(remaining)
                ));
            } else {
                message.push_str(" | estimating");
            }
        } else {
            message.push_str(" | estimating");
        }
        if elapsed.is_finite() && elapsed > 0.0 {
            message.push_str(&format!(
                " | {:.2} pairs/min",
                count as f64 * 60.0 / elapsed
            ));
        }
        message
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn phase_estimates() {
        let groups = [
            vec![json!({"samples_per_channel":10,"id":"private"}); 4],
            vec![json!({"samples_per_channel":30,"id":"private"}); 2],
        ];
        for (parallel, offset, seconds) in [(false, 0, 3), (true, 4, 6)] {
            let mut phase = Progress::new("phase", offset + 6, parallel, offset);
            phase.plan(&groups);
            assert_eq!(
                phase.initial_message(),
                format!(
                    "phase {offset}/{} | estimating after the first group",
                    offset + 6
                )
            );
            assert_eq!(
                phase.message(offset + 4, 2.0, 86399.0),
                format!(
                    "phase {}/{} | elapsed 00:00:02 | remaining ~00:00:0{seconds} | ETA 1970-01-02 00:00:0{} UTC | 120.00 pairs/min",
                    offset + 4,
                    offset + 6,
                    seconds - 1
                )
            );
            let end = phase.message(offset + 6, 7.0, 86399.0);
            assert_eq!(
                end,
                format!(
                    "phase {0}/{0} | elapsed 00:00:07 | phase finished | 51.43 pairs/min",
                    offset + 6
                )
            );
        }
    }

    #[test]
    fn failed_group_never_counts() {
        let mut phase = Progress::new("test", 2, false, 0);
        phase.plan([
            [json!({"samples_per_channel":42})],
            [json!({"samples_per_channel":42})],
        ]);
        let mut lines = Vec::new();
        let result: Result<(), &str> =
            [Ok(()), Err("stop")]
                .into_iter()
                .enumerate()
                .try_for_each(|(i, group)| {
                    group?;
                    lines.push(phase.message(i + 1, 0.0, 0.0));
                    Ok(())
                });
        assert_eq!(result, Err("stop"));
        assert_eq!(lines, ["test 1/2 | elapsed 00:00:00 | estimating"]);
    }

    #[test]
    fn rounding_and_leap_day() {
        assert_eq!(duration(3599.01), "01:00:00");
        assert_eq!(utc(0), "1970-01-01 00:00:00 UTC");
        assert_eq!(utc(951782400), "2000-02-29 00:00:00 UTC");
        assert_eq!(utc(951868800), "2000-03-01 00:00:00 UTC");
        assert_eq!(utc(1_709_164_800), "2024-02-29 00:00:00 UTC");
        assert_eq!(utc(1_772_323_200), "2026-03-01 00:00:00 UTC");
        assert_eq!(utc(4_107_456_000), "2100-02-28 00:00:00 UTC");
        assert_eq!(utc(4_107_542_400), "2100-03-01 00:00:00 UTC");
        assert_eq!(utc(MAX_ETA_SECONDS), "9999-12-31 23:59:59 UTC");
        assert!(utc(u64::MAX).ends_with(" 07:00:15 UTC"));
    }

    #[test]
    fn guards_extreme_eta_completed_overflow_empty_groups_and_non_boundary_updates() {
        // completed > total must not underflow in Progress::new.
        let overflowed = Progress::new("done", 4, true, 6);
        assert_eq!(
            overflowed.message(6, 1.0, 0.0),
            "done 6/4 | elapsed 00:00:01 | phase finished | 0.00 pairs/min"
        );

        // Empty parallel groups and overflowing group counts must not panic.
        let mut parallel = Progress::new("par", 2, true, 0);
        parallel.plan([
            vec![],
            vec![json!({"samples_per_channel": 1})],
            vec![json!({"samples_per_channel": 1})],
        ]);
        assert_eq!(
            parallel.message(1, 2.0, 0.0),
            "par 1/2 | elapsed 00:00:02 | remaining ~00:00:02 | ETA 1970-01-01 00:00:02 UTC | 30.00 pairs/min"
        );
        // Non-boundary update with small total cost must not underflow work - done.
        let mut small = Progress::new("small", 6, true, 0);
        small.plan([
            vec![json!({"samples_per_channel": 1}); 4],
            vec![json!({"samples_per_channel": 1}); 2],
        ]);
        assert_eq!(
            small.message(5, 2.0, 0.0),
            "small 5/6 | elapsed 00:00:02 | remaining ~00:00:02 | ETA 1970-01-01 00:00:02 UTC | 150.00 pairs/min"
        );
        // Overflowing group count falls back safely without panicking.
        small.plan([vec![json!({"samples_per_channel": 10}); 7]]);

        // Extreme remaining / non-finite ETA omits ETA instead of overflowing u64 or hanging.
        let huge = small.message(4, 1e300, 0.0);
        assert!(huge.contains("| estimating"), "{huge}");
        assert!(!huge.contains("ETA"), "{huge}");
        let infinite = small.message(4, f64::INFINITY, 0.0);
        assert!(infinite.contains("| estimating"), "{infinite}");
        assert!(!infinite.contains("ETA"), "{infinite}");
        let past_9999 = small.message(4, 1.0, MAX_ETA_SECONDS as f64);
        assert!(past_9999.contains("| estimating"), "{past_9999}");
        assert!(!past_9999.contains("ETA"), "{past_9999}");
    }
}
