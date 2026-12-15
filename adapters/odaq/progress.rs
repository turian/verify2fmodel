//! Report only aggregate work, after each successful group.
use serde_json::Value;
use std::io::{self, Write};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn duration(seconds: f64) -> String {
    let s = seconds.ceil() as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

// The system clock gives seconds since 1970. Keep the estimate independent of local time.
fn utc(seconds: u64) -> String {
    let mut days = seconds / 86400;
    let mut year = 1970;
    let february = loop {
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        let length = if leap { 366 } else { 365 };
        if days < length {
            break if leap { 29 } else { 28 };
        }
        days -= length;
        year += 1;
    };
    let mut month = 1;
    for length in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30] {
        if days < length {
            break;
        }
        days -= length;
        month += 1;
    }
    format!(
        "{year:04}-{month:02}-{:02} {} UTC",
        days + 1,
        duration((seconds % 86400) as f64)
    )
}

fn report(message: &str) {
    println!("{message}");
    let _ = io::stdout().flush();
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
        let progress = Self {
            phase: phase.to_owned(),
            total,
            parallel,
            initial: completed,
            work: (0..=(total - completed) as u64).collect(),
            start: Instant::now(),
        };
        report(&progress.initial_message());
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
        let mut count = 0;
        let mut cost = 0;
        for group in groups {
            let group = group.as_ref();
            let sizes = group
                .iter()
                .map(|p| p["samples_per_channel"].as_u64().expect("sample count"));
            // Scalar scoring visits every sample. Each parallel wave waits for its longest pair.
            cost += if self.parallel {
                sizes.max().expect("empty group")
            } else {
                sizes.sum()
            };
            count += group.len();
            self.work[count] = cost;
        }
        assert!(count == self.total - self.initial, "progress coverage");
        self.start = Instant::now();
    }

    pub fn update(&mut self, completed: usize) {
        let elapsed = self.start.elapsed().as_secs_f64();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        report(&self.message(completed, elapsed, now));
    }

    fn message(&self, completed: usize, elapsed: f64, now: f64) -> String {
        let count = completed - self.initial;
        let done = self.work[count];
        let work = self.work[self.total - self.initial];
        let mut message = format!(
            "{} {completed}/{} | elapsed {}",
            self.phase,
            self.total,
            duration(elapsed)
        );
        if done == work {
            message.push_str(" | phase finished");
        } else if elapsed > 0.0 && done > 0 {
            let remaining = elapsed * (work - done) as f64 / done as f64;
            let finish = utc((now + remaining).ceil() as u64);
            message.push_str(&format!(
                " | remaining ~{} | ETA {finish}",
                duration(remaining)
            ));
        } else {
            message.push_str(" | estimating");
        }
        if elapsed > 0.0 {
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
        assert_eq!(utc(951782400), "2000-02-29 00:00:00 UTC");
        assert_eq!(utc(951868800), "2000-03-01 00:00:00 UTC");
    }
}
