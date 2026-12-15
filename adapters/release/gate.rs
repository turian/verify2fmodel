// One complete mono window per call. Only operand bytes go to the wheel adapter.
use std::{
    env,
    io::{self, Read, Write},
    process::ExitCode,
};

#[allow(dead_code)]
#[path = "../../formal/rust/src/lib.rs"]
mod pinned;

const CASES: [([i16; 5], u32, bool); 4] = [
    ([-39, 40, -40, 40, -40], 199, false),
    ([-40, 40, -40, 40, -40], 200, false),
    ([-41, 40, -40, 40, -40], 201, true),
    ([i16::MIN, 0, 0, 0, 0], 32768, true),
];

fn main() -> ExitCode {
    let emit = match env::args().nth(1).as_deref() {
        Some("inputs") => true,
        Some("check") => false,
        _ => panic!("expected inputs or check"),
    };
    let mut observations = String::new();
    if !emit {
        io::stdin().read_to_string(&mut observations).unwrap();
    }
    let mut rows = observations.lines();
    let mut verdict = ExitCode::SUCCESS;
    for (samples, sum, hit) in CASES {
        let [a, b, c, d, e] = samples;
        let total: u32 = samples
            .into_iter()
            .map(|x| u32::from(x.unsigned_abs()))
            .sum();
        assert_eq!((total, total > 200), (sum, hit), "operands {samples:?}");
        assert_eq!(pinned::five_sample_hit(a, b, c, d, e), hit, "operands {samples:?}");
        if emit {
            for sample in samples {
                io::stdout().write_all(&sample.to_le_bytes()).unwrap();
            }
            continue;
        }

        // Inclusive zero-based bounds followed by the ordered retained frame indices.
        let expected = if hit { "[[0,4],[]]" } else { "[[0,0],[]]" };
        let observed = rows.next().unwrap_or("<missing>");
        if observed != expected {
            eprintln!("sum={sum}: expected {expected}, observed {observed}");
            verdict = ExitCode::FAILURE;
        }
    }
    if let Some(row) = rows.next() {
        eprintln!("unexpected trailing observation {row}");
        verdict = ExitCode::FAILURE;
    }
    verdict
}
