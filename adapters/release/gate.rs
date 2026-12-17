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

fn check_cases(cases: &[([i16; 5], u32, bool)]) {
    for &(samples, sum, hit) in cases {
        let [a, b, c, d, e] = samples;
        let total: u32 = samples
            .into_iter()
            .map(|x| u32::from(x.unsigned_abs()))
            .sum();
        assert_eq!((total, total > 200), (sum, hit), "operands {samples:?}");
        assert_eq!(
            pinned::five_sample_hit(a, b, c, d, e),
            hit,
            "operands {samples:?}"
        );
    }
}

fn emit_inputs(out: &mut impl Write) -> io::Result<()> {
    check_cases(&CASES);
    for (samples, _, _) in CASES {
        for sample in samples {
            out.write_all(&sample.to_le_bytes())?;
        }
    }
    Ok(())
}

fn check_observations(observations: &str, err: &mut impl Write) -> ExitCode {
    check_cases(&CASES);
    let mut rows = observations.lines();
    let mut verdict = ExitCode::SUCCESS;
    for (_, sum, hit) in CASES {
        // Inclusive zero-based bounds followed by the ordered retained frame indices.
        let expected = if hit { "[[0,4],[]]" } else { "[[0,0],[]]" };
        let observed = rows.next().unwrap_or("<missing>");
        if observed != expected {
            let _ = writeln!(err, "sum={sum}: expected {expected}, observed {observed}");
            verdict = ExitCode::FAILURE;
        }
    }
    if let Some(row) = rows.next() {
        let _ = writeln!(err, "unexpected trailing observation {row}");
        verdict = ExitCode::FAILURE;
    }
    verdict
}

fn main() -> ExitCode {
    match env::args().nth(1).as_deref() {
        Some("inputs") => {
            emit_inputs(&mut io::stdout().lock()).unwrap();
            ExitCode::SUCCESS
        }
        Some("check") => {
            let mut observations = String::new();
            io::stdin().read_to_string(&mut observations).unwrap();
            check_observations(&observations, &mut io::stderr().lock())
        }
        _ => panic!("expected inputs or check"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_exact_little_endian_pcm16_windows_for_all_four_cases() {
        let mut bytes = Vec::new();
        emit_inputs(&mut bytes).unwrap();
        assert_eq!(bytes.len(), 40);
        let decoded: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        let expected: [i16; 20] = [
            -39, 40, -40, 40, -40,
            -40, 40, -40, 40, -40,
            -41, 40, -40, 40, -40,
            i16::MIN, 0, 0, 0, 0,
        ];
        assert_eq!(decoded, expected);
        // Verify i16::MIN encoding in the fourth case.
        assert_eq!(&bytes[30..32], &[0x00, 0x80]);
    }

    #[test]
    #[should_panic]
    fn check_cases_rejects_inconsistent_threshold_expectation() {
        check_cases(&[([-40, 40, -40, 40, -40], 200, true)]);
    }

    #[test]
    fn accepts_exact_observations_and_rejects_every_fault_missing_and_trailing_row() {
        let valid = "[[0,0],[]]\n[[0,0],[]]\n[[0,4],[]]\n[[0,4],[]]\n";
        let mut err = Vec::new();
        assert_eq!(check_observations(valid, &mut err), ExitCode::SUCCESS);
        assert!(err.is_empty());

        for (lines, expected_err) in [
            (
                "[[0,4],[]]\n[[0,0],[]]\n[[0,4],[]]\n[[0,4],[]]\n",
                "sum=199: expected [[0,0],[]], observed [[0,4],[]]\n",
            ),
            (
                "[[0,0],[]]\n[[0,4],[]]\n[[0,4],[]]\n[[0,4],[]]\n",
                "sum=200: expected [[0,0],[]], observed [[0,4],[]]\n",
            ),
            (
                "[[0,0],[]]\n[[0,0],[]]\n[[0,0],[]]\n[[0,4],[]]\n",
                "sum=201: expected [[0,4],[]], observed [[0,0],[]]\n",
            ),
            (
                "[[0,0],[]]\n[[0,0],[]]\n[[0,4],[]]\n[[0,0],[]]\n",
                "sum=32768: expected [[0,4],[]], observed [[0,0],[]]\n",
            ),
            (
                "[[0,0],[]]\n[[0,0],[]]\n[[0,4],[]]\n",
                "sum=32768: expected [[0,4],[]], observed <missing>\n",
            ),
            (
                "[[0,0],[]]\n[[0,0],[]]\n[[0,4],[]]\n[[0,4],[]]\n[[0,0],[]]\n",
                "unexpected trailing observation [[0,0],[]]\n",
            ),
        ] {
            let mut err = Vec::new();
            assert_eq!(check_observations(lines, &mut err), ExitCode::FAILURE);
            assert_eq!(String::from_utf8(err).unwrap(), expected_err);
        }
    }
}
