//! Second derivatives of detection: of the pooled probability with two bands at
//! exactly 1, and of one band's probability by its excitations at tiny values.
//! See "torch2fmodel gives NaN Hessians of the pooled detection probability" and
//! "torch2fmodel gets later derivatives wrong" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "04e74df0c82285eaf7f1665dd0ea577a31ecd4bd17a4b7df657c2e49cf7e52cb";
const RECIPE: &str = "pooled-detection-recipe-v2";
const OBSERVATION: &str = "pooled-detection-observation-v2";

/// The probability of the 107 bands that are not at 1, in the `pool_detection` case.
const OTHER: f64 = 0.01;
/// The release whose wrong results we measured.
/// Leave this and `known_failure` alone when the pin moves: every later release must be right.
const WRONG_VERSION: &str = "0.9.6";
/// Relative. Measured errors come within 2e-15, from the order of the 107 multiplications.
const TOLERANCE: f64 = 1e-12;

type Matrix = [[f64; 2]; 2];

/// Reference and test excitation of one band. The first three are inside the
/// range torch2fmodel documents (1e-150 and above), the last two below it.
const TINY: [[f64; 2]; 5] = [
    [1e-150, 1e-20],
    [1e-20, 1e-150],
    [1e-150, 1e20],
    [1e-300, 1e20],
    [2.3e-308, 1e-20],
];
/// How we take each Hessian, in the order of the masks below.
const METHODS: [&str; 5] = [
    "two autograd.grad calls",
    "forward over forward",
    "forward over reverse",
    "reverse over forward",
    "reverse over reverse",
];
/// Relative. Allows for the rounding of the logarithm raised to the sixth power.
const TINY_TOLERANCE: f64 = 1e-10;

/// Which entries are NaN, per pair of `TINY` and method. `N` marks NaN among
/// the entries [0][0], [0][1], [1][0] and [1][1].
type Masks = [[&'static str; 5]; 5];
const NONE: [&str; 5] = ["....", "....", "....", "....", "...."];
/// The documented limit. A later release may return NaN or the right value here.
const LIMIT: Masks = [
    NONE,
    NONE,
    NONE,
    ["....", "....", "N.N.", "N.N.", "...."],
    ["NN..", "NNN.", "N.N.", "NNNN", "NNN."],
];
/// What 0.9.6 returns. Every entry without an `N` is right.
const TINY_0_9_6: Masks = [
    ["....", "....", "....", "NNNN", "...."],
    NONE,
    ["....", "N...", "....", "NNNN", "...."],
    ["NN..", "NNN.", "N.N.", "NNNN", "NN.."],
    ["NN..", "NNN.", "N.N.", "NNNN", "NNN."],
];

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Hessians {
    forward_over_forward: Vec<Vec<F64Obs>>,
    forward_over_reverse: Vec<Vec<F64Obs>>,
    reverse_over_forward: Vec<Vec<F64Obs>>,
    reverse_over_reverse: Vec<Vec<F64Obs>>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Case {
    pc: F64Obs,
    hessians: Hessians,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Tiny {
    two_grad_calls: Vec<Vec<F64Obs>>,
    forward_over_forward: Vec<Vec<F64Obs>>,
    forward_over_reverse: Vec<Vec<F64Obs>>,
    reverse_over_forward: Vec<Vec<F64Obs>>,
    reverse_over_reverse: Vec<Vec<F64Obs>>,
}

impl Tiny {
    fn by_method(&self) -> [&Vec<Vec<F64Obs>>; 5] {
        [
            &self.two_grad_calls,
            &self.forward_over_forward,
            &self.forward_over_reverse,
            &self.reverse_over_forward,
            &self.reverse_over_reverse,
        ]
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    pooled: Case,
    detected: Case,
    tiny: Vec<Tiny>,
}

/// Bands 3 and 7 are detected with probability 1. `pooled` passes that
/// probability to `pool_detection`. `detected` calls `mcgill_detection`, where
/// an excitation 60 dB below the reference gives it.
pub(super) fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": RECIPE,
        "bands": [3, 7],
        "probability": { "bands": [1.0, 1.0], "other": OTHER },
        "excitation": { "bands": [1.0, 1.0], "reference": 1e6 },
        "tiny": TINY
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// pc = 1 - (1 - p3) (1 - p7) rest, so only the cross derivatives are nonzero, at -rest.
fn pooled_hessian() -> Matrix {
    let rest = (0..107).fold(1.0, |product, _| product * (1.0 - OTHER));
    [[0.0, -rest], [-rest, 0.0]]
}

/// From 1100 on, 0.5^x and its derivatives are zero in binary64. Here x exceeds 1e6.
const DETECTED_HESSIAN: Matrix = [[0.0; 2]; 2];

/// The exact Hessian of one band's probability by (reference r, test t).
///
/// With both levels below 0 dB the sensitivity is 1e30, the exponent x is
/// (L/1e30)^n with L = 10 log10(r/t), n = 4 when r > t and 6 otherwise, and
/// 1 - 0.5^x is x ln 2 to far more than binary64. A test of 1e20 saturates the
/// probability at 1, where every derivative is zero. We divide by r and t one
/// at a time, because their product underflows.
fn tiny_hessian([r, t]: [f64; 2]) -> Matrix {
    if t >= 1e20 {
        return [[0.0; 2]; 2];
    }
    let k = 10.0 / std::f64::consts::LN_10;
    let level = k * (r.ln() - t.ln());
    let n: i32 = if r > t { 4 } else { 6 };
    let m = f64::from(n - 1);
    let c = std::f64::consts::LN_2 * f64::from(n) * level.powi(n - 2) * k / 1e30_f64.powi(n);
    let mixed = -c * m * k / r / t;
    [
        [c * (m * k - level) / r / r, mixed],
        [mixed, c * (m * k + level) / t / t],
    ]
}

fn check_tiny(tiny: &[Tiny], known: bool) -> Result<(), String> {
    if tiny.len() != TINY.len() {
        return Err(format!("tiny: expected {} excitation pairs", TINY.len()));
    }
    for (p, (case, pair)) in tiny.iter().zip(TINY).enumerate() {
        let right = tiny_hessian(pair);
        for (m, (observed, method)) in case.by_method().into_iter().zip(METHODS).enumerate() {
            let label = format!("excitations {:e} and {:e}, {method}", pair[0], pair[1]);
            if observed.len() != 2 || observed.iter().any(|row| row.len() != 2) {
                return Err(format!("{label}: expected a 2 by 2 matrix"));
            }
            let mask = if known { TINY_0_9_6 } else { LIMIT }[p][m].as_bytes();
            for (e, entry) in observed.iter().flatten().enumerate() {
                let (value, want) = (entry.decode(&label)?, right[e / 2][e % 2]);
                let is_right = value == want
                    || (want.is_finite() && (value - want).abs() <= TINY_TOLERANCE * want.abs());
                let ok = match (mask[e] == b'N', known) {
                    (true, true) => value.is_nan(),
                    (true, false) => value.is_nan() || is_right,
                    (false, _) => is_right,
                };
                if !ok {
                    return Err(format!(
                        "{label}: the right value at [{}][{}] is {want}, observed {value}",
                        e / 2,
                        e % 2
                    ));
                }
            }
        }
    }
    Ok(())
}

/// What 0.9.6 returns in the two wrong orders. `None` means right.
struct Wrong {
    forward_over_forward: Option<Matrix>,
    reverse_over_forward: Matrix,
}

fn known_failure() -> (Wrong, Wrong) {
    let nan = [[f64::NAN; 2]; 2];
    let [first_row, _] = pooled_hessian();
    (
        Wrong {
            forward_over_forward: Some([first_row, [0.0; 2]]),
            reverse_over_forward: nan,
        },
        Wrong {
            forward_over_forward: None,
            reverse_over_forward: nan,
        },
    )
}

fn matches(label: &str, observed: &[Vec<F64Obs>], expected: &Matrix) -> Result<(), String> {
    if observed.len() != 2 || observed.iter().any(|row| row.len() != 2) {
        return Err(format!("{label}: expected a 2 by 2 matrix"));
    }
    for (i, (row, wanted)) in observed.iter().zip(expected).enumerate() {
        for (j, (entry, &want)) in row.iter().zip(wanted).enumerate() {
            let value = if entry.kind == "nan" {
                f64::NAN
            } else {
                entry.decode(label)?
            };
            // A zero must be zero, of either sign. NaN matches only an expected NaN.
            let close =
                (value - want).abs() <= TOLERANCE * want.abs() || (value.is_nan() && want.is_nan());
            if !close {
                return Err(format!(
                    "{label}: expected {want} at [{i}][{j}], observed {value}"
                ));
            }
        }
    }
    Ok(())
}

fn check_case(
    name: &str,
    case: &Case,
    right: &Matrix,
    wrong: Option<&Wrong>,
) -> Result<(), String> {
    if case.pc.decode("pc")? != 1.0 {
        return Err(format!("{name} pc: expected 1"));
    }
    let h = &case.hessians;
    let forward = wrong.and_then(|w| w.forward_over_forward.as_ref());
    let reverse = wrong.map(|w| &w.reverse_over_forward);
    for (order, observed, wrong) in [
        ("forward over reverse", &h.forward_over_reverse, None),
        ("reverse over reverse", &h.reverse_over_reverse, None),
        ("forward over forward", &h.forward_over_forward, forward),
        ("reverse over forward", &h.reverse_over_forward, reverse),
    ] {
        let label = format!("{name} {order}");
        match wrong {
            Some(wrong) => {
                if matches(&label, observed, right).is_ok() {
                    return Err(format!("{label}: no longer shows its known failure"));
                }
                matches(&format!("{label}, known failure"), observed, wrong)?;
            }
            None => matches(&label, observed, right)?,
        }
    }
    Ok(())
}

fn verdict(version: &str, pooled: &Case, detected: &Case, tiny: &[Tiny]) -> Result<String, String> {
    let known = (version == WRONG_VERSION).then(known_failure);
    let (wrong_pooled, wrong_detected) = known.as_ref().map(|(p, d)| (p, d)).unzip();
    check_case("pool_detection", pooled, &pooled_hessian(), wrong_pooled)?;
    check_case(
        "mcgill_detection",
        detected,
        &DETECTED_HESSIAN,
        wrong_detected,
    )?;
    check_tiny(tiny, known.is_some())?;
    Ok(if known.is_some() {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: wrong Hessians of detection at a band probability of 1 and at tiny excitations"
        )
    } else {
        format!(
            "PASS torch2fmodel {version}, Hessians of detection, with NaN allowed only at the documented limit below 1e-150"
        )
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err("pooled-check requires the pinned release wheel and observer".into());
    }
    let obs: Observation = records::decode(buf.as_bytes())
        .map_err(|e| format!("invalid pooled-detection observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!(
            "expected {OBSERVATION} and pooled-detection recipe {sha}"
        ));
    }
    if obs.python.is_empty() || obs.torch.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(
        &obs.torch2fmodel_version,
        None,
        None,
        &resolve_cli_provenance(opts)?,
        PinPolicy::PooledRelease,
    )?;
    let result = verdict(
        &obs.torch2fmodel_version,
        &obs.pooled,
        &obs.detected,
        &obs.tiny,
    )?;
    Ok(format!(
        "{result}\non wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}",
        obs.python, obs.torch
    ))
}

/// The right tiny-excitation Hessians, with NaN wherever `masks` marks it.
fn tiny_with(masks: Masks) -> Vec<Tiny> {
    TINY.iter()
        .zip(masks)
        .map(|(&pair, masks)| {
            let right = tiny_hessian(pair);
            let [a, b, c, d, e] = masks.map(|mask| {
                let mask = mask.as_bytes();
                (0..2)
                    .map(|i| {
                        (0..2)
                            .map(|j| {
                                let nan = mask[2 * i + j] == b'N';
                                F64Obs::from_f64(if nan { f64::NAN } else { right[i][j] })
                            })
                            .collect()
                    })
                    .collect::<Vec<Vec<_>>>()
            });
            Tiny {
                two_grad_calls: a,
                forward_over_forward: b,
                forward_over_reverse: c,
                reverse_over_forward: d,
                reverse_over_reverse: e,
            }
        })
        .collect()
}

/// Plant the known wrong results on a later release, right results on 0.9.6, a
/// lost cross derivative and wrong values at tiny excitations. Require each
/// rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let encode = |m: &Matrix| -> Vec<Vec<F64Obs>> {
        m.iter()
            .map(|row| row.iter().map(|&x| F64Obs::from_f64(x)).collect())
            .collect()
    };
    let case = |right: &Matrix, wrong: Option<&Wrong>| Case {
        pc: F64Obs::from_f64(1.0),
        hessians: Hessians {
            forward_over_forward: encode(
                wrong
                    .and_then(|w| w.forward_over_forward.as_ref())
                    .unwrap_or(right),
            ),
            forward_over_reverse: encode(right),
            reverse_over_forward: encode(wrong.map_or(right, |w| &w.reverse_over_forward)),
            reverse_over_reverse: encode(right),
        },
    };
    let (wrong_pooled, wrong_detected) = known_failure();
    let good = [case(&pooled_hessian(), None), case(&DETECTED_HESSIAN, None)];
    let wrong = [
        case(&pooled_hessian(), Some(&wrong_pooled)),
        case(&DETECTED_HESSIAN, Some(&wrong_detected)),
    ];
    let (right, limit, old) = (
        tiny_with([NONE; 5]),
        tiny_with(LIMIT),
        tiny_with(TINY_0_9_6),
    );
    for tiny in [&right, &limit] {
        if !verdict("0.9.7", &good[0], &good[1], tiny)?.starts_with("PASS") {
            return Err("the right Hessians did not pass".into());
        }
    }
    if !verdict(WRONG_VERSION, &wrong[0], &wrong[1], &old)?.starts_with("KNOWN FAILURE") {
        return Err("the known wrong Hessians were not reported as a known failure".into());
    }
    let detached = case(&DETECTED_HESSIAN, None);
    let planted = [
        (
            "a later release with the old pooling",
            "0.9.7",
            &wrong[0],
            &good[1],
            "pool_detection forward over forward:",
        ),
        (
            "a later release with a NaN in the caller",
            "0.9.7",
            &good[0],
            &wrong[1],
            "mcgill_detection reverse over forward:",
        ),
        (
            "a later release that detaches the pooled probability",
            "0.9.7",
            &detached,
            &good[1],
            "pool_detection forward over reverse:",
        ),
        (
            "0.9.6 with right Hessians",
            WRONG_VERSION,
            &good[0],
            &good[1],
            "pool_detection forward over forward: no longer",
        ),
    ];
    for (name, version, pooled, detected, reason) in &planted {
        let tiny = if *version == WRONG_VERSION {
            &old
        } else {
            &limit
        };
        match verdict(version, pooled, detected, tiny) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with(*reason) => println!("rejected {name}"),
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    // The mixed derivative that reverse mode after forward gets right at the
    // limit, the same zeroed, and a slightly wrong value inside the range.
    let mut wrong_at_limit = limit.clone();
    wrong_at_limit[4].forward_over_reverse[0][1] = F64Obs::from_f64(-1.2e164);
    let mut zero_at_limit = limit.clone();
    zero_at_limit[4].two_grad_calls[0][0] = F64Obs::from_f64(0.0);
    let mut wrong_in_range = limit.clone();
    wrong_in_range[0].two_grad_calls[0][1] = F64Obs::from_f64(-112_018.0);
    let mut nan_in_range = limit.clone();
    nan_in_range[0].reverse_over_forward[0][0] = F64Obs::from_f64(f64::NAN);
    let planted_tiny = [
        (
            "a finite wrong value at the limit",
            &wrong_at_limit,
            "excitations 2.3e-308",
        ),
        (
            "a zero for an infinite value",
            &zero_at_limit,
            "excitations 2.3e-308",
        ),
        (
            "a finite wrong value in range",
            &wrong_in_range,
            "excitations 1e-150",
        ),
        ("a NaN in range", &nan_in_range, "excitations 1e-150"),
    ];
    for (name, tiny, reason) in &planted_tiny {
        match verdict("0.9.7", &good[0], &good[1], tiny) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with(*reason) => println!("rejected {name}"),
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    Ok(planted.len() + planted_tiny.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 8);
    }

    /// Values printed by two `autograd.grad` calls on 0.9.6 and on the fixed
    /// branch (CPU, PyTorch 2.13.0), so the closed form is not its own witness.
    #[test]
    fn closed_form_matches_measured_values() {
        let measured = [
            (0, 0, 0, 6.818238051506393e136),
            (0, 0, 1, -112018.24070240167),
            (0, 1, 1, -6.59420157010159e-124),
            (1, 0, 0, -2.6189384088294092e-70),
            (1, 0, 1, -2.6513193065657215e58),
            (1, 1, 1, 2.6719647949607236e190),
            (4, 1, 0, -1.1672776967758408e164),
            (4, 1, 1, -3.5294197717873294e-122),
        ];
        for (pair, i, j, value) in measured {
            let want = tiny_hessian(TINY[pair])[i][j];
            assert!(
                (value - want).abs() <= TINY_TOLERANCE * want.abs(),
                "pair {pair} [{i}][{j}]: {want} against {value}"
            );
        }
        assert_eq!(tiny_hessian(TINY[4])[0][0], f64::INFINITY);
    }
}
