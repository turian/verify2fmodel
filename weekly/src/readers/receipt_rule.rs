//! A receipt is accepted when its bytes are the compact sorted encoding, in
//! Python's `json.dumps` form, of an object that meets the field rules below,
//! and a supplied digest line names exactly those bytes.
use super::candidate::{PINNED_HISTORICAL_PRODUCT_SHA, PINNED_OBSERVER_SHA, sha256_hex};
use super::receipt::{
    MCGILL_FILES, PINNED_MANIFEST_SHA256, PINNED_MCGILL_SHA256, verify_release_receipt_bytes,
};
use super::source::{DEFAULT_HUB_DATASET, EXPLICIT_ZENODO_SOURCE};
use arbitrary::Unstructured;
use serde_json::{Map, Value, json};

#[derive(Clone, Copy, Debug)]
pub enum Planted {
    /// Accept any encoding of an acceptable object.
    AnyEncoding,
    /// Read the digest line with `str::lines`, which drops a carriage return.
    CarriageReturn,
    /// Do not relate the condition maxima to the overall maximum.
    UnrelatedMaxima,
    /// Forget that a token may start an absolute or home-relative path.
    PathToken,
    /// Require only that the total covers the replay, as the reader once did.
    TotalCoversReplay,
}

pub const PLANTED: &[Planted] = &[
    Planted::AnyEncoding,
    Planted::CarriageReturn,
    Planted::UnrelatedMaxima,
    Planted::PathToken,
    Planted::TotalCoversReplay,
];

macro_rules! archived {
    ($version:literal) => {
        (
            include_str!(concat!(
                "../../../results/torch2fmodel/",
                $version,
                "/odaq.json"
            )),
            include_str!(concat!(
                "../../../results/torch2fmodel/",
                $version,
                "/odaq.sha256"
            )),
        )
    };
}

const ARCHIVED: [(&str, &str); 9] = [
    archived!("0.9.2"),
    archived!("0.9.3"),
    archived!("0.9.4"),
    archived!("0.9.5"),
    archived!("0.9.6"),
    archived!("0.9.7"),
    archived!("0.9.8"),
    archived!("0.9.9"),
    archived!("0.9.10"),
];
const CONDITIONS: [(&str, u64); 6] = [
    ("DE", 70),
    ("LP", 28),
    ("PE", 28),
    ("SH", 28),
    ("TM", 28),
    ("UN", 28),
];
const LIMITS: [(&str, f64); 4] = [
    ("avg_mod_diff_1b", 1e-8),
    ("adb_b", 1e-9),
    ("raw", 4e-8),
    ("clipped", 4e-8),
];
const OPTIONAL: [&str; 5] = [
    "artifact_digest",
    "artifact_id",
    "qualification_verifier_sha",
    "run_attempt",
    "run_id",
];
const MARKERS: [&str; 41] = [
    "/home/",
    "/users/",
    "/tmp/",
    "/var/folders/",
    "/var/tmp/",
    "/private/tmp/",
    "/private/var/",
    "/root/",
    "/dev/shm/",
    "/volumes/",
    "/mnt/",
    "/media/",
    "/srv/",
    "/opt/",
    "/etc/",
    "/proc/",
    "/sys/",
    "/run/",
    "/runner/",
    "/work/",
    "/workspace/",
    "/workspaces/",
    "/github/",
    "/data/",
    "/scratch/",
    "~/",
    "~\\",
    "file://",
    "$home",
    "${home}",
    "$tmpdir",
    "${tmpdir}",
    "$user",
    "${user}",
    "%userprofile%",
    "%temp%",
    "%tmp%",
    "%appdata%",
    "\\users\\",
    "\\temp\\",
    "\\appdata\\",
];

/// Index of the first release recorded under the current product pin.
const SEEDS: usize = 3;
/// Index of the first release recorded under the current observer pin too.
const CURRENT: usize = 7;

/// The reader takes receipts for its own pins only, so it refuses releases
/// 0.9.2 to 0.9.8. The rule must give the same verdict on each. With the observer pin
/// replaced, both must accept every release from `SEEDS` on.
pub fn archived_receipts_get_the_expected_verdict() {
    for (release, (receipt, digest)) in ARCHIVED.into_iter().enumerate() {
        let case = Case {
            bytes: receipt.into(),
            digest: Some(digest.into()),
            name: Some("odaq.json"),
        };
        let current = release >= CURRENT;
        assert_eq!(
            (case.observe(), case.expected(None)),
            (current, current),
            "archived receipt {release} (reader, rule)"
        );
        let mut repinned: Value = serde_json::from_str(receipt).expect("archived receipt");
        repinned["observer_sha"] = PINNED_OBSERVER_SHA.into();
        let bytes = (encode(&repinned) + "\n").into_bytes();
        let case = Case {
            digest: Some(format!("{}  odaq.json\n", sha256_hex(&bytes))),
            bytes,
            name: Some("odaq.json"),
        };
        let seeds = release >= SEEDS;
        assert_eq!(
            (case.observe(), case.expected(None)),
            (seeds, seeds),
            "archived receipt {release} under the current observer pin (reader, rule)"
        );
    }
}

#[derive(Debug)]
pub struct Case {
    bytes: Vec<u8>,
    digest: Option<String>,
    name: Option<&'static str>,
}

impl Case {
    pub fn observe(&self) -> bool {
        verify_release_receipt_bytes(&self.bytes, self.digest.as_deref(), self.name).is_ok()
    }

    pub fn expected(&self, planted: Option<Planted>) -> bool {
        let digest_holds = self.digest.as_deref().is_none_or(|text| {
            let line = match planted {
                Some(Planted::CarriageReturn) => text.lines().next(),
                _ => text
                    .strip_suffix('\n')
                    .filter(|l| !l.contains(['\r', '\n'])),
            };
            line.and_then(|l| l.strip_prefix(&sha256_hex(&self.bytes)))
                .and_then(|l| l.strip_prefix("  "))
                .is_some_and(|name| !name.is_empty() && self.name.is_none_or(|n| n == name))
        });
        // A repeated member collapses on parsing, so its bytes cannot re-encode.
        let Ok(value) = serde_json::from_slice::<Value>(&self.bytes) else {
            return false;
        };
        let encoded = matches!(planted, Some(Planted::AnyEncoding))
            || encode(&value) + "\n" == String::from_utf8_lossy(&self.bytes);
        digest_holds && encoded && receipt_holds(&value, planted).is_some()
    }
}

/// Python's `json.dumps(sort_keys=True, separators=(",", ":"))`, for printable
/// ASCII strings. The field rules refuse every other string.
fn encode(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut members: Vec<_> = map.iter().collect();
            members.sort_by_key(|(key, _)| *key);
            let body: Vec<_> = members
                .into_iter()
                .map(|(k, v)| format!("{}:{}", Value::from(k.as_str()), encode(v)))
                .collect();
            format!("{{{}}}", body.join(","))
        }
        Value::Array(items) => {
            format!(
                "[{}]",
                items.iter().map(encode).collect::<Vec<_>>().join(",")
            )
        }
        Value::Number(n) if n.is_f64() => float_repr(n.as_f64().unwrap()),
        other => other.to_string(),
    }
}

/// Python's float `repr`: positional for decimal exponents from -4 to 15.
fn float_repr(x: f64) -> String {
    let scientific = format!("{x:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    if (-4..16).contains(&exponent) {
        let text = x.to_string();
        if text.contains('.') {
            text
        } else {
            text + ".0"
        }
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

fn require(holds: bool) -> Option<()> {
    holds.then_some(())
}

fn exact<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a Map<String, Value>> {
    let map = value.as_object()?;
    require(map.len() == keys.len() && keys.iter().all(|k| map.contains_key(*k)))?;
    Some(map)
}

fn hex(value: &Value, length: usize) -> bool {
    value
        .as_str()
        .is_some_and(|s| s.len() == length && s.chars().all(|c| "0123456789abcdef".contains(c)))
}

fn decimal(part: &str) -> bool {
    !part.is_empty() && part.chars().all(|c| c.is_ascii_digit())
}

// The reader's drive-letter test is implied: splitting at ':' leaves a token
// that starts with '/', and a backslash is refused outright.
fn private(text: &str, planted: Option<Planted>) -> bool {
    let lower = text.to_ascii_lowercase();
    text.contains('\\')
        || MARKERS.iter().any(|m| lower.contains(m))
        || !matches!(planted, Some(Planted::PathToken))
            && text
                .split(|c: char| c.is_whitespace() || "=()[]:,\"';".contains(c))
                .any(|token| token.starts_with('/') || token.starts_with('~'))
}

fn maxima(value: &Value) -> Option<[f64; 4]> {
    let map = exact(value, &LIMITS.map(|(k, _)| k))?;
    let mut found = [0.0; 4];
    for (slot, (field, limit)) in found.iter_mut().zip(LIMITS) {
        *slot = map[field].as_f64()?;
        require(slot.is_sign_positive() && *slot <= limit)?;
    }
    Some(found)
}

fn receipt_holds(value: &Value, planted: Option<Planted>) -> Option<()> {
    let top = exact(
        value,
        &[
            "budgets",
            "candidate",
            "distinct_pcm_pairs",
            "historical_product_sha",
            "manifest_sha256",
            "maximum_absolute_error_between_cpu_modes",
            "maximum_absolute_error_between_cpu_modes_by_condition",
            "maximum_absolute_error_from_original",
            "maximum_absolute_error_from_original_by_condition",
            "mcgill",
            "observer_sha",
            "odaq_source",
            "profile",
            "references",
            "retained_frames",
            "runtime",
            "schema_version",
            "source_sha",
            "study",
            "timings_s",
            "trials",
            "trials_by_condition",
            "verdict",
            "verifier_sha",
        ],
    )?;
    for (field, count) in [
        ("schema_version", 2),
        ("trials", 210),
        ("distinct_pcm_pairs", 194),
        ("references", 22),
        ("retained_frames", 121_191),
    ] {
        require(top[field].as_u64() == Some(count))?;
    }
    for (field, text) in [
        ("profile", "mcgill-v1r0-basic"),
        ("study", "ODAQ-v1-BSU-full"),
        ("verdict", "PASS"),
        ("observer_sha", PINNED_OBSERVER_SHA),
        ("historical_product_sha", PINNED_HISTORICAL_PRODUCT_SHA),
        ("manifest_sha256", PINNED_MANIFEST_SHA256),
    ] {
        require(top[field].as_str() == Some(text))?;
    }
    require(hex(&top["verifier_sha"], 40) && hex(&top["source_sha"], 40))?;

    let candidate = top["candidate"].as_object()?;
    let required = [
        "distribution",
        "mode",
        "repository",
        "sdist_filename",
        "sdist_sha256",
        "source_sha",
        "verifier_sha",
        "version",
        "wheel_filename",
        "wheel_sha256",
    ];
    require(required.iter().all(|k| candidate.contains_key(*k)))?;
    require(
        candidate
            .keys()
            .all(|k| required.contains(&&**k) || OPTIONAL.contains(&&**k)),
    )?;
    let version = candidate["version"].as_str()?;
    let parts: Vec<_> = version.split('.').collect();
    require(
        parts.len() == 3
            && parts
                .iter()
                .all(|p| decimal(p) && (*p == "0" || !p.starts_with('0'))),
    )?;
    require(
        candidate["repository"] == "turian/torch2fmodel"
            && candidate["distribution"] == "torch2fmodel"
            && (candidate["mode"] == "public" || candidate["mode"] == "private")
            && candidate["source_sha"] == top["source_sha"]
            && candidate["verifier_sha"] == top["verifier_sha"]
            && candidate["wheel_filename"] == format!("torch2fmodel-{version}-py3-none-any.whl")
            && candidate["sdist_filename"] == format!("torch2fmodel-{version}.tar.gz")
            && hex(&candidate["wheel_sha256"], 64)
            && hex(&candidate["sdist_sha256"], 64),
    )?;
    for field in ["run_id", "run_attempt", "artifact_id"] {
        if let Some(id) = candidate.get(field) {
            let id = id.as_str()?;
            require(decimal(id) && !id.starts_with('0'))?;
        }
    }
    if let Some(digest) = candidate.get("artifact_digest") {
        let digest = digest.as_str()?;
        require(hex(
            &digest.strip_prefix("sha256:").unwrap_or(digest).into(),
            64,
        ))?;
    }
    require(
        candidate
            .get("qualification_verifier_sha")
            .is_none_or(|s| hex(s, 40)),
    )?;

    let odaq = exact(
        &top["odaq_source"],
        &["dataset", "manifest_sha256", "revision"],
    )?;
    let (dataset, revision) = (odaq["dataset"].as_str()?, &odaq["revision"]);
    require(
        odaq["manifest_sha256"] == PINNED_MANIFEST_SHA256
            && ((dataset == DEFAULT_HUB_DATASET && hex(revision, 40))
                || (dataset == EXPLICIT_ZENODO_SOURCE && *revision == EXPLICIT_ZENODO_SOURCE)
                || (dataset == "unknown" && *revision == "unknown")),
    )?;

    // Saved answers name the CPU of the run that computed them.
    let answered = !top["mcgill"]["answers_sha256"].is_null();
    let mcgill = exact(
        &top["mcgill"],
        if answered {
            &[
                "answers_cpu_model",
                "answers_sha256",
                "archive_sha256",
                "files_sha256",
                "fresh_pairs",
                "provenance",
                "reused_pairs",
            ]
        } else {
            &[
                "answers_sha256",
                "archive_sha256",
                "fresh_pairs",
                "provenance",
                "reused_pairs",
            ]
        },
    )?;
    // They also name every file that they depend on.
    if answered {
        let files = exact(&mcgill["files_sha256"], &MCGILL_FILES.map(|(name, _)| name))?;
        require(MCGILL_FILES.iter().all(|&(name, digest)| files[name] == digest))?;
    }
    let pairs = (
        mcgill["fresh_pairs"].as_u64()?,
        mcgill["reused_pairs"].as_u64()?,
    );
    let answers = &mcgill["answers_sha256"];
    require(
        mcgill["archive_sha256"] == PINNED_MCGILL_SHA256
            && ((mcgill["provenance"] == "fresh"
                && pairs == (194, 0)
                && (answers.is_null() || hex(answers, 64)))
                || (mcgill["provenance"] == "reused" && pairs == (4, 190) && hex(answers, 64))),
    )?;

    let runtime = exact(
        &top["runtime"],
        &[
            "arch",
            "cpu_cores",
            "cpu_model",
            "ffmpeg",
            "mcgill_archive_sha256",
            "observer_revision",
            "octave",
            "os",
            "python",
            "thread_limits",
            "torch",
            "workers",
        ],
    )?;
    require([4, 16, 24, 32].contains(&runtime["workers"].as_u64()?))?;
    require(runtime["cpu_cores"].as_u64()? > 0)?;
    require(
        runtime["mcgill_archive_sha256"] == PINNED_MCGILL_SHA256
            && runtime["observer_revision"] == top["historical_product_sha"]
            && runtime["thread_limits"]
                == json!({"MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}),
    )?;
    let answers_cpu = answered.then(|| (&mcgill["answers_cpu_model"], 128));
    require(answers_cpu.is_none_or(|(cpu, _)| {
        mcgill["provenance"] == "reused" || *cpu == runtime["cpu_model"]
    }))?;
    for (value, longest) in [
        (&runtime["python"], 64),
        (&runtime["torch"], 64),
        (&runtime["octave"], 256),
        (&runtime["ffmpeg"], 256),
        (&runtime["cpu_model"], 128),
        (&runtime["os"], 64),
        (&runtime["arch"], 64),
    ]
    .into_iter()
    .chain(answers_cpu)
    {
        let text = value.as_str()?;
        require(
            !text.is_empty()
                && text.len() <= longest
                && !text.starts_with(' ')
                && !text.ends_with(' ')
                && text.chars().all(|c| (' '..='~').contains(&c))
                && !private(text, planted),
        )?;
    }

    let by_condition = exact(&top["trials_by_condition"], &CONDITIONS.map(|(k, _)| k))?;
    require(
        CONDITIONS
            .iter()
            .all(|&(k, n)| by_condition[k].as_u64() == Some(n)),
    )?;
    let budgets = exact(&top["budgets"], &LIMITS.map(|(k, _)| k))?;
    require(
        LIMITS
            .iter()
            .all(|&(k, limit)| budgets[k].is_f64() && budgets[k].as_f64() == Some(limit)),
    )?;
    for name in [
        "maximum_absolute_error_from_original",
        "maximum_absolute_error_between_cpu_modes",
    ] {
        let overall = maxima(&top[name])?;
        let groups = exact(
            &top[&format!("{name}_by_condition")],
            &CONDITIONS.map(|(k, _)| k),
        )?;
        let mut peaks = [0.0_f64; 4];
        for group in groups.values() {
            for (peak, found) in peaks.iter_mut().zip(maxima(group)?) {
                *peak = peak.max(found);
            }
        }
        require(matches!(planted, Some(Planted::UnrelatedMaxima)) || peaks == overall)?;
    }

    let timings = exact(
        &top["timings_s"],
        &[
            "acquire_s",
            "cpu_s",
            "mcgill_s",
            "replay_s",
            "setup_s",
            "total_s",
        ],
    )?;
    require(
        timings
            .values()
            .all(|t| t.as_f64().is_some_and(f64::is_sign_positive)),
    )?;
    let seconds = |names: &[&str]| -> Option<f64> { names.iter().map(|k| timings[*k].as_f64()).sum() };
    let (total, replay) = (seconds(&["total_s"])?, seconds(&["replay_s"])?);
    if matches!(planted, Some(Planted::TotalCoversReplay)) {
        return require(total + 1e-6 >= replay);
    }
    // The parts fill the total, and both scoring phases happen inside the replay.
    require(
        (total - seconds(&["setup_s", "acquire_s", "replay_s"])?).abs() <= 1e-5
            && seconds(&["cpu_s", "mcgill_s"])? <= replay + 1e-5,
    )
}

fn pick(u: &mut Unstructured, count: usize) -> usize {
    usize::from(u.arbitrary::<u16>().unwrap_or(0)) % count
}

fn choose<T: Copy>(u: &mut Unstructured, items: &[T]) -> T {
    items[pick(u, items.len())]
}

/// Characters that reach the runtime-string, hexadecimal and version rules.
const CHARS: [char; 24] = [
    'a', 'f', 'g', 'z', 'A', 'C', '0', '1', '9', ' ', '.', '-', '_', '/', '\\', ':', '~', '=', '$',
    '\r', '\n', '\t', '\u{7f}', 'é',
];

fn text(u: &mut Unstructured, old: &str) -> String {
    let mut chars: Vec<char> = old.chars().collect();
    let at = pick(u, chars.len() + 1);
    match pick(u, 8) {
        0 => chars.insert(at, choose(u, &CHARS)),
        1 if at < chars.len() => drop(chars.remove(at)),
        2 if at < chars.len() => chars[at] = choose(u, &CHARS),
        3 => return old.to_ascii_uppercase(),
        4 => return choose(u, &MARKERS).to_owned() + old,
        5 => {
            return format!(
                "{old} {}",
                choose(u, &["c:/x", "/x", "~x", "x=/y", "a/b", "1:/"])
            );
        }
        6 => return "a".repeat(choose(u, &[1, 39, 40, 41, 63, 64, 65, 128, 129, 256, 257])),
        _ => return choose(u, &["", "0", "1", "01", "0.9.7", "1.0", "unknown", "PASS"]).into(),
    }
    chars.into_iter().collect()
}

fn leaf(u: &mut Unstructured, old: &Value) -> Value {
    if pick(u, 3) == 0 {
        return choose(
            u,
            &[
                &json!(null),
                &json!(true),
                &json!(0),
                &json!(1),
                &json!(-1),
                &json!(4),
                &json!(16),
                &json!(17),
                &json!(194),
                &json!(190),
                &json!(210.0),
                &json!(0.0),
                &json!(-0.0),
                &json!(1e-9),
                &json!(1e-8),
                &json!(4e-8),
                &json!(5e-8),
                &json!(1e-5),
                &json!(1e16),
                &json!(u64::MAX),
                &json!(""),
                &json!("fresh"),
                &json!("reused"),
                &json!("private"),
                &json!({}),
                &json!([]),
            ],
        )
        .clone();
    }
    match old {
        Value::String(s) => text(u, s).into(),
        Value::Number(n) => {
            if let Some(i) = n.as_u64() {
                let near = [i.saturating_add(1), i.saturating_sub(1)];
                [json!(near[0]), json!(near[1]), json!(i as f64)][pick(u, 3)].clone()
            } else {
                let x = n.as_f64().unwrap();
                json!(choose(
                    u,
                    &[x.next_up(), x.next_down(), -x, x * 2.0, x / 1e3, x * 1e18]
                ))
            }
        }
        other => other.clone(),
    }
}

/// An edit may meet the `u64::MAX` it inserted earlier. libFuzzer builds check
/// overflow, and random cases seldom get there.
pub fn editing_the_largest_integer_does_not_overflow() {
    // Skip the replacement list, then take the first neighbor of the old value.
    let edited = leaf(&mut Unstructured::new(&[1, 0, 0, 0]), &json!(u64::MAX));
    assert_eq!(edited, json!(u64::MAX));
}

fn pointers(value: &Value, at: &str, found: &mut Vec<String>) {
    found.push(at.to_owned());
    for (name, child) in value.as_object().into_iter().flatten() {
        pointers(child, &format!("{at}/{name}"), found);
    }
}

fn edit(u: &mut Unstructured, receipt: &mut Value) {
    let mut found = Vec::new();
    pointers(receipt, "", &mut found);
    let at = found[pick(u, found.len())].clone();
    let Some(target) = receipt.pointer_mut(&at) else {
        return;
    };
    match pick(u, 6) {
        0 => {
            if let Some(map) = target.as_object_mut() {
                let name = choose(u, &OPTIONAL);
                let (short, long) = ("b".repeat(40), "c".repeat(64));
                let value = choose(u, &["1", "0", "7", &short, &long]);
                let prefix = choose(u, &["", "sha256:"]);
                let key = if pick(u, 4) == 0 { "extra" } else { name };
                map.insert(key.into(), format!("{prefix}{value}").into());
            }
        }
        1 => {
            if let Some((parent, name)) = at.rsplit_once('/')
                && let Some(map) = receipt.pointer_mut(parent).and_then(Value::as_object_mut)
            {
                map.remove(name);
            }
        }
        _ => {
            if !target.is_object() {
                *target = leaf(u, target);
            }
        }
    }
}

/// Edits that keep linked fields consistent reach acceptable receipts beyond the seeds.
fn relink(u: &mut Unstructured, receipt: &mut Value) {
    match pick(u, 4) {
        0 => {
            let version = choose(u, &["0.0.0", "1.0.0", "10.2.30", "01.0.0"]);
            receipt["candidate"]["version"] = version.into();
            receipt["candidate"]["wheel_filename"] =
                format!("torch2fmodel-{version}-py3-none-any.whl").into();
            receipt["candidate"]["sdist_filename"] =
                format!("torch2fmodel-{version}.tar.gz").into();
        }
        1 => {
            let name = choose(
                u,
                &[
                    "maximum_absolute_error_from_original",
                    "maximum_absolute_error_between_cpu_modes",
                ],
            );
            let (field, limit) = choose(u, &LIMITS);
            let value = choose(u, &[0.0, limit / 3.0, limit, 5e-324, limit.next_up()]);
            let group = choose(u, &CONDITIONS).0;
            receipt[format!("{name}_by_condition")][group][field] = value.into();
            if pick(u, 4) != 0 {
                let peak = receipt[format!("{name}_by_condition")]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .filter_map(|(_, group)| group[field].as_f64())
                    .fold(0.0, f64::max);
                receipt[name][field] = peak.into();
            }
        }
        2 => {
            let field = choose(
                u,
                &[
                    "python",
                    "torch",
                    "octave",
                    "ffmpeg",
                    "cpu_model",
                    "os",
                    "arch",
                ],
            );
            let old = receipt["runtime"][field].as_str().unwrap_or("x").to_owned();
            receipt["runtime"][field] = text(u, &old).into();
        }
        _ => {
            let fresh = pick(u, 2) == 0;
            receipt["mcgill"]["provenance"] = if fresh { "fresh" } else { "reused" }.into();
            receipt["mcgill"]["fresh_pairs"] = if fresh { 194 } else { 4 }.into();
            receipt["mcgill"]["reused_pairs"] = if fresh { 0 } else { 190 }.into();
            let answered = pick(u, 2) != 0;
            let cpu = receipt["runtime"]["cpu_model"].clone();
            let Some(mcgill) = receipt["mcgill"].as_object_mut() else {
                return;
            };
            mcgill.remove("answers_cpu_model");
            mcgill.remove("files_sha256");
            mcgill.insert("answers_sha256".into(), Value::Null);
            if answered {
                mcgill.insert("answers_sha256".into(), "d".repeat(64).into());
                let other = pick(u, 4) == 0;
                let cpu = if other { "Another CPU".into() } else { cpu };
                mcgill.insert("answers_cpu_model".into(), cpu);
                let files = MCGILL_FILES.map(|(name, digest)| (name.into(), digest.into()));
                mcgill.insert("files_sha256".into(), Value::Object(files.into_iter().collect()));
            }
        }
    }
}

pub fn case(u: &mut Unstructured) -> Case {
    // Seed from receipts that the current pins accept, so edits probe both verdicts.
    let (archived, _) = choose(u, &ARCHIVED[SEEDS..]);
    let mut receipt: Value = serde_json::from_str(archived).expect("archived receipt");
    receipt["observer_sha"] = PINNED_OBSERVER_SHA.into();
    for _ in 0..pick(u, 3) {
        relink(u, &mut receipt);
    }
    for _ in 0..choose(u, &[0, 0, 1, 1, 2]) {
        edit(u, &mut receipt);
    }
    let mut line = encode(&receipt) + "\n";
    match pick(u, 12) {
        0 => line = receipt.to_string() + "\n",
        1 => line = line.replacen(',', ", ", 1),
        2 => drop(line.pop()),
        3 => line = line.replacen('{', "{\"verdict\":\"PASS\",", 1),
        _ => {}
    }
    let mut bytes = line.into_bytes();
    if pick(u, 8) == 0 {
        let at = pick(u, bytes.len() + 1);
        match pick(u, 3) {
            0 => bytes.insert(at, u.arbitrary().unwrap_or(b' ')),
            1 if at < bytes.len() => drop(bytes.remove(at)),
            _ if at < bytes.len() => bytes[at] = u.arbitrary().unwrap_or(b' '),
            _ => {}
        }
    }
    let exact = format!("{}  odaq.json\n", sha256_hex(&bytes));
    let digest = match pick(u, 8) {
        0 => None,
        1 => Some(exact.replace('\n', "\r\n")),
        2 => Some(text(u, &exact)),
        3 => {
            let at = pick(u, exact.len());
            let mut edited = exact.clone();
            edited.insert(at, choose(u, &CHARS));
            Some(edited)
        }
        _ => Some(exact),
    };
    let name = choose(
        u,
        &[
            Some("odaq.json"),
            Some("odaq.json"),
            None,
            Some("other.json"),
        ],
    );
    Case {
        bytes,
        digest,
        name,
    }
}
