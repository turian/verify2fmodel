//! Read the pinned McGill records. Only aggregate comparisons leave the process.
mod check;
mod replay;

use serde_json::Value;
use std::env;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const REVISION: &str = "bf981afc7336bdd32d0acafd50b7644786ef12f1";
const FILES: [(&str, u64, &str); 5] = [
    (
        "experiments/six-pairs/inputs.json",
        3457,
        "0a53e06a844484afa6048ec9da78688d22bbd939",
    ),
    (
        "experiments/first-slice/results/sassec-reducer-arms.json",
        4775,
        "790b5f83ec08c89004bfb4b05f79e3e04495e1de",
    ),
    (
        "experiments/first-slice/results/mcgill-trace-49228900211.json",
        16480,
        "e4bdde1b09fb71890536bffc4514ca1f4065ecc3",
    ),
    (
        "experiments/first-slice/results/sassec-reducer-inputs.tsv",
        296419,
        "42cb57524192dc55cbea23fbf5c60e5aff927178",
    ),
    (
        "experiments/first-slice/results/sassec-start-49235425984.json",
        10665,
        "d6b362ebd8fbb817eb1ee02f8e705ab749112114",
    ),
];
const HEADER: &str = "case\tframe\tmt_left\tmt_right\twt_left\twt_right\tpc\tqc";

fn verify_blob(data: &[u8], path: &str, size: u64, oid: &str) -> Result<()> {
    if data.len() as u64 == size {
        // Git includes the blob type and byte length in the object ID.
        let mut git = Command::new("git")
            .args(["hash-object", "--stdin"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        git.stdin.take().unwrap().write_all(data)?;
        let result = git.wait_with_output()?;
        if result.status.success() && std::str::from_utf8(&result.stdout)?.trim_end() == oid {
            return Ok(());
        }
    }
    Err(format!("Wrong Git blob for {path}").into())
}

fn read_record(root: Option<&Path>, (path, size, oid): (&str, u64, &str)) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    if let Some(root) = root {
        File::open(root.join(path))?
            .take(size + 1)
            .read_to_end(&mut data)?;
    } else {
        let url =
            format!("https://raw.githubusercontent.com/turian/torch2fmodel/{REVISION}/{path}");
        data = download(&url, size)?;
    }
    verify_blob(&data, path, size, oid)?;
    Ok(data)
}

/// Retry transient failures, such as HTTP 503, for about two minutes: curl doubles its wait
/// from one second. The caller checks the blob, so a body repeated by a retry after a partial
/// transfer is still rejected.
fn download(url: &str, size: u64) -> Result<Vec<u8>> {
    let mut curl = Command::new("curl")
        .args(["-qfsS", "--retry", "7", "--retry-max-time", "180"])
        .args(["--max-time", "30", "--max-filesize"])
        .arg(size.to_string())
        .arg(url)
        .stdout(Stdio::piped())
        .spawn()?;
    let mut data = Vec::new();
    let read = curl
        .stdout
        .take()
        .unwrap()
        .take(size + 1)
        .read_to_end(&mut data);
    if !curl.wait()?.success() {
        return Err(format!("Could not download {url}").into());
    }
    read?;
    Ok(data)
}

/// The six rows the archived records give, in pair order.
const ROWS: [&str; 6] = [
    "0 463 1 461 0 - -2@232 -1@3 0 inside -1 6 false",
    "1 468 0 164 0 - -6@395 -6@196 0 inside 4 6 false",
    "2 451 1 440 0 - -2@459 -3@153 0 inside 5 6 false",
    "3 468 0 267 0 - -8@114 -8@195 0 inside 5 5 false",
    "4 468 0 291 0 - -8@215 -7@458 0 inside 6 3 false",
    "5 430 0 0 0 - -1@0 - 0 high 6 4 false",
];

// Name the pair only, never an operand.
fn check_rows(rows: &[String]) -> Result<()> {
    if rows.len() != ROWS.len() {
        return Err("Wrong number of margin rows".into());
    }
    match rows.iter().zip(ROWS).position(|(row, known)| row != known) {
        Some(pair) => Err(format!("Margin row for pair {pair} changed").into()),
        None => Ok(()),
    }
}

struct Pair {
    first: usize,
    excluded: usize,
    raw: f64,
    pc: Vec<f64>,
    result: [f64; 4],
}

fn frame(value: &Value) -> Option<usize> {
    usize::try_from(value.as_u64()?).ok()
}

fn pairs(manifest: &Value, arms: &Value, anchors: &Value, table: &str) -> Result<Vec<Pair>> {
    let cases = manifest["cases"].as_array().ok_or("Missing cases")?;
    let arms = arms.as_array().ok_or("Missing reducer arms")?;
    let anchors = anchors.as_array().ok_or("Missing anchors")?;
    if cases.len() != arms.len() || cases.len() != anchors.len() {
        return Err("Inconsistent pair counts".into());
    }
    let mut rows = table.lines();
    if !table.is_ascii() || rows.next() != Some(HEADER) {
        return Err("Unexpected reducer columns".into());
    }
    let mut records = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let arm = &arms[i];
        let anchor = &anchors[i];
        for key in ["reference", "test"] {
            let name = case[key].as_str().ok_or("Missing input identity")?;
            if arm[key] != name || anchor[key] != name || manifest["sha256"].get(name).is_none() {
                return Err(format!("Pair {i} has inconsistent input identities").into());
            }
        }
        let historical = &arm["historical"];
        let bits = &historical["feature_bits"];
        if !bits.is_array()
            || bits != &anchor["instrumented_bits"]
            || bits != &anchor["original_reducer_bits"]
        {
            return Err(
                format!("Pair {i} has inconsistent original and instrumented features").into(),
            );
        }
        let earlier = &arm["earlier_start"];
        let start = frame(&earlier["first"]).ok_or("Missing earlier start")?;
        let first = frame(&historical["first"]).ok_or("Missing historical start")?;
        let last = frame(&historical["last"]).ok_or("Missing historical end")?;
        let raw = anchor["raw"].as_f64().ok_or("Missing raw score")?;
        if start > first
            || first > last
            || Some(last) != frame(&earlier["last"])
            || !raw.is_finite()
        {
            return Err(format!("Pair {i} has an invalid interval or score").into());
        }
        let warmup = frame(&historical["warmup"]).ok_or("Missing warmup")?;
        let mut retained = Vec::new();
        for k in start..=last {
            let row: Vec<_> = rows.next().unwrap_or_default().split('\t').collect();
            if row.len() != 8 || row[0] != i.to_string() || row[1] != k.to_string() {
                return Err(format!("Expected pair {i}, absolute frame {k}").into());
            }
            if k >= first {
                let ml = replay::word(row[2])?;
                let mr = replay::word(row[3])?;
                let wl = replay::word(row[4])?;
                let wr = replay::word(row[5])?;
                let pc = check::probability(row[6])?;
                let qc = replay::word(row[7])?;
                retained.push([ml, mr, wl, wr, pc, qc]);
            }
        }
        records.push(Pair {
            first,
            excluded: first - start,
            raw,
            pc: retained.iter().map(|r| r[4]).collect(),
            result: replay::reduce(&retained, warmup)?,
        });
    }
    if rows.next().is_some() {
        return Err("Extra reducer rows".into());
    }
    Ok(records)
}

/// Compare each replayed pair with the archived features and scores of the same inputs.
fn compare(records: &[Pair], manifest: &Value, anchors: &Value, scores: &Value) -> Result<[replay::Summary; 4]> {
    let cases = scores["cases"]
        .as_array()
        .ok_or("Missing calibration cases")?;
    if cases.len() != records.len() {
        return Err("Wrong calibration coverage".into());
    }
    let mut stats = <[replay::Summary; 4]>::default();
    for (i, p) in records.iter().enumerate() {
        let bits = &anchors[i]["original_reducer_bits"];
        let adb = replay::word(bits[0].as_str().ok_or("Missing ADBB")?)?;
        let modulation = replay::word(bits[1].as_str().ok_or("Missing AvgModDiff1B")?)?;
        if modulation.is_sign_negative() {
            return Err(format!("Negative AvgModDiff1B for pair {i}").into());
        }
        let case = &cases[i];
        let historical = &case["historical"];
        if case["reference"] != manifest["cases"][i]["reference"]
            || case["test"] != manifest["cases"][i]["test"]
            || historical["feature_bits"] != *bits
            || historical["raw"].as_f64() != Some(p.raw)
        {
            return Err(format!("Inconsistent calibration record for pair {i}").into());
        }
        let clipped = historical["clipped"]
            .as_f64()
            .filter(|v| !v.is_sign_negative() && *v <= 100.0)
            .ok_or("Invalid clipped score")?;
        let expected = [adb, modulation, p.raw, clipped];
        for j in 0..4 {
            stats[j].record(p.result[j], expected[j]);
        }
    }
    Ok(stats)
}

/// The margin rows, once every replayed value agrees with the archive.
fn audit(records: &[Pair], manifest: &Value, anchors: &Value, scores: &Value) -> Result<Vec<String>> {
    replay::report(&compare(records, manifest, anchors, scores)?);
    let row = |(i, p): (usize, &Pair)| check::row(i, p.first, p.excluded, p.raw, &p.pc);
    Ok(records.iter().enumerate().map(row).collect())
}

fn main() -> Result<()> {
    assert_eq!(check::sample_row(), check::SAMPLE_ROW);
    replay::controls(replay::reduce);
    let args: Vec<_> = env::args_os().skip(1).collect();
    let root = match args.as_slice() {
        [] => return Ok(()),
        [flag] if flag == "--pinned" => None,
        [flag, dir] if flag == "--checkout" => Some(Path::new(dir)),
        _ => return Err("Usage: margins [--pinned | --checkout PATH]".into()),
    };
    let [manifest, arms, trace, table, scores] = FILES;
    let manifest = serde_json::from_slice(&read_record(root, manifest)?)?;
    let arms = serde_json::from_slice(&read_record(root, arms)?)?;
    let trace: Value = serde_json::from_slice(&read_record(root, trace)?)?;
    let table = read_record(root, table)?;
    let records = pairs(
        &manifest,
        &arms,
        &trace["anchors"],
        std::str::from_utf8(&table)?,
    )?;
    if (records.len(), records.iter().map(|p| p.pc.len()).sum()) != (6, 2748_usize) {
        return Err("Expected six pairs and 2,748 retained frames".into());
    }
    println!("Verified input blobs at turian/torch2fmodel@{REVISION}");
    let scores: Value = serde_json::from_slice(&read_record(root, scores)?)?;
    let rows = audit(&records, &manifest, &trace["anchors"], &scores)?;
    println!("Distance buckets k denote [2^k, 2^(k+1)). Locations are absolute frames.");
    println!(
        "pair retained excluded detected ties first_tie below@frame above@frame near_pc clip d0 d100 near_clip"
    );
    for row in &rows {
        println!("{row}");
    }
    check_rows(&rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> (Value, Value, Value) {
        let manifest = json!({"cases": [{"reference":"r","test":"t"}], "sha256":{"r":"a","t":"b"}});
        let arms = json!([{"reference":"r","test":"t","earlier_start":{"first":6,"last":8},
                           "historical":{"warmup":7,"first":7,"last":8,"feature_bits":["x","y"]}}]);
        let anchors = json!([{"reference":"r","test":"t","raw":101.0,
                              "original_reducer_bits":["x","y"],"instrumented_bits":["x","y"]}]);
        (manifest, arms, anchors)
    }

    fn table(frames: &[usize]) -> String {
        let mut text = format!("{HEADER}\n");
        let z = "0000000000000000";
        for k in frames {
            text.push_str(&format!("0\t{k}\t{z}\t{z}\t{z}\t{z}\t{k:016x}\t{z}\n"));
        }
        text
    }

    #[test]
    fn exclude_earlier_start_and_require_exact_order() {
        let (manifest, arms, anchors) = fixture();
        let extract = |frames| pairs(&manifest, &arms, &anchors, &table(frames));
        let records = extract(&[6, 7, 8]).unwrap();
        assert_eq!(records.len(), 1);
        let p = &records[0];
        assert_eq!((p.first, p.excluded, p.raw), (7, 1, 101.0));
        assert_eq!(p.pc, [f64::from_bits(7), f64::from_bits(8)]);
        for frames in [&[7, 8][..], &[6, 8, 7], &[6, 7, 7], &[6, 7], &[6, 7, 8, 8]] {
            assert!(extract(frames).is_err());
        }
        let other_pair = table(&[6, 7, 8]).replace("\n0\t7", "\n1\t7");
        assert!(pairs(&manifest, &arms, &anchors, &other_pair).is_err());

        // An interval may hold one frame and need not start early, but cannot run backwards.
        let excluded = |start, first, frames: &[usize]| {
            let mut arms = arms.clone();
            arms[0]["earlier_start"]["first"] = json!(start);
            arms[0]["historical"]["first"] = json!(first);
            pairs(&manifest, &arms, &anchors, &table(frames)).map(|p| p[0].excluded).ok()
        };
        assert_eq!(excluded(7, 7, &[7, 8]), Some(0));
        assert_eq!(excluded(6, 8, &[6, 7, 8]), Some(2));
        assert_eq!(excluded(8, 7, &[8]), None);
        assert_eq!(excluded(6, 9, &[6, 7, 8]), None);
    }

    #[test]
    fn reject_changed_missing_or_reordered_rows() {
        let rows = ROWS.map(String::from);
        check_rows(&rows).unwrap();
        assert!(check_rows(&rows[..5]).is_err());
        let mut changed = rows.clone();
        changed.swap(3, 4);
        let err = check_rows(&changed).unwrap_err().to_string();
        assert_eq!(err, "Margin row for pair 3 changed");
        let mut changed = rows;
        changed[5] = changed[5].replace("-1@0", "-1@1");
        assert!(check_rows(&changed).is_err());
    }

    #[test]
    fn each_record_must_describe_the_same_pair_and_interval() {
        let (manifest, arms, anchors) = fixture();
        let table = table(&[6, 7, 8]);
        let run = |arms: &Value, anchors: &Value| pairs(&manifest, arms, anchors, &table).is_ok();
        assert!(run(&arms, &anchors));
        for (path, wrong) in [
            ("/0/reference", json!("t")),
            ("/0/earlier_start/last", json!(9)),
            ("/0/historical/feature_bits", json!(["x", "z"])),
        ] {
            let mut arms = arms.clone();
            *arms.pointer_mut(path).unwrap() = wrong;
            assert!(!run(&arms, &anchors), "accepted arm {path}");
        }
        for (path, wrong) in [
            ("/0/test", json!("r")),
            ("/0/original_reducer_bits", json!(["x", "z"])),
            ("/0/instrumented_bits", json!(["x", "z"])),
        ] {
            let mut anchors = anchors.clone();
            *anchors.pointer_mut(path).unwrap() = wrong;
            assert!(!run(&arms, &anchors), "accepted anchor {path}");
        }
        assert!(!run(&json!([arms[0], arms[0]]), &anchors));
        assert!(!run(&arms, &json!([anchors[0], anchors[0]])));
    }

    #[test]
    fn each_score_must_describe_the_same_pair_and_features() {
        let zero = "0000000000000000";
        let (manifest, _, mut anchors) = fixture();
        anchors[0]["original_reducer_bits"] = json!([zero, zero]);
        let scores = json!({"cases": [{"reference":"r","test":"t",
            "historical":{"feature_bits":[zero, zero],"raw":101.0,"clipped":100.0}}]});
        let records = [Pair { first: 7, excluded: 1, raw: 101.0, pc: vec![0.0], result: [0.0, 0.0, 101.0, 100.0] }];
        let run = |anchors: &Value, scores: &Value| {
            audit(&records, &manifest, anchors, scores).map_err(|error| error.to_string())
        };
        assert_eq!(run(&anchors, &scores).unwrap(), ["0 1 1 0 0 - -1@7 - 0 high 6 0 false"]);
        for (path, wrong, expected) in [
            ("/cases/0/reference", json!("t"), "Inconsistent calibration record for pair 0"),
            ("/cases/0/test", json!("r"), "Inconsistent calibration record for pair 0"),
            ("/cases/0/historical/feature_bits/1", json!("3ff0000000000000"), "Inconsistent calibration record for pair 0"),
            ("/cases/0/historical/raw", json!(100.5), "Inconsistent calibration record for pair 0"),
            ("/cases/0/historical/clipped", json!(-0.0), "Invalid clipped score"),
            ("/cases/0/historical/clipped", json!(100.5), "Invalid clipped score"),
            ("/cases/0/historical/clipped", Value::Null, "Invalid clipped score"),
            ("/cases/0/historical/raw", Value::Null, "Inconsistent calibration record for pair 0"),
            ("/cases", Value::Null, "Missing calibration cases"),
            ("/cases", json!([]), "Wrong calibration coverage"),
        ] {
            let mut scores = scores.clone();
            *scores.pointer_mut(path).unwrap() = wrong;
            assert_eq!(run(&anchors, &scores).err().as_deref(), Some(expected), "{path}");
        }
        for (j, expected) in ["Missing ADBB", "Missing AvgModDiff1B"].into_iter().enumerate() {
            let (mut anchors, mut scores) = (anchors.clone(), scores.clone());
            anchors[0]["original_reducer_bits"][j] = Value::Null;
            scores["cases"][0]["historical"]["feature_bits"][j] = Value::Null;
            assert_eq!(run(&anchors, &scores).err().as_deref(), Some(expected));
        }
        anchors[0]["original_reducer_bits"][1] = json!("8000000000000000");
        assert_eq!(run(&anchors, &scores).err().as_deref(), Some("Negative AvgModDiff1B for pair 0"));
    }

    #[test]
    fn each_replayed_value_is_compared_with_the_archive() {
        let zero = "0000000000000000";
        let (manifest, _, mut anchors) = fixture();
        anchors[0]["original_reducer_bits"] = json!([zero, zero]);
        let scores = json!({"cases": [{"reference":"r","test":"t",
            "historical":{"feature_bits":[zero, zero],"raw":101.0,"clipped":100.0}}]});
        for j in 0..4 {
            let mut result = [0.0, 0.0, 101.0, 100.0];
            result[j] += 1.0;
            let records = [Pair { first: 7, excluded: 1, raw: 101.0, pc: vec![0.0], result }];
            let run = || audit(&records, &manifest, &anchors, &scores).map_err(|error| error.to_string());
            assert!(std::panic::catch_unwind(run).is_err(), "value {j}");
        }
    }

    #[test]
    fn reject_inconsistent_observer() {
        let (manifest, arms, mut anchors) = fixture();
        anchors[0]["instrumented_bits"][0] = json!("z");
        let err = pairs(&manifest, &arms, &anchors, &table(&[6, 7, 8]))
            .err()
            .unwrap();
        assert!(err.to_string().contains("instrumented"));
    }

    #[test]
    fn retry_a_503_but_not_forever() {
        use std::net::TcpListener;

        let serve = |statuses: Vec<&'static str>| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/sample", listener.local_addr().unwrap());
            std::thread::spawn(move || {
                for (status, stream) in statuses.into_iter().zip(listener.incoming()) {
                    let mut stream = stream.unwrap();
                    let mut request = Vec::new();
                    let mut byte = [0];
                    while !request.ends_with(b"\r\n\r\n") {
                        stream.read_exact(&mut byte).unwrap();
                        request.push(byte[0]);
                    }
                    let body = if status.starts_with("200") { "hello\n" } else { "" };
                    // Retry-After replaces curl's growing waits, so seven retries take 7 seconds.
                    write!(
                        stream,
                        "HTTP/1.1 {status}\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .unwrap();
                }
            });
            url
        };
        const BUSY: &str = "503 Service Unavailable";
        let after = |statuses: &[&'static str]| {
            let url = serve([statuses, &["200 OK"]].concat());
            std::thread::spawn(move || download(&url, 6).map_err(|e| e.to_string()))
        };
        let recovered = after(&[BUSY; 7]);
        let still_busy = after(&[BUSY; 8]);
        // A missing file is permanent. A second request would get the file.
        let missing = after(&["404 Not Found"]);
        assert_eq!(recovered.join().unwrap().unwrap(), b"hello\n");
        assert!(still_busy.join().unwrap().is_err());
        assert!(missing.join().unwrap().is_err());
    }

    #[test]
    fn require_exact_blob() -> Result<()> {
        use std::fs;

        let root = env::temp_dir().join(format!("margins-{}", std::process::id()));
        fs::create_dir(&root)?;
        let path = root.join("sample");
        let entry = ("sample", 6, "ce013625030ba8dba906f756967f9e9ca394464a");
        fs::write(&path, b"hello\n")?;
        assert_eq!(read_record(Some(&root), entry)?.as_slice(), b"hello\n");
        for data in [b"jello\n".as_slice(), b"hello", b"hello\n\n"] {
            fs::write(&path, data)?;
            let err = read_record(Some(&root), entry).unwrap_err();
            assert!(err.to_string().contains("Wrong Git blob"));
        }
        fs::remove_file(path)?;
        fs::remove_dir(root)?;
        Ok(())
    }

    #[test]
    fn reject_signed_hex_and_invalid_reducer_inputs_without_panicking() {
        let (manifest, mut arms, anchors) = fixture();
        let z = "0000000000000000";
        let plus = "+000000000000000";
        let signed_feature = format!(
            "{HEADER}\n0\t6\t{z}\t{z}\t{z}\t{z}\t{z}\t{z}\n0\t7\t{plus}\t{z}\t{z}\t{z}\t{z}\t{z}\n0\t8\t{z}\t{z}\t{z}\t{z}\t{z}\t{z}\n"
        );
        assert!(pairs(&manifest, &arms, &anchors, &signed_feature).is_err());

        let signed_pc = format!(
            "{HEADER}\n0\t6\t{z}\t{z}\t{z}\t{z}\t{z}\t{z}\n0\t7\t{z}\t{z}\t{z}\t{z}\t{plus}\t{z}\n0\t8\t{z}\t{z}\t{z}\t{z}\t{z}\t{z}\n"
        );
        assert!(pairs(&manifest, &arms, &anchors, &signed_pc).is_err());

        let neg_qc = format!(
            "{HEADER}\n0\t6\t{z}\t{z}\t{z}\t{z}\t{z}\t{z}\n0\t7\t{z}\t{z}\t{z}\t{z}\t3ff0000000000000\tbff0000000000000\n0\t8\t{z}\t{z}\t{z}\t{z}\t{z}\t{z}\n"
        );
        assert!(pairs(&manifest, &arms, &anchors, &neg_qc).is_err());

        arms[0]["historical"]["warmup"] = json!(24);
        assert!(pairs(&manifest, &arms, &anchors, &table(&[6, 7, 8])).is_err());
    }
}
