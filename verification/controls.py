"""Exercise the public checker with an independent Rust submitter on hosted Linux."""
import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

from check import HERE, SCHEMA, fixture_bytes


def submit(observer):
    pack = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    yield {"schema": SCHEMA, "stages": ["calibration", "window", "boundary"],
           "implementation": "verify2fmodel/observe.rs", "revision": revision}
    for group in pack["stages"]:
        stage = group["stage"]
        for case in group["cases"]:
            key = case["id"]
            data = fixture_bytes(pack["inputs"][key])
            if key == "staggered":
                # Check shared synthesis against the archived driver input including its WAV header.
                buffer = BytesIO()
                with wave.open(buffer, "wb") as wav:
                    wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                    wav.writeframes(data)
                if sha256(buffer.getvalue()).hexdigest() != (
                        "4d0788eb20bffdc24eec9ec121f85c4ff632f629a05a2b56f6604771d6e83e13"):
                    raise AssertionError("staggered WAV differs from the driver recording")
            observation = json.loads(subprocess.check_output([observer, stage], input=data))
            yield {"id": key, "stage": stage, "profile": group["profile"],
                   "input_sha256": sha256(data).hexdigest(), **observation}


def encode(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def controls(tmp, rows):
    results = tmp / "results.jsonl"
    command = [sys.executable, HERE / "check.py", "--comparator", tmp / "compare", "--results", results]

    def require(data, status, *messages):
        results.write_text(data, encoding="utf-8")
        run = subprocess.run(command, text=True, capture_output=True)
        output = run.stdout + run.stderr
        if run.returncode != status or not all(m in output.splitlines() for m in messages):
            raise AssertionError(f"expected {status} with {messages}, got {run.returncode}: {output}")
        print(f"Expected exit {status}", *messages, sep="\n")

    require(encode(rows), 0, *(f"PASS {r['stage']}/{r['id']}" for r in rows[1:]))
    partial = [dict(rows[0], stages=["window"]), *(r for r in rows[1:] if r["stage"] == "window")]
    require(encode(partial), 0, "PASS window/sum-200", "PASS window/sum-201",
            "NOT MEASURED calibration/clip-low", "NOT MEASURED boundary/staggered")
    require(encode(rows[:-1]), 2, "INCOMPLETE: NOT MEASURED boundary/right-4092: missing row")
    require(encode(rows + [rows[-1]]), 2, "INCOMPLETE: unexpected trailing row")
    require(encode(rows).replace('"schema":', '"schema":"bad","schema":', 1),
            2, "INCOMPLETE: duplicate field 'schema'")
    require(encode([dict(rows[0], schema="unknown"), *rows[1:]]), 2, f"INCOMPLETE: expected {SCHEMA}")
    require(encode([dict(rows[0], stages=[])]), 2,
            "INCOMPLETE: declare distinct stages from ['calibration', 'window', 'boundary']")
    require(encode([rows[0], rows[2], rows[1], *rows[3:]]), 2,
            "INCOMPLETE: calibration/clip-high.id: expected clip-high, observed 'clip-low'")

    def change(key, status, message, **updates):
        changed = deepcopy(rows)
        row = next(r for r in changed[1:] if f"{r['stage']}/{r['id']}" == key)
        row.update(updates)
        require(encode(changed), status, message)

    change("calibration/clip-high", 2, "INCOMPLETE: calibration/clip-high: expected finite scores",
           raw=float("nan"))
    change("window/sum-200", 2, "INCOMPLETE: window/sum-200: expected a nonnegative integer index",
           start=False)
    change("boundary/staggered", 2,
           "INCOMPLETE: boundary/staggered.profile: expected mcgill-basic-v1r0, observed 'other'",
           profile="other")
    digest = next(r["input_sha256"] for r in rows[1:] if r["id"] == "staggered")
    change("boundary/staggered", 2,
           f"INCOMPLETE: boundary/staggered.input_sha256: expected {digest}, observed 'bad'",
           input_sha256="bad")
    change("calibration/clip-high", 1,
           "FAIL calibration/clip-high.raw: expected 118.530892825 ± 5.1e-10, observed 120", raw=120)
    change("calibration/clip-low", 1, "FAIL calibration/clip-low.clipped: expected 0, observed 1", clipped=1)
    change("window/sum-200", 1, "FAIL window/sum-200.start: expected null, observed 0", start=0)
    change("window/sum-201", 1, "FAIL window/sum-201.start: expected 0, observed null", start=None)
    change("boundary/staggered", 1, "FAIL boundary/staggered.start: expected 0, observed 4092", start=4092)
    change("boundary/staggered", 1, "FAIL boundary/staggered.retained[1]: expected 1, observed 0",
           retained=[0, 0, *range(2, 32)])
    change("boundary/right-4091", 1, "FAIL boundary/right-4091.end: expected 12291, observed 12290",
           end=12290)
    require(encode(rows), 0, "PASS boundary/staggered")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, help="write the passing JSONL submission here")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        for name in ("observe", "compare"):
            subprocess.run(["rustc", "--edition=2024", HERE / f"{name}.rs", "-o", tmp / name],
                           cwd=HERE, check=True)
        rows = list(submit(tmp / "observe"))
        controls(tmp, rows)
        if args.example:
            args.example.write_text(encode(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
