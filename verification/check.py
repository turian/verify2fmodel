"""Decode the portable JSONL envelope and send typed operands to Rust."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCHEMA = "verify2fmodel-results-v1"


def fixture_bytes(recipe):
    if "samples" not in recipe:
        return struct.pack("<dd", recipe["AvgModDiff1B"], recipe["ADBB"])
    pcm = bytearray(recipe["samples"] * 4)
    for channel, name in enumerate(("left", "right")):
        for start, stop, count in recipe[name]:
            for sample in range(start, stop):
                struct.pack_into("<h", pcm, 4 * sample + 2 * channel, count)
    return pcm


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate field {key!r}")
        obj[key] = value
    return obj


def read_row(lines, label, fields):
    line = next(lines, None)
    if line is None:
        raise ValueError(f"NOT MEASURED {label}: missing row")
    row = json.loads(line, object_pairs_hook=unique)
    if type(row) is not dict or row.keys() != fields:
        raise ValueError(f"{label}: expected fields {sorted(fields)}")
    return row


def values(stage, row, label):
    def index(value):
        if type(value) is not int or not 0 <= value < 2**53:
            raise ValueError(f"{label}: expected a nonnegative integer index")
        return str(value)

    if stage == "calibration":
        scores = [row["raw"], row["clipped"]]
        if not all(type(x) in (int, float) and math.isfinite(x) for x in scores):
            raise ValueError(f"{label}: expected finite scores")
        return " ".join(str(x) for x in scores)
    if stage == "window":
        return "null" if row["start"] is None else index(row["start"])
    if type(row["retained"]) is not list:
        raise ValueError(f"{label}: expected retained array")
    return " ".join(map(index, [row["start"], row["end"], *row["retained"]]))


def decode(lines, pack):
    header = read_row(lines, "header", {"schema", "stages", "implementation", "revision"})
    if header["schema"] != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    for name in ("implementation", "revision"):
        if type(header[name]) is not str or not header[name].strip():
            raise ValueError(f"expected nonempty {name}")
    requested = header["stages"]
    known = [item["stage"] for item in pack["stages"]]
    if (type(requested) is not list or not requested
            or any(s not in known for s in requested) or len(set(requested)) != len(requested)):
        raise ValueError(f"declare distinct stages from {known}")

    for group in pack["stages"]:
        stage = group["stage"]
        for case in group["cases"]:
            key = case["id"]
            label = f"{stage}/{key}"
            if stage not in requested:
                print(f"NOT MEASURED {label}", flush=True)
                continue
            expected = case["expected"]
            fields = {"stage", "id", "profile", "input_sha256"} | expected.keys()
            row = read_row(lines, label, fields)
            digest = sha256(fixture_bytes(pack["inputs"][key])).hexdigest()
            for field, value in (("stage", stage), ("id", key), ("profile", group["profile"]),
                                 ("input_sha256", digest)):
                if row[field] != value:
                    raise ValueError(f"{label}.{field}: expected {value}, observed {row[field]!r}")
            operands = values(stage, expected, label)
            if stage == "calibration":
                operands += " " + str(group["raw_atol"])
            yield f"{label}\t{operands}\t{values(stage, row, label)}\n"
    if next(lines, None) is not None:
        raise ValueError("unexpected trailing row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--comparator", type=Path, default=HERE / "compare")
    args = parser.parse_args()
    try:
        pack = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"), object_pairs_hook=unique)
        if pack["schema"] != "verify2fmodel-fixtures-v1":
            raise ValueError("unsupported fixture schema")
        with args.results.open(encoding="utf-8") as lines:
            operands = "".join(decode(lines, pack))
        return subprocess.run([args.comparator.resolve()], input=operands, text=True).returncode
    except (OSError, ValueError, OverflowError, RecursionError) as error:
        print(f"INCOMPLETE: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
