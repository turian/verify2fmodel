"""Read only the four pinned records. Send retained operands privately to the Rust check."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import urllib.request

REVISION = "bf981afc7336bdd32d0acafd50b7644786ef12f1"
RESULTS = "experiments/first-slice/results/"
# Sizes and Git blob IDs from the pinned tree, in adapter argument order.
FILES = [
    ("experiments/six-pairs/inputs.json", 3457, "0a53e06a844484afa6048ec9da78688d22bbd939"),
    (RESULTS + "sassec-reducer-arms.json", 4775, "790b5f83ec08c89004bfb4b05f79e3e04495e1de"),
    (RESULTS + "mcgill-trace-49228900211.json", 16480, "e4bdde1b09fb71890536bffc4514ca1f4065ecc3"),
    (RESULTS + "sassec-reducer-inputs.tsv", 296419, "42cb57524192dc55cbea23fbf5c60e5aff927178"),
]


def read_record(root, path, size, oid):
    if root is None:
        url = f"https://raw.githubusercontent.com/turian/torch2fmodel/{REVISION}/{path}"
        source = urllib.request.urlopen(url, timeout=30)
    else:
        source = (root / path).open("rb")
    with source:
        data = source.read(size + 1)
    if len(data) != size or hashlib.sha1(b"blob %d\0" % size + data).hexdigest() != oid:
        raise ValueError(f"Wrong Git blob for {path}")
    return data


def pairs(manifest, arms, anchors, table):
    rows = csv.reader(io.StringIO(table), delimiter="\t")
    if next(rows, None) != ["case", "frame", "mt_left", "mt_right", "wt_left", "wt_right", "pc", "qc"]:
        raise ValueError("Unexpected reducer columns")
    for i, (case, arm, anchor) in enumerate(zip(manifest["cases"], arms, anchors, strict=True)):
        for key in ("reference", "test"):
            if not (case[key] == arm[key] == anchor[key] and case[key] in manifest["sha256"]):
                raise ValueError(f"Pair {i} has inconsistent input identities")
        historical = arm["historical"]
        if not (historical["feature_bits"] == anchor["instrumented_bits"] == anchor["original_reducer_bits"]):
            raise ValueError(f"Pair {i} has inconsistent original and instrumented features")
        start = arm["earlier_start"]["first"]
        first, last = historical["first"], historical["last"]
        if not (0 <= start <= first <= last == arm["earlier_start"]["last"] and math.isfinite(anchor["raw"])):
            raise ValueError(f"Pair {i} has an invalid interval or score")
        retained = []
        for frame in range(start, last + 1):
            row = next(rows, [])
            if len(row) != 8 or row[:2] != [str(i), str(frame)]:
                raise ValueError(f"Expected pair {i}, absolute frame {frame}")
            if frame >= first:
                retained.append(row[6])
        yield (first, first - start, anchor["raw"], retained)
    if next(rows, None) is not None:
        raise ValueError("Extra reducer rows")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checker", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pinned", action="store_true", help="read the four files from GitHub")
    source.add_argument("--checkout", type=Path, help="read the same four files offline")
    args = parser.parse_args()
    manifest, arms, trace, table = [read_record(args.checkout, *entry) for entry in FILES]
    records = list(pairs(json.loads(manifest), json.loads(arms), json.loads(trace)["anchors"], table.decode("ascii")))
    if len(records) != 6 or sum(len(words) for _, _, _, words in records) != 2748:
        raise ValueError("Expected six pairs and 2,748 retained frames")
    lines = [f"{first} {excluded} {raw!r} {' '.join(words)}\n" for first, excluded, raw, words in records]
    print(f"Verified input blobs at turian/torch2fmodel@{REVISION}", flush=True)
    subprocess.run([args.checker], input="".join(lines), text=True, check=True)


if __name__ == "__main__":
    main()
