"""Private McGill observations for an offline comparison, never a release receipt."""
from hashlib import sha256
import json
import os
import subprocess

from checks import check


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def preflight(product, path, *, save):
    # Check before importing the reference helpers or starting either scorer.
    if save:
        check(not path.is_symlink() and not path.exists(), "McGill answers already exist")
    else:
        check(not path.is_symlink() and path.is_file(), "missing or linked McGill answers")
    changes = subprocess.check_output(["git", "-C", str(product), "status", "--porcelain",
                                       "--untracked-files=all", "--ignore-submodules=none"])
    check(not changes, "dirty McGill reference checkout")


def save(path, source, expected):
    check(len(expected) == 194, "incomplete McGill answers")
    data = encode(dict(source=source, rows=list(expected.values())))
    # Exclusive creation prevents replacing the reviewed copy or following a symlink.
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
        output.write(data)
    return sha256(data).hexdigest()


def load(path, digest, source, identities):
    check(not path.is_symlink() and path.is_file(), "missing or linked McGill answers")
    data = path.read_bytes()
    check(sha256(data).hexdigest() == digest, "McGill answer digest")
    doc = json.loads(data)
    check(doc["source"] == source, "McGill answer source")
    rows = doc["rows"]
    expected = {}
    for row in rows:
        key = tuple(row["pair"])
        expected[key] = dict(row, pair=key)
    check(len(rows) == 194 and expected.keys() == identities and len(identities) == 194,
          "McGill answer coverage")
    return expected


def check_pilot(expected, pilot):
    check(len(pilot) == 4 and all(encode(expected[k]) == encode(row) for k, row in pilot.items()),
          "McGill pilot disagreement")
