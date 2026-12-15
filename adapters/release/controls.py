"""Make an isolated wheel with a wrong public scoring path and honest RECORD entries."""
import base64
import csv
from hashlib import sha256
import io
from pathlib import Path
import sys
import zipfile


def rewrite_wheel(source, dest, package, change):
    dest.mkdir()
    with zipfile.ZipFile(source) as wheel:
        contents = {name: wheel.read(name) for name in wheel.namelist()}
    record, = (name for name in contents if name.endswith(".dist-info/RECORD"))
    contents[package] = change(contents[package])
    rows = io.StringIO(newline="")
    writer = csv.writer(rows, lineterminator="\n")
    for name, data in contents.items():
        if name != record:
            digest = base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()
            writer.writerow([name, "sha256=" + digest, len(data)])
    writer.writerow([record, "", ""])
    contents[record] = rows.getvalue().encode()
    with zipfile.ZipFile(dest / source.name, "w", zipfile.ZIP_DEFLATED) as out:
        for name, data in contents.items():
            out.writestr(name, data)
    return dest / source.name


def faulty_wheel(source, dest):
    def wrong_score(data):
        return data + (b"\n_recorded_score = score\n"
                       b"def score(reference, test, *, sample_rate=48000):\n"
                       b"    return _recorded_score(reference, reference, sample_rate=sample_rate)\n")

    rewrite_wheel(source, dest, "torch2fmodel/__init__.py", wrong_score)


if __name__ == "__main__":
    faulty_wheel(Path(sys.argv[1]), Path(sys.argv[2]))
