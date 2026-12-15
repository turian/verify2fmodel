"""Check a private ODAQ directory offline, before reserving a scoring worker."""
import argparse
import hashlib
import json
from pathlib import Path

PIN = "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d"
NOTICES = ("_detailed_license.csv", "_license_disclaimer.txt")


def regular(path):
    return not path.is_symlink() and path.is_file() and path.stat().st_size > 0


def verify_stage(stage):
    """The pinned manifest authenticates the entire inventory, including sample counts."""
    manifest = stage / "manifest.json"
    if stage.is_symlink() or not regular(manifest):
        raise ValueError("missing or linked ODAQ stage or manifest")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected ODAQ manifest")
    if not all(regular(stage / name) for name in NOTICES):
        raise ValueError("keep both ODAQ license files with the stage")

    seen = set()
    for pair in json.loads(data)["pairs"]:
        for role in ("reference_sha256", "estimate_sha256"):
            sha = pair[role]
            if sha in seen:
                continue
            path = stage / f"{sha}.f32le"
            if not regular(path) or path.stat().st_size != 8 * pair["samples_per_channel"]:
                raise ValueError("missing, linked or truncated stereo audio")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    raise ValueError("unexpected PCM payload")
            seen.add(sha)
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    try:
        count = verify_stage(parser.parse_args().stage)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    except OSError:
        raise SystemExit("unreadable ODAQ stage") from None
    print(f"ODAQ input only. Manifest {PIN}, {count} distinct PCM files verified.")
