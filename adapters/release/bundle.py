"""Authenticate the producer job and its immutable handoff before installing anything."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

REPO = "turian/torch2fmodel"
WHEEL = "torch2fmodel-0.9.0-py3-none-any.whl"
SDIST = "torch2fmodel-0.9.0.tar.gz"


def require_equal(field, actual, expected):
    if actual != expected:
        raise ValueError(f"{field}: expected {expected!r}, observed {actual!r}")


def expect_sha(field, data, expected):
    require_equal(field, hashlib.sha256(data).hexdigest(), expected)


def gh(path, dest=None):
    cmd = ["gh", "api", f"repos/{REPO}/actions/{path}"]
    if dest is not None:
        with dest.open("xb") as out:
            subprocess.run(cmd, stdout=out, check=True)
        return
    return json.loads(subprocess.check_output(cmd))


def unpack(archive, source, verifier, run, attempt, hashes):
    with zipfile.ZipFile(archive) as bundle:
        require_equal("artifact members", sorted(bundle.namelist()),
                      sorted([*hashes, "evidence.json", "qualification.json", "checksums.sha256"]))
        if any(entry.file_size > 64 << 20 for entry in bundle.infolist()):
            raise ValueError("Unexpected candidate member size")
        qual = json.loads(bundle.read("qualification.json"))
        for key, expected in {"schema_version": 1, "repository": REPO, "source_sha": source, "run_id": int(run),
                              "run_attempt": int(attempt), "version": "0.9.0",
                              "distribution": "torch2fmodel"}.items():
            require_equal(key, qual[key], expected)
        require_equal("declared verifier", qual["verifier"],
                      dict(repository="turian/verify2fmodel", workflow=".github/workflows/verify-candidate.yml",
                           revision=verifier, job="Independent verifier"))
        if qual["mode"] not in ("private", "public"):
            raise ValueError("Unknown qualification mode")
        expect_sha("evidence.json", bundle.read("evidence.json"), qual["evidence_sha256"])
        expected_checksums = sorted(f"{sha}  {name}" for name, sha in hashes.items())
        require_equal("checksums.sha256", sorted(bundle.read("checksums.sha256").decode().splitlines()),
                      expected_checksums)
        require_equal("declared archives", sorted(qual["artifacts"]), sorted(hashes))
        for name, expected in hashes.items():
            data = bundle.read(name)
            expect_sha(name, data, expected)
            require_equal("declared SHA", qual["artifacts"][name]["sha256"], expected)
            require_equal("declared size", qual["artifacts"][name]["size"], len(data))
            Path(name).write_bytes(data)
    return qual["mode"]


def main():
    request = json.loads(os.environ["CANDIDATE"])
    source, verifier = request["source_sha"], request["verifier_sha"]
    artifact_hash = request["artifact_digest"].removeprefix("sha256:")
    hashes = {WHEEL: request["wheel_sha256"], SDIST: request["sdist_sha256"]}
    for value, width in [(source, 40), (verifier, 40), (artifact_hash, 64), *((h, 64) for h in hashes.values())]:
        if not re.fullmatch(f"[0-9a-f]{{{width}}}", value):
            raise ValueError("Expected a full lowercase source or archive digest")
    run, attempt, artifact = (request[k] for k in ("run_id", "run_attempt", "artifact_id"))
    if not all(re.fullmatch(r"[1-9][0-9]*", n) for n in (run, attempt, artifact)):
        raise ValueError("Invalid workflow run, attempt or artifact ID")
    require_equal("verifier revision", os.environ["VERIFIER_SHA"], verifier)
    if os.environ["GITHUB_REPOSITORY"] == REPO:
        for field, actual, expected in [("product run", run, os.environ["GITHUB_RUN_ID"]),
                                       ("attempt", attempt, os.environ["GITHUB_RUN_ATTEMPT"]),
                                       ("product SHA", source, os.environ["GITHUB_SHA"])]:
            require_equal(field, actual, expected)
    current = gh(f"runs/{run}/attempts/{attempt}")
    for key, expected in {"id": int(run), "head_sha": source, "run_attempt": int(attempt),
                          "path": ".github/workflows/release-qualification.yml"}.items():
        require_equal(key, current[key], expected)
    if os.environ["GITHUB_REPOSITORY"] != REPO:
        require_equal("completed original run", current["conclusion"], "success")
    require_equal("producer", current["head_repository"]["full_name"], REPO)
    info = gh(f"artifacts/{artifact}")
    for key, expected in {"id": int(artifact), "expired": False, "name": "qualified-dist",
                          "digest": "sha256:" + artifact_hash}.items():
        require_equal(key, info[key], expected)
    require_equal("artifact run", info["workflow_run"]["id"], int(run))
    require_equal("artifact commit", info["workflow_run"]["head_sha"], source)
    archive = Path("bundle.zip")
    gh(f"artifacts/{artifact}/zip", archive)
    expect_sha("downloaded artifact", archive.read_bytes(), artifact_hash)

    mode = unpack(archive, source, verifier, run, attempt, hashes)
    Path("identity.json").write_text(json.dumps({**request, "mode": mode}, sort_keys=True))


if __name__ == "__main__":
    main()
