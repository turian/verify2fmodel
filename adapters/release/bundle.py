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
    # JSON booleans and floats must not stand in for integer IDs or byte counts.
    if type(actual) is not type(expected) or actual != expected:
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


def check_caller(request, env):
    require_equal("caller repository", env["GITHUB_REPOSITORY"], REPO)
    require_equal("caller event", env["GITHUB_EVENT_NAME"], "workflow_dispatch")
    if not env["GITHUB_REF"].startswith("refs/heads/"):
        raise ValueError("Qualification requires a branch")
    for field, key in (("source_sha", "GITHUB_SHA"), ("run_id", "GITHUB_RUN_ID"),
                       ("run_attempt", "GITHUB_RUN_ATTEMPT"), ("verifier_sha", "VERIFIER_SHA")):
        require_equal(field, request[field], env[key])


def unpack(archive, source, verifier, run, attempt, hashes, ref):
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
        if qual["mode"] == "public":
            require_equal("public qualification ref", ref, "refs/heads/main")
        evidence_bytes = bundle.read("evidence.json")
        expect_sha("evidence.json", evidence_bytes, qual["evidence_sha256"])
        evidence = json.loads(evidence_bytes)
        require_equal("evidence commit", evidence["commit"], source)
        require_equal("evidence version", evidence["version"], qual["version"])
        require_equal("evidence archives", evidence["artifacts"], hashes)
        require_equal("evidence profile", evidence["environment"]["private_rehearsal"], qual["mode"] == "private")
        checksums = bundle.read("checksums.sha256")
        expect_sha("checksums.sha256", checksums, evidence["build_manifest_sha256"])
        expected_checksums = sorted(f"{sha}  {name}" for name, sha in hashes.items())
        require_equal("checksums.sha256", sorted(checksums.decode().splitlines()), expected_checksums)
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
    check_caller(request, os.environ)
    ref = os.environ["GITHUB_REF"]
    current = gh(f"runs/{run}/attempts/{attempt}")
    for key, expected in {"id": int(run), "head_sha": source, "run_attempt": int(attempt),
                          "event": "workflow_dispatch", "head_branch": ref.removeprefix("refs/heads/"),
                          "path": ".github/workflows/release-qualification.yml"}.items():
        require_equal(key, current[key], expected)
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

    mode = unpack(archive, source, verifier, run, attempt, hashes, ref)
    Path("identity.json").write_text(json.dumps({**request, "mode": mode}, sort_keys=True))


if __name__ == "__main__":
    main()
