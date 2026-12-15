"""Exercise the archive and caller checks without contacting Actions."""
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from bundle import REPO, SDIST, WHEEL, check_caller, unpack


class ArchiveHandoff(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(scratch))
        self.source, self.verifier = "1" * 40, "2" * 40
        self.branch = "refs/heads/rehearsal"
        self.files = {WHEEL: b"synthetic wheel bytes", SDIST: b"synthetic sdist bytes"}
        self.hashes = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        self.manifest = "".join(f"{h}  {k}\n" for k, h in self.hashes.items()).encode()

    def handoff(self, *, mode="private", ref=None, evidence=None, qualification=None, changed=None):
        # Rebind the digest after changing a field so a stale hash cannot explain a rejection.
        cpu = dict(commit=self.source, version="0.9.0", artifacts=self.hashes,
                   build_manifest_sha256=hashlib.sha256(self.manifest).hexdigest(),
                   environment={"private_rehearsal": mode == "private"})
        cpu.update(evidence or {})
        encoded = json.dumps(cpu).encode()
        record = dict(schema_version=1, repository=REPO, source_sha=self.source, run_id=3,
                      run_attempt=1, version="0.9.0", distribution="torch2fmodel",
                      mode=mode, evidence_sha256=hashlib.sha256(encoded).hexdigest(),
                      artifacts={k: dict(sha256=self.hashes[k], size=len(v)) for k, v in self.files.items()},
                      verifier=dict(repository="turian/verify2fmodel", revision=self.verifier,
                                    job="Independent verifier", workflow=".github/workflows/verify-candidate.yml"))
        record.update(qualification or {})
        files = {**self.files, "evidence.json": encoded, "qualification.json": json.dumps(record).encode(),
                 "checksums.sha256": self.manifest}
        if changed:
            files[changed] = b"changed"
        with zipfile.ZipFile("candidate.zip", "w") as bundle:
            for name, data in files.items():
                bundle.writestr(name, data)
        return unpack("candidate.zip", self.source, self.verifier, "3", "1", self.hashes, ref or self.branch)

    def test_only_same_run_caller(self):
        request = dict(source_sha=self.source, verifier_sha=self.verifier, run_id="3", run_attempt="1")
        env = dict(GITHUB_REPOSITORY=REPO, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF=self.branch,
                   GITHUB_SHA=self.source, VERIFIER_SHA=self.verifier, GITHUB_RUN_ID="3", GITHUB_RUN_ATTEMPT="1")
        for key, value, diagnostic in (
            ("GITHUB_REPOSITORY", "turian/verify2fmodel", "caller repository"),
            ("GITHUB_EVENT_NAME", "push", "caller event"),
            ("GITHUB_REF", "refs/tags/main", "requires a branch"),
            ("GITHUB_SHA", self.verifier, "source_sha"),
            ("VERIFIER_SHA", self.source, "verifier_sha"),
            ("GITHUB_RUN_ID", "4", "run_id"),
            ("GITHUB_RUN_ATTEMPT", "2", "run_attempt"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, diagnostic):
                check_caller(request, {**env, key: value})
        check_caller(request, env)

    def test_producer_envelope(self):
        for field in (WHEEL, SDIST, "evidence.json", "checksums.sha256", "unexpected"):
            reason = "artifact members" if field == "unexpected" else field
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                self.handoff(changed=field)
        for field, value in (("run_attempt", True), ("run_id", 3.0), ("source_sha", "0" * 40)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.handoff(qualification={field: value})
        self.assertEqual(self.handoff(), "private")
        for name, data in self.files.items():
            self.assertEqual(Path(name).read_bytes(), data)

    def test_evidence_belongs_to_candidate(self):
        for key, value, diagnostic in (
            ("commit", "0" * 40, "evidence commit"),
            ("version", "0.8.0", "evidence version"),
            ("artifacts", {**self.hashes, WHEEL: "0" * 64}, "evidence archives"),
            ("environment", {"private_rehearsal": False}, "evidence profile"),
            ("build_manifest_sha256", "0" * 64, "checksums.sha256"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, diagnostic):
                self.handoff(evidence={key: value})
        with self.assertRaisesRegex(ValueError, "public qualification ref"):
            self.handoff(mode="public")
        self.assertEqual(self.handoff(mode="public", ref="refs/heads/main"), "public")


if __name__ == "__main__":
    unittest.main()
