"""Exercise the exact same archive gate before a candidate exists."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile

from bundle import REPO, SDIST, WHEEL, unpack


class ArchiveHandoff(unittest.TestCase):
    def test_producer_envelope(self):
        source, verifier = "1" * 40, "2" * 40
        files = {WHEEL: b"synthetic wheel bytes", SDIST: b"synthetic sdist bytes"}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        evidence = b'{"test":"envelope fixture"}'
        qualification = dict(schema_version=1, repository=REPO, source_sha=source, run_id=3,
                             run_attempt=4, version="0.9.0", distribution="torch2fmodel",
                             mode="private", evidence_sha256=hashlib.sha256(evidence).hexdigest(),
                             artifacts={k: dict(sha256=hashes[k], size=len(v)) for k, v in files.items()},
                             verifier=dict(repository="turian/verify2fmodel", revision=verifier,
                                           job="Independent verifier", workflow=".github/workflows/verify-candidate.yml"))
        manifest = "".join(f"{h}  {k}\n" for k, h in hashes.items()).encode()
        files.update({"evidence.json": evidence, "qualification.json": json.dumps(qualification).encode(),
                      "checksums.sha256": manifest})
        before = Path.cwd()
        with tempfile.TemporaryDirectory() as scratch:
            os.chdir(scratch)
            try:
                for field in (None, SDIST, "evidence.json", "checksums.sha256", "unexpected"):
                    with self.subTest(field=field):
                        copy = files.copy()
                        if field:
                            copy[field] = b"changed"
                        with zipfile.ZipFile("candidate.zip", "w") as bundle:
                            for name, data in copy.items():
                                bundle.writestr(name, data)
                        args = ("candidate.zip", source, verifier, "3", "4", hashes)
                        if field:
                            reason = "artifact members" if field == "unexpected" else field
                            with self.assertRaisesRegex(ValueError, reason):
                                unpack(*args)
                        else:
                            self.assertEqual(unpack(*args), "private")
                            self.assertEqual(Path(WHEEL).read_bytes(), files[WHEEL])
            finally:
                os.chdir(before)


if __name__ == "__main__":
    unittest.main()
