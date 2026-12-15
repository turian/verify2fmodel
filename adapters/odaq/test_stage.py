"""Offline controls with synthetic files only. No decoder, network or scorer."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_stage


NOTICES = {"_detailed_license.csv": b"source,terms\n", "_license_disclaimer.txt": b"terms apply\n"}


@contextmanager
def synthetic_stage(stage, pairs):
    """Write and pin synthetic metadata. The caller supplies the payload files."""
    data = json.dumps({"pairs": pairs}).encode()
    (stage / "manifest.json").write_bytes(data)
    for name, content in NOTICES.items():
        (stage / name).write_bytes(content)
    pins = {name: hashlib.sha256(NOTICES[name]).hexdigest() for name in check_stage.NOTICES}
    with (
        patch.object(check_stage, "PIN", hashlib.sha256(data).hexdigest()),
        patch.dict(check_stage.NOTICES, pins),
    ):
        yield


class InventoryTests(unittest.TestCase):
    def test_original_notice_digests(self):
        # Check the unpatched pins against the ODAQ v1 inventory.
        # https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925
        self.assertEqual(check_stage.NOTICES, {
            "_detailed_license.csv": "b5092654bd141993f4209853c2378d67bac1bc67443ad2e5d5db19d653ec4608",
            "_license_disclaimer.txt": "15ec5b9ef55238eb137c61de1f45e1408f064a4cfb4adfbbd625848e166bfdb0",
        })


class StageTests(unittest.TestCase):
    def setUp(self):
        self.stage = Path(self.enterContext(TemporaryDirectory())) / "private-stage"
        self.stage.mkdir()
        self.manifest = self.stage / "manifest.json"
        self.ref, self.estimate = b"r" * 16, b"t" * 16
        a, b = (hashlib.sha256(x).hexdigest() for x in (self.ref, self.estimate))
        pair = dict(reference_sha256=a, estimate_sha256=b, samples_per_channel=2)
        self.payload = self.stage / f"{b}.f32le"
        (self.stage / f"{a}.f32le").write_bytes(self.ref)
        self.payload.write_bytes(self.estimate)
        self.enterContext(synthetic_stage(self.stage, [pair, pair]))
        self.assertEqual(check_stage.verify_stage(self.stage), 2)

    def rejected(self, reason, stage=None):
        with self.assertRaisesRegex(ValueError, reason) as caught:
            check_stage.verify_stage(stage or self.stage)
        self.assertNotIn("private-", str(caught.exception))

    def test_manifest(self):
        self.manifest.write_bytes(b'{"pairs": []}')
        self.rejected("unexpected ODAQ manifest")
        self.manifest.unlink()
        self.rejected("missing or linked ODAQ stage or manifest")
        result = subprocess.run([sys.executable, "-I", check_stage.__file__, self.stage],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "missing or linked ODAQ stage or manifest\n")

    def test_linked_root(self):
        linked = self.stage.with_name("private-link")
        linked.symlink_to(self.stage, target_is_directory=True)
        self.rejected("missing or linked ODAQ stage or manifest", linked)

    def test_linked_files(self):
        # Each link points at the original bytes so checking the digest alone would pass.
        files = [(self.manifest, "manifest"), (self.payload, "audio")]
        files.extend((self.stage / name, "license") for name in NOTICES)
        for path, reason in files:
            with self.subTest(file=path.suffix):
                original = path.rename(self.stage.parent / "private-original")
                path.symlink_to(original)
                self.rejected(reason)
                path.unlink()
                original.rename(path)
                self.assertEqual(check_stage.verify_stage(self.stage), 2)

    def test_notices(self):
        for name, original in NOTICES.items():
            with self.subTest(notice=name):
                path = self.stage / name
                path.unlink()
                self.rejected("license")
                path.write_bytes(b"")
                self.rejected("license")
                path.write_bytes(b"!" + original[1:])
                self.rejected("license")
                path.write_bytes(original)
                self.assertEqual(check_stage.verify_stage(self.stage), 2)

    def test_payload(self):
        self.payload.write_bytes(self.ref)
        self.rejected("unexpected PCM payload")
        for content in (self.estimate[:-1], b""):
            self.payload.write_bytes(content)
            self.rejected("truncated stereo audio")
        self.payload.unlink()
        self.rejected("missing, linked or truncated stereo audio")
        self.payload.write_bytes(self.estimate)
        self.assertEqual(check_stage.verify_stage(self.stage), 2)


if __name__ == "__main__":
    unittest.main()
