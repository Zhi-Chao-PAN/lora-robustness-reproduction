"""Check the release audit's exit status with a synthetic bundle."""

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDITS = [
    "verify_public_bundle.py",
    "verify_public_source_replay.py",
    "verify_public_upstream_replay.py",
]
STUB = """from pathlib import Path
import os

name = Path(__file__).name
with Path("calls").open("a") as calls:
    print(name, file=calls)
if name == os.environ["FAIL_AUDIT_SCRIPT"]:
    raise SystemExit(7)
"""


class PublicAuditCommandTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bundle = Path(temp.name) / "public bundle"
        self.bundle.mkdir()
        shutil.copyfile(ROOT / "audit_public.sh", self.bundle / "audit_public.sh")
        for script in AUDITS:
            (self.bundle / script).write_text(STUB, encoding="utf-8")
        self.sample = self.bundle / "sample.txt"
        self.sample.write_bytes(b"synthetic evidence\n")
        digest = hashlib.sha256(self.sample.read_bytes()).hexdigest()
        (self.bundle / "SHA256SUMS").write_text(f"{digest}  ./sample.txt\n", encoding="ascii")

    def assert_audit(self, expected_calls, *, success, failing_script=""):
        calls = self.bundle / "calls"
        calls.write_text("", encoding="ascii")
        result = subprocess.run(
            ["sh", self.bundle / "audit_public.sh"], cwd=self.bundle.parent,
            env={**os.environ, "FAIL_AUDIT_SCRIPT": failing_script},
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        self.assertEqual(calls.read_text(encoding="ascii").splitlines(), expected_calls)

    def test_all_checks_pass(self):
        self.assert_audit(AUDITS, success=True)

    def test_bad_checksum_stops_before_audits(self):
        self.sample.write_bytes(b"changed\n")
        self.assert_audit([], success=False)

    def test_malformed_manifest_line_stops_before_audits(self):
        with (self.bundle / "SHA256SUMS").open("a", encoding="ascii") as manifest:
            manifest.write("malformed digest line\n")
        self.assert_audit([], success=False)

    def test_each_audit_failure_stops_the_command(self):
        for index, script in enumerate(AUDITS):
            with self.subTest(script=script):
                self.assert_audit(AUDITS[:index + 1], success=False, failing_script=script)


if __name__ == "__main__":
    unittest.main()
