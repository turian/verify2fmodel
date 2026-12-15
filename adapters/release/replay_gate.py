"""We check one complete mono window and require each fault to change exactly one row."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from bundle import expect_sha, require_equal
from controls import rewrite_wheel

SUITE = Path(__file__).resolve().parent
FAULTS = {
    "inclusive": (b".sum(dim=-1) > 200", b".sum(dim=-1) >= 200",
                  "sum=200: expected [[0,0],[]], observed [[0,4],[]]\n"),
    "narrow": (b".to(torch.int32).abs()", b".abs().to(torch.int32)",
               "sum=32768: expected [[0,4],[]], observed [[0,0],[]]\n"),
}


def check(result, wheel_sha, hashes, error=""):
    require_equal("gate wheel", result["wheel_sha256"], wheel_sha)
    rows = result["rows"]
    require_equal("ordered gate operands", [row["pcm_sha256"] for row in rows], hashes)
    values = "".join(json.dumps([row["bounds"], row["frames"]], separators=(",", ":")) + "\n"
                     for row in rows)
    verdict = subprocess.run(["./gate", "check"], input=values, text=True, stderr=subprocess.PIPE)
    require_equal("gate differences", verdict.stderr, error)
    require_equal("gate status", verdict.returncode, 1 if error else 0)


def reject_stale_rows(original, approved, hashes):
    a, b, c, d = original["rows"]
    # The first two cases have identical public answers. Only the operand hashes distinguish them.
    for rows in ([a, c, d], [a, a, c, d], [b, a, c, d],
                 [dict(a, pcm_sha256="0" * 64), b, c, d]):
        try:
            check(dict(original, rows=rows), approved, hashes)
        except ValueError as err:
            if str(err).startswith("ordered gate operands:"):
                continue
            raise
        raise ValueError("Gate accepted missing, duplicate, reordered or stale operands")


def main():
    python, archive = sys.argv[1:]
    wheel = Path(archive)
    candidate = json.loads(Path("identity.json").read_text())
    approved = candidate["wheel_sha256"]
    require_equal("candidate wheel", approved, os.environ["WHEEL_SHA"])
    pcm = subprocess.check_output(["./gate", "inputs"])
    hashes = [sha256(pcm[i:i + 10]).hexdigest() for i in range(0, len(pcm), 10)]

    def observe(path):
        return json.loads(subprocess.check_output(
            [python, "-I", "-B", SUITE / "observe_gate.py", path], input=pcm))

    def install(path, digest):
        expect_sha("gate install", path.read_bytes(), digest)
        subprocess.run(["uv", "pip", "install", "--python", python, "--no-deps", "--no-index",
                        "--reinstall", "--no-cache", path], check=True)

    # The preceding install in replay.sh uses the authenticated archive.
    original = observe(wheel)
    check(original, approved, hashes)
    reject_stale_rows(original, approved, hashes)
    controls = {}
    try:
        for fault, (old, new, error) in FAULTS.items():
            def change(source):
                require_equal(f"{fault} mutation sites", source.count(old), 1)
                return source.replace(old, new)

            path = rewrite_wheel(wheel, Path(fault), "torch2fmodel/frames.py", change)
            digest = sha256(path.read_bytes()).hexdigest()
            install(path, digest)
            changed = observe(path)
            check(changed, digest, hashes, error)
            controls[fault] = dict(wheel_sha256=digest, module_sha256=changed["module_sha256"],
                                   difference=error.strip())
    finally:
        install(wheel, approved)
        restored = observe(wheel)
        check(restored, approved, hashes)
        require_equal("restored gate", restored, original)

    receipt = dict(schema_version=1, call="torch2fmodel.mcgill_frames", shape=[1, 5], dtype="PCM16LE",
                   source_sha=candidate["source_sha"], verifier_sha=candidate["verifier_sha"],
                   checker_sha256=sha256((SUITE / "gate.rs").read_bytes()).hexdigest(),
                   **original, controls=controls, restored=True)
    line = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    print("Five-sample gate", line)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(f"Verified four mono CPU windows and restored the wheel.\n\n```json\n{line}\n```\n", file=summary)


if __name__ == "__main__":
    main()
