#!/usr/bin/env bash
set -euo pipefail

suite="$GITHUB_WORKSPACE/verifier/adapters/release"
wheel=torch2fmodel-0.9.0-py3-none-any.whl
python="$RUNNER_TEMP/env/bin/python"

observe() { "$python" -I "$suite/observe.py" runtime.json > "$1"; }
install() { uv pip install --python "$python" --no-deps --no-index --reinstall "$1"; }
reject() {
  if ./check "$1" 2> difference; then
    echo "Unexpected passing control: $1" >&2
    exit 1
  fi
  grep -F "$2" difference
}

(cd "$GITHUB_WORKSPACE/verifier" && sha256sum --check formal/inputs.sha256 && \
  rustc --edition=2024 adapters/release/gate.rs -o "$RUNNER_TEMP/replay/gate" && \
  rustc --edition=2024 verification/compare.rs -o "$RUNNER_TEMP/replay/compare")
install "$wheel"
python3 -B "$suite/replay_gate.py" "$python" "$wheel"
observe original.tsv
./check original.tsv

awk -F '\t' 'BEGIN{OFS="\t"} $1=="retained" && ($2==1 || $2==2) {$2=3-$2} {print}' original.tsv > reordered.tsv
reject reordered.tsv 'retained: expected 1, observed 2'
sed '/^ADBB[[:space:]]/d' original.tsv > missing.tsv
reject missing.tsv 'expected field ADBB, observed raw'

python3 "$suite/controls.py" "$wheel" wrong
if python3 -IB - "$suite" "wrong/$wheel" "$WHEEL_SHA" 2> difference <<'PYHASH'
import pathlib, sys
sys.path.insert(0, sys.argv[1])
from bundle import expect_sha
expect_sha("wrong wheel", pathlib.Path(sys.argv[2]).read_bytes(), sys.argv[3])
PYHASH
then
  echo "A modified wheel passed the approved digest" >&2
  exit 1
fi
grep -F 'wrong wheel: expected' difference
install "wrong/$wheel"
observe wrong.tsv
reject wrong.tsv 'raw: expected'

install "$wheel"
observe restored.tsv
./check restored.tsv
cmp original.tsv restored.tsv
cat runtime.json
tail -n 4 restored.tsv

python3 -I - "$suite" <<'PY'
import hashlib, json, os, pathlib, sys
p = pathlib.Path
receipt = dict(schema_version=2, gate_sha256=hashlib.sha256(p("gate.json").read_bytes()).hexdigest(),
               profile="mcgill-v1r0-basic", candidate=json.loads(p("identity.json").read_text()),
               fixture="sustained-early-distortion", runtime=json.loads(p("runtime.json").read_text()),
               checker_sha256=hashlib.sha256((p(sys.argv[1]) / "check.rs").read_bytes()).hexdigest(),
               observations_sha256=hashlib.sha256(p("restored.tsv").read_bytes()).hexdigest(),
               reads=64, retained=63, values=dict(line.split("\t") for line in p("restored.tsv").read_text().splitlines()[-4:]),
               controls=["reorder", "omit", "changed-wheel-hash", "wrong-installed-score", "restore"])
line = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
digest = hashlib.sha256((line + "\n").encode()).hexdigest()
print(line)
print("Independent replay receipt SHA256", digest)
with open(os.environ["GITHUB_OUTPUT"], "a") as output:
    print(f"receipt_sha256={digest}", file=output)
with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
    print(f"Verified synthetic stereo CPU replay. Receipt SHA-256 `{digest}`.\n\n```json\n{line}\n```", file=summary)
PY
