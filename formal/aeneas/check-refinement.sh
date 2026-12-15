#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
spec="$here/../lean"
original="${RUNNER_TEMP:?}/pcm-aeneas/five_sample_hit"
work=$(mktemp -d "$RUNNER_TEMP/pcm-refinement.XXXXXX")
lean -DwarningAsError=true --root="$spec" -o "$work/PcmBounds.olean" "$spec/PcmBounds.lean"
test -s "$original/PcmStart.olean"

check_proof() {
  local generated=$1
  shift
  LEAN_PATH="$generated:$work${LEAN_PATH:+:$LEAN_PATH}" lean -DwarningAsError=true "$@"
}

# Compile this support theorem against each generated PcmStart module independently.
compile_magnitude() {
  local generated=$1
  check_proof "$generated" --root="$here" -o "$generated/MagnitudeRefinement.olean" "$here/MagnitudeRefinement.lean"
}

compile_magnitude "$original"
if ! check_proof "$original" "$here/GateRefinement.lean" > "$work/proof.log" 2>&1; then
  cat "$work/proof.log" >&2
  python3 -I -B - "$work/proof.log" <<'PYFAIL'
from pathlib import Path
import sys
s = Path(sys.argv[1]).read_text()[:8000]
print("::error title=Lean scalar refinement::" + s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))
PYFAIL
  exit 1
fi
cat "$work/proof.log"
for theorem in pcm_magnitude_refines five_sample_hit_refines; do
  grep -Fx "'FirstSlice.Extracted.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/proof.log"
done

# Change only the comparison in a private copy. Both positive and negative
# controls must use a fresh translation and the same checked backend.
mkdir -p "$work/mutant/aeneas"
cp "$here/extract.sh" "$work/mutant/aeneas/"
cp -R "$here/../rust" "$work/mutant/rust"
python3 -I -B - "$work/mutant/rust/src/lib.rs" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1])
text = source.read_text()
old = "\n    sum > THRESHOLD\n}"
if text.count(old) != 1:
    raise SystemExit("Expected exactly one five-sample comparison as a Rust tail expression")
source.write_text(text.replace(old, old.replace(" > ", " >= ")))
PY
# Require the exact changed native outcome before accepting a theorem failure.
cp "$here/../rust/tests/scalar.rs" "$work/mutant/rust/tests/scalar.rs"
if cargo test --locked --offline --manifest-path "$work/mutant/rust/Cargo.toml" --test scalar \
    > "$work/native-mutant.log" 2>&1; then
  echo 'The native equality control did not detect the changed comparison' >&2
  exit 1
fi
grep -F 'sum=200 expected=false actual=true' "$work/native-mutant.log"
RUNNER_TEMP="$work/mutant" bash "$work/mutant/aeneas/extract.sh" five_sample_hit
changed="$work/mutant/pcm-aeneas/five_sample_hit"
lean -DwarningAsError=true --root="$changed" -o "$changed/PcmStart.olean" "$changed/PcmStart.lean"
compile_magnitude "$changed"
if ! check_proof "$changed" "$here/EqualityMutant.lean" > "$work/witness.log" 2>&1; then
  cat "$work/witness.log" >&2
  printf '::error title=Mutant equality witness::%s\n' "$(tr '\n' ' ' < "$work/witness.log")"
  exit 1
fi

cat "$work/witness.log"
grep -Fx "'inclusive_equality_hit' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/witness.log"
grep -Fx "'independent_equality_miss' does not depend on any axioms" "$work/witness.log"
status=0
check_proof "$changed" --json "$here/GateRefinement.lean" > "$work/mutant-errors.jsonl" 2>&1 || status=$?
if [[ $status != 1 ]]; then
  cat "$work/mutant-errors.jsonl" >&2
  echo "Expected Lean to reject the non-strict gate with exit 1, got $status" >&2
  exit 1
fi
python3 -I -B - "$work/mutant-errors.jsonl" "$here/GateRefinement.lean" <<'PY'
import json
from pathlib import Path
import re
import sys

proof = Path(sys.argv[2]).resolve()
source = proof.read_text().splitlines()
name = "five_sample_hit_refines"
start, = (i for i, line in enumerate(source) if line.startswith(f"theorem {name} "))
body, = (i for i in range(start, source.index("", start)) if source[i].endswith(":= by"))
position = {"line": body + 1, "column": source[body].rindex("by")}
expected_goal = (
    "decide (sum ≥ 200#i32) = decide (200 < "
    "(↑a).natAbs + (↑b).natAbs + (↑c).natAbs + (↑d).natAbs + (↑e).natAbs)"
)


def gate_failure(messages):
    # Lean also reports the two #print commands after a failed elaboration.
    # These messages are diagnostics only. We check axioms on the successful runs.
    reports = {"pcm_magnitude_refines", name}
    error = None
    for row in messages:
        if Path(row["fileName"]).resolve() != proof:
            return None
        data = row["data"]
        if row["severity"] == "information":
            report = re.fullmatch(
                r"'FirstSlice\.Extracted\.(\w+)' depends on axioms: \[[\w.,\s]+\]\n?", data
            )
            if not report or report[1] not in reports:
                return None
            if row["pos"]["line"] != source.index("#print axioms " + report[1]) + 1:
                return None
            reports.remove(report[1])
            continue
        if row["severity"] != "error" or error is not None or row["pos"] != position:
            return None
        if not data.startswith("unsolved goals\n") or re.search(r"timeout|timed out|heartbeats", data, re.I):
            return None
        goal = data.partition("⊢")[2]
        if data.count("⊢") != 1 or " ".join(goal.split()) != expected_goal:
            return None
        error = row
    return error


transcript = Path(sys.argv[1]).read_text()
rows = [json.loads(line) for line in transcript.splitlines()]
error = gate_failure(rows)
if error is None:
    raise SystemExit("Unexpected Lean mutant transcript:\n" + transcript)
for wrong in (
    [],
    [*rows, error],
    [dict(error, fileName="Other.lean")],
    [dict(error, pos={"line": start + 1, "column": 0})],
    [dict(error, data="unsolved goals\n⊢ 200 = 201")],
    [dict(error, data=error["data"].replace("≥", ">"))],
    [dict(error, data=re.sub(r"200\s+<", "200 ≤", error["data"]))],
    [dict(error, data=error["data"].replace("200", "201"))],
    [dict(error, data="(deterministic) timeout at 'whnf'")],
    [dict(error, data=error["data"] + "\n(deterministic) timeout")],
    [*rows, dict(error, data="unknown identifier")],
):
    if gate_failure(wrong) is not None:
        raise SystemExit("Accepted a missing, unrelated or duplicate proof failure")
print(f"Rejected FirstSlice.Extracted.{name} at {proof.name}:{body + 1}:{position['column']}")
print(error["data"])
PY

# Regenerate into a new directory even if the translator left files behind.
cp "$here/../rust/src/lib.rs" "$work/mutant/rust/src/lib.rs"
cmp "$here/../rust/src/lib.rs" "$work/mutant/rust/src/lib.rs"
cargo test --locked --offline --manifest-path "$work/mutant/rust/Cargo.toml" --test scalar
mkdir "$work/restored"
RUNNER_TEMP="$work/restored" bash "$work/mutant/aeneas/extract.sh" five_sample_hit
restored="$work/restored/pcm-aeneas/five_sample_hit"
cmp "$original/PcmStart.lean" "$restored/PcmStart.lean"
lean -DwarningAsError=true --root="$restored" -o "$restored/PcmStart.olean" "$restored/PcmStart.lean"
compile_magnitude "$restored"
check_proof "$restored" "$here/GateRefinement.lean" > "$work/restored.log"
cmp "$work/proof.log" "$work/restored.log"
echo "Restored Rust gate, generated Lean and both refinement checks passed."
