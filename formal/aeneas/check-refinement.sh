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
  python3 - "$work/proof.log" <<'PYFAIL'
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
python3 - "$work/mutant/rust/src/lib.rs" <<'PY'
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
grep -F "'inclusive_equality_hit' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/witness.log"
grep -F "'independent_equality_miss' does not depend on any axioms" "$work/witness.log"
if check_proof "$changed" --json "$here/GateRefinement.lean" > "$work/mutant-errors.jsonl"; then
  echo 'The original refinement unexpectedly passed against the non-strict gate' >&2
  exit 1
fi
python3 - "$work/mutant-errors.jsonl" "$here/GateRefinement.lean" <<'PY'
import json
from pathlib import Path
import sys
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
source = Path(sys.argv[2]).read_text().splitlines()
begin = next(i for i, line in enumerate(source, 1) if line.startswith("theorem five_sample_hit_refines"))
end = next(i for i, line in enumerate(source, 1) if i > begin and line.startswith("#print axioms"))
errors = [row for row in rows if row.get("severity") == "error"]
if not errors or any(not begin <= row["pos"]["line"] < end for row in errors):
    raise SystemExit("Mutation caused an unexpected diagnostic: " + repr(errors))
print("The regenerated non-strict Rust gate returns true at equality; the original refinement fails.")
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
