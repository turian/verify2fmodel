#!/usr/bin/env bash
# Invoke the heavy checks directly on the worker. Waiting on this job here would deadlock.
set -euo pipefail
if [[ ${GITHUB_ACTIONS:-} != true ]]; then
  echo "BLOCKED run the boundary workflow on GitHub Actions" >&2
  exit 2
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

sha256sum --strict --check formal/inputs.sha256
rustc --edition=2024 --test src/bin/suite.rs -o "$work/receipt-tests"
"$work/receipt-tests"

fixtures() {
  cargo test --offline --locked --manifest-path formal/rust/Cargo.toml \
    --test boundaries -- --format pretty --test-threads=1 | tee "$work/fixtures"
  grep -Fxq 'test strict_equality ... ok' "$work/fixtures"
  grep -Fxq 'test later_hit_in_the_first_active_block ... ok' "$work/fixtures"
}
fixtures
lean -DwarningAsError=true formal/lean/PcmBounds.lean

# The short-prefix branch also compares the sum. Mutate only the complete window.
mkdir -p "$work/src" "$work/tests"
cp formal/rust/Cargo.{toml,lock} "$work/"
cp formal/rust/tests/boundaries.rs "$work/tests/"
test "$(grep -Fxc '    sum > THRESHOLD' formal/rust/src/lib.rs)" = 1
sed 's/^    sum > THRESHOLD$/    sum >= THRESHOLD/' formal/rust/src/lib.rs > "$work/src/lib.rs"
if cargo test --offline --locked --manifest-path "$work/Cargo.toml" \
    --test boundaries -- --exact strict_equality > "$work/rejection" 2>&1; then
  cat "$work/rejection" >&2
  echo "The inclusive threshold unexpectedly passed" >&2
  exit 1
fi
cat "$work/rejection"
grep -Fxq 'test strict_equality ... FAILED' "$work/rejection"
grep -Fxq 'assertion `left == right` failed: equality at 200 must be inactive' "$work/rejection"
grep -Fq 'left: Ok(Some(Start { sample: 0, frame: 0 }))' "$work/rejection"
grep -Fq 'right: Ok(None)' "$work/rejection"
grep -Fq '0 passed; 1 failed' "$work/rejection"
echo "The equality witness rejected the inclusive threshold."
fixtures

# The archive records the inclusive end, even for an empty frame range.
reverse() {
  cargo test --offline --locked --manifest-path formal/rust/Cargo.toml \
    --test reverse -- --format pretty --test-threads=1 | tee "$work/reverse"
  grep -Fxq 'test nine_sample_reverse_endpoint ... ok' "$work/reverse"
  grep -Fxq 'test complete_window_endpoints ... ok' "$work/reverse"
  grep -Fxq 'test short_and_mismatched_inputs ... ok' "$work/reverse"
}
reverse
cp formal/rust/src/lib.rs "$work/src/lib.rs"
sed 's/return Ok(Some(upper));/return Ok(Some(upper + 1));/' \
  formal/rust/tests/reverse.rs > "$work/tests/reverse.rs"
if cargo test --offline --locked --manifest-path "$work/Cargo.toml" \
    --test reverse -- --exact nine_sample_reverse_endpoint > "$work/off-by-one" 2>&1; then
  cat "$work/off-by-one" >&2
  echo "An exclusive endpoint passed the inclusive comparison" >&2
  exit 1
fi
cat "$work/off-by-one"
grep -Fq 'prefix-9 inclusive upper endpoint' "$work/off-by-one"
grep -Fq 'left: Ok(Some(9))' "$work/off-by-one"
grep -Fq 'right: Ok(Some(8))' "$work/off-by-one"
grep -Fq '0 passed; 1 failed' "$work/off-by-one"
reverse
lean -DwarningAsError=true formal/lean/ReverseEndpoint.lean
lean -DwarningAsError=true Challenge.lean

# Import the public Lean model from a separate package pinned to this checkout.
mkdir "$work/consumer" "$work/source"
git archive HEAD | tar -x -C "$work/source"
(cd "$work/source/results/torch2fmodel/0.9.0" && sha256sum --strict --check record.sha256)
cp "$work/source/lean-toolchain" "$work/consumer/"
cat > "$work/consumer/lakefile.toml" <<'TOML'
name = "consumer"
[[require]]
name = "verify2fmodel"
path = "../source"
[[lean_lib]]
name = "Check"
TOML
cat > "$work/consumer/Check.lean" <<'LEAN'
import Model
open FirstSlice.PcmBounds
example : fiveSampleHit 40 40 40 40 40 = false := by decide
example : fiveSampleHit 40 40 40 40 41 = true := by decide
LEAN
(cd "$work/consumer" && lake --keep-toolchain update && lake build Check)
