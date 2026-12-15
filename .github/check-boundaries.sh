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
