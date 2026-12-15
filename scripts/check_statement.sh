#!/usr/bin/env bash
# Run from the repository root on a staged Linux worker.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
source_file=formal/lean/PcmBounds.lean

# Use only the committed Lean inputs. Build from scratch, without a
# solution cache or generated challenge from the candidate.
cp lean-toolchain lakefile.toml lake-manifest.json comparator.json Challenge.lean "$work/"
mkdir -p "$work/formal/lean"
reverse=formal/lean/ReverseEndpoint.lean
cp "$source_file" "$reverse" formal/lean/Model.lean "$work/formal/lean/"
sha256sum Challenge.lean comparator.json "$reverse"

check_kernels() {
    local phase=$1
    echo "Checking the $phase proof with all six kernels."
    (cd "$work" && lake comparator --paranoid) 2>&1 | tee "$work/$phase.log"
    # Pin the complete ordered list, including multiplicity, for Lean 4.36.0.
    grep -E ' kernel .* the solution$' "$work/$phase.log" > "$work/$phase.kernels"
    diff -u - "$work/$phase.kernels" <<'KERNELS'
Lean paranoid kernel accepts the solution
lean4lean kernel accepts the solution
nanoda kernel accepts the solution
con-leche kernel accepts the solution
con-ron kernel accepts the solution
Lean default kernel accepts the solution
KERNELS
}

require_rejection() {
    local expected=$1 status=0
    (cd "$work" && lake comparator) > "$work/rejection.log" 2>&1 || status=$?
    cat "$work/rejection.log"
    test "$status" = 1
    test "$(grep '^error:' "$work/rejection.log")" = "error: $expected"
}

# Two slow lake checks and two six-kernel runs dominate this replay.
# Measure each separately instead of treating the five phases as equal.
SECONDS=0
progress() {
    printf 'Lean %d/5 complete | %s | elapsed %ss | remaining %s\n' "$1" "$2" "$SECONDS" "$3" >&2
}
progress 0 "original" unavailable
(cd "$work" && lake check)
check_start=$SECONDS
check_kernels original
kernels=$((SECONDS - check_start))
progress 1 "weaker magnitude bound" "~${SECONDS}s"

# Weaken the claim and restrict the first two samples to equality.
# A build error, rejected axiom, or unavailable sandbox earns no credit.
sed 's/^theorem fiveMagnitudeSum_le (a b c d e : Int)/theorem fiveMagnitudeSum_le (a b c d e : Int) (_same : a = b)/' \
    "$source_file" > "$work/$source_file"
(cd "$work" && lake check)
require_rejection "Challenge and solution theorem statement do not match: 'FirstSlice.PcmBounds.fiveMagnitudeSum_le'"

progress 2 "extra axiom" "~${kernels}s plus two rejection checks"
# Start again from the original. Assume the helper's bound instead of
# proving it. The target theorem, its proof and the allowlist stay intact.
sed '/^private theorem pcm16MagnitudeBound /,/^  cases x /{
    s/^private theorem /axiom /
    s/ := by$//
    /^  cases x /d
}' "$source_file" > "$work/$source_file"
require_rejection "Illegal axiom detected: 'FirstSlice.PcmBounds.pcm16MagnitudeBound'"

cp "$source_file" "$work/$source_file"

progress 3 "weaker reverse endpoint" "~${kernels}s plus one rejection check"
# Restrict the reverse theorem to identical channels. The proof still
# elaborates, but can no longer cover the nine-sample stereo case.
sed 's/^theorem reverse_correct (l r : Channel)/theorem reverse_correct (l r : Channel) (_mono : l = r)/' \
    "$reverse" > "$work/$reverse"
(cd "$work" && lake build Model)
require_rejection "Challenge and solution theorem statement do not match: 'FirstSlice.Historical.reverse_correct'"
cp "$reverse" "$work/$reverse"
progress 4 "restored statements" "~${kernels}s"
check_kernels restored
progress 5 "verified" 0s
echo "We rejected two weaker statements and the unapproved axiom, then rechecked the originals."
