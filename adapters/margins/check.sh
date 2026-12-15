#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
rustc --edition=2021 --test check.rs -o "$work/tests"
"$work/tests"
python3 -B test_records.py
rustc --edition=2021 check.rs -o "$work/check"
# At frames 7, 8 and 9 we place the lower neighbor, equality and the upper neighbor.
printf '%s\n' '7 1 101.0 3fdfffffffffffff 3fe0000000000000 3fe0000000000001' |
    "$work/check" | grep -Fxq '0 3 1 1 1 8 -54@7 -53@9 3 high 6 0 false'
if (( $# )); then
    python3 -B records.py "$work/check" "$@"
fi
