#!/usr/bin/env bash
set -euo pipefail

entry=${1:?expected a Rust entry point}
out="${RUNNER_TEMP:?}/pcm-aeneas/$entry"
crate="$(cd "$(dirname "$0")/../rust" && pwd)"
mkdir -p "$out/generated"
cd "$crate"
sysroot=$(rustc --print sysroot)
echo "::group::Charon $entry"
version=$(charon version)
printf 'Charon %s\n' "$version"
version_pattern='^[0-9]+\.[0-9]+\.[0-9]+ \(([0-9a-f]{40})\)$'
if [[ ! $version =~ $version_pattern || ${BASH_REMATCH[1]} != "${CHARON_REVISION:?}" ]]; then
  echo 'The Charon binary does not report the pinned revision' >&2
  exit 1
fi
charon cargo --preset=aeneas --sysroot="$sysroot" --start-from="crate::$entry" \
  --dest-file "$out/pcm_start.llbc" -- --lib --locked --offline
echo "::endgroup::"
echo "::group::Aeneas $entry"
aeneas -backend lean -abort-on-error -dest "$out/generated" "$out/pcm_start.llbc"
echo "::endgroup::"

mapfile -t modules < <(find "$out/generated" -type f -name '*.lean')
if [[ ${#modules[@]} != 1 ]]; then
  printf 'Expected a single generated module for %s, found %s\n' "$entry" "${#modules[@]}" >&2
  exit 1
fi
test -s "${modules[0]}"
cp "${modules[0]}" "$out/PcmStart.lean"
sha256sum "$out/pcm_start.llbc" "$out/PcmStart.lean"
echo "::group::Generated Lean for $entry"
cat "$out/PcmStart.lean"
echo "::endgroup::"

# Show the scalar directly in Actions annotations, which also exposes it through
# the check-run API. The larger scanner modules stay in the grouped step log.
if [[ $entry == five_sample_hit ]]; then
  text=$(<"$out/PcmStart.lean")
  text=${text//'%'/'%25'}
  text=${text//$'\r'/'%0D'}
  text=${text//$'\n'/'%0A'}
  printf '::notice title=Generated five_sample_hit::%s\n' "$text"
fi
