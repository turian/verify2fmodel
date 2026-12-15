#!/usr/bin/env bash
# Stage only on an ephemeral hosted worker. Follow Lean's per-binary
# namespace policy (leanprover/lean-eval, scripts/install_bwrap.sh).
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
sudo apt-get -qq update
sudo apt-get -qy install --no-install-recommends meson ninja-build libcap-dev
curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 -o source.tar.xz \
    https://github.com/containers/bubblewrap/releases/download/v0.13.1/bubblewrap-0.13.1.tar.xz
echo '0e85c8702248b8dd64144f594147553650cdd0e4c951690345faace79c217c4d  source.tar.xz' | sha256sum -c -
tar -xf source.tar.xz
meson setup build bubblewrap-0.13.1 -Dselinux=disabled -Dman=disabled \
    -Dbash_completion=disabled -Dzsh_completion=disabled -Dtests=false
ninja -C build
sudo install -D -o root -g root -m 0755 build/bwrap /opt/lean-check/bin/bwrap

# Ubuntu 24.04 restricts unprivileged user namespaces. Grant userns
# only to the installed binary, leaving the system-wide setting intact.
if [[ $(sysctl -n kernel.apparmor_restrict_unprivileged_userns) == 1 ]]; then
    sudo apparmor_parser -r <<'PROFILE'
abi <abi/4.0>,
include <tunables/global>
profile lean-check-bwrap /opt/lean-check/bin/bwrap flags=(unconfined) {
  userns,
}
PROFILE
fi
/opt/lean-check/bin/bwrap --version
# Exercise the per-binary namespace grant with a read-only view before Lake.
/opt/lean-check/bin/bwrap --unshare-user --unshare-pid --ro-bind / / -- /usr/bin/true
echo 'COMPARATOR_BWRAP=/opt/lean-check/bin/bwrap' >> "$GITHUB_ENV"
