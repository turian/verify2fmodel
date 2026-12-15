#!/usr/bin/env bash
# Install dependencies only. The distribution under test is installed separately.
set -euo pipefail
suite=$(cd "$(dirname "$0")/../.." && pwd)
cd "$1"
revision=$(git rev-parse HEAD)
if [[ "$revision" == 491f4d35d0210c5cdd0daead2003980547bd8a46 ]]; then
  export UV_CONFIG_FILE="$suite/.github/producer-uv.toml"
else
  unset UV_CONFIG_FILE
fi
echo "Checking locked CPU runtime at $revision"
export UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/env"
uv sync --locked --no-default-groups --no-install-project --python 3.12.12
