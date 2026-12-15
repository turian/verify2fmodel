#!/usr/bin/env bash
set -euo pipefail
suite="$GITHUB_WORKSPACE/adapters/torchlean"
for package in torch2fmodel torchzimtohrli; do
  export UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/$package"
  python="$UV_PROJECT_ENVIRONMENT/bin/python"
  cd "$GITHUB_WORKSPACE/$package"
  if [[ ! -x "$python" ]]; then
    git rev-parse HEAD
    uv sync --locked --no-default-groups --no-install-project --python 3.12.12
    uv build --no-sources --sdist
    uv build --no-sources --wheel dist/*.tar.gz
    sha256sum dist/*.whl
    uv pip install --python "$python" --no-index --no-deps dist/*.whl
    uv pip install --python "$python" --exclude-newer 2026-12-01 --no-deps numpy pyyaml==6.0.3
  fi
  cd "$RUNNER_TEMP"
  "$python" -u "$suite/models.py" "$package"
done
