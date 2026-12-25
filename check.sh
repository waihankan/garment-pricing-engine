#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

STRICT="${STRICT_CHECKS:-0}"

run_optional() {
  local tool="$1"
  shift
  if command -v "$tool" >/dev/null 2>&1; then
    "$tool" "$@"
  elif [ "$STRICT" = "1" ]; then
    echo "ERROR: required tool '$tool' not found on PATH (STRICT_CHECKS=1)" >&2
    exit 1
  else
    echo "WARN: '$tool' not installed locally; skipping (set STRICT_CHECKS=1 to require)" >&2
  fi
}

echo "==> [1/4] Secret scan (gitleaks)"
run_optional gitleaks git --redact=100 --no-banner .

echo "==> [2/4] GitHub Actions lint (actionlint)"
if compgen -G ".github/workflows/*.yml" >/dev/null; then
  run_optional actionlint .github/workflows/*.yml
fi

echo "==> [3/4] Python lint (ruff)"
RUFF_ARGS=(check --isolated --select E4,E7,E9,F --ignore E731,E741 .)
if command -v ruff >/dev/null 2>&1; then
  ruff "${RUFF_ARGS[@]}"
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff "${RUFF_ARGS[@]}"
elif [ "$STRICT" = "1" ]; then
  echo "ERROR: neither 'ruff' nor 'uvx' found on PATH (STRICT_CHECKS=1)" >&2
  exit 1
else
  echo "WARN: neither 'ruff' nor 'uvx' installed; falling back to py_compile" >&2
  python3 -m compileall -q inference_api.py study garment_upgrade tests
fi

echo "==> [4/4] CPU unit tests (pytest)"
if [ "${USE_ACTIVE_PYTHON:-0}" = "1" ] || ! command -v uv >/dev/null 2>&1; then
  python3 -m pytest -v
else
  uv run --no-project \
    --with numpy==2.4.6 \
    --with scipy==1.17.1 \
    --with pandas==3.1.1 \
    --with pyarrow==26.0.1 \
    --with huggingface_hub==0.36.2 \
    --with pytest==9.2.0 \
    pytest -v
fi

echo "All checks passed."
