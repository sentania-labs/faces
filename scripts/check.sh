#!/usr/bin/env bash
# Fast checks, the same in CI and locally: syntax and the tests that need no model.
# Needs python3 with pytest, numpy, pillow, fastapi, httpx.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m compileall -q app tests
python3 -m pytest -q tests
