#!/usr/bin/env bash
# Backward-compatible entry point for existing Semantic verification commands.
set -euo pipefail
exec "$(dirname "${BASH_SOURCE[0]}")/run_instruct.sh" "$@"
