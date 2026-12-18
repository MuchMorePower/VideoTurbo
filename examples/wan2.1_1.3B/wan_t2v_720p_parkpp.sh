#!/usr/bin/env bash
set -euo pipefail
runner="$(dirname "${BASH_SOURCE[0]}")/../run.sh"
exec bash "$runner" wan2.1_1.3B PARK++ "$@"
