#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$here/build_gsrs.sh"
bash "$here/build_parkpp.sh" "$@"
