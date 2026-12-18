#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/cuda_env.sh
export MAX_JOBS="${MAX_JOBS:-2}"
"${PYTHON:-python}" -m scripts.check_kernels parkpp "$@"
