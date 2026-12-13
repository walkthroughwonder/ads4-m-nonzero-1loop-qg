#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

MODE="${1:---verify-fast}"
PY="${PYTHON:-python3}"

case "$MODE" in
  --verify-fast)
    echo "=== Paper VII Fast Verification (--no-write, zero repo mutation) ==="
    "$PY" -u src/verify_all_paper7.py --verify-fast
    ;;
  --full)
    echo "=== Paper VII Full Reproduction (recomputing all JSONs + figure) ==="
    "$PY" -u src/verify_all_paper7.py --full
    ;;
  *)
    echo "Usage: bash reproduce_all.sh [--verify-fast|--full]"
    exit 2
    ;;
esac
