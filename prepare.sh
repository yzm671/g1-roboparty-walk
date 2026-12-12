#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PROJECT_ROOT:?}" "${LAFAN_DIR:?}" "${GMR_PYTHON:?}" "${UV_PROJECT_ENVIRONMENT:?}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MULTI_DATA="$PROJECT_ROOT/data/g1_multi_v1"
mkdir -p "$MULTI_DATA/refs"
nice -n 10 "$GMR_PYTHON" -IB ik.py
nice -n 10 "$UV_PROJECT_ENVIRONMENT/bin/python" -B prepare.py
