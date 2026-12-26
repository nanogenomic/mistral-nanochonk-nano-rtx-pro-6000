#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Compile the zero-spill SM120 (RTX PRO 6000 Blackwell) clamped-ReLU2 + L2 persistence library.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_120a}"

"${NVCC}" -arch="${CUDA_ARCH}" -O3 -Xcompiler -fPIC -shared --ptxas-options=-v \
  -o "${SCRIPT_DIR}/libsm120_clamped_relu2_ops.so" \
  "${SCRIPT_DIR}/sm120_clamped_relu2_ops.cu"

echo "[build] Compiled ${SCRIPT_DIR}/libsm120_clamped_relu2_ops.so for ${CUDA_ARCH}"
