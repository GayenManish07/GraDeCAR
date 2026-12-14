#!/usr/bin/env bash
# Reproduce HAM10000 Symmetric Noise experiments (Table 4 of WACVW 2026 paper)
set -euo pipefail

DATA_DIR="${DATA_DIR:-/path/to/ham10000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/ham10000_symmetric}"
mkdir -p "${OUTPUT_ROOT}"

for RATE in 0.1 0.2 0.3 0.4 0.5; do
    echo "=== Running HAM10000 | Symmetric Noise Rate = ${RATE} ==="
    python main.py \
        --data_dir "${DATA_DIR}" \
        --num_classes 7 \
        --noise_type symmetric \
        --noise_rate "${RATE}" \
        --batch_size 32 \
        --n_epochs 50 \
        --contrastive_rounds 10 \
        --confidence_threshold 0.9 \
        --mixup_alpha 0.25 \
        --seed 7 \
        --no_qwk \
        --output_dir "${OUTPUT_ROOT}/rate_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/ham10000_sym_${RATE}.log"
done
