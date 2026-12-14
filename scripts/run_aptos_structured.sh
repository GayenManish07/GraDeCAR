#!/usr/bin/env bash
# Reproduce APTOS 2019 Structured Noise experiments (Table 2 of WACVW 2026 paper)
set -euo pipefail

DATA_DIR="${DATA_DIR:-/path/to/aptos_2019}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/aptos_structured}"
mkdir -p "${OUTPUT_ROOT}"

for RATE in 0.1 0.2 0.3 0.4 0.5; do
    echo "=== Running APTOS 2019 | Structured Noise Rate = ${RATE} ==="
    python main.py \
        --data_dir "${DATA_DIR}" \
        --num_classes 5 \
        --noise_type structured \
        --noise_rate "${RATE}" \
        --batch_size 32 \
        --n_epochs 30 \
        --contrastive_rounds 10 \
        --confidence_threshold 0.9 \
        --mixup_alpha 0.25 \
        --seed 7 \
        --output_dir "${OUTPUT_ROOT}/rate_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/structured_${RATE}.log"
done
