#!/usr/bin/env bash
# Reproduce Table 5 Ablation Studies on APTOS 2019 (symmetric noise 0.1, 0.3, 0.5)
set -euo pipefail

DATA_DIR="${DATA_DIR:-/path/to/aptos_2019}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/ablations}"
mkdir -p "${OUTPUT_ROOT}"

for RATE in 0.1 0.3 0.5; do
    # 1. Only CNN
    python main.py --data_dir "${DATA_DIR}" --num_classes 5 --noise_type symmetric --noise_rate "${RATE}" \
        --mode only_cnn --seed 7 --output_dir "${OUTPUT_ROOT}/only_cnn_${RATE}"

    # 2. Only Contrastive
    python main.py --data_dir "${DATA_DIR}" --num_classes 5 --noise_type symmetric --noise_rate "${RATE}" \
        --mode only_contrastive --seed 7 --output_dir "${OUTPUT_ROOT}/only_contrastive_${RATE}"

    # 3. Both CNNs
    python main.py --data_dir "${DATA_DIR}" --num_classes 5 --noise_type symmetric --noise_rate "${RATE}" \
        --mode both_cnns --seed 7 --output_dir "${OUTPUT_ROOT}/both_cnns_${RATE}"

    # 4. No Annealing
    python main.py --data_dir "${DATA_DIR}" --num_classes 5 --noise_type symmetric --noise_rate "${RATE}" \
        --no_annealing --seed 7 --output_dir "${OUTPUT_ROOT}/no_annealing_${RATE}"

    # 5. No Retraining
    python main.py --data_dir "${DATA_DIR}" --num_classes 5 --noise_type symmetric --noise_rate "${RATE}" \
        --no_retraining --seed 7 --output_dir "${OUTPUT_ROOT}/no_retraining_${RATE}"

    # 6. No MixUp
    python main.py --data_dir "${DATA_DIR}" --num_classes 5 --noise_type symmetric --noise_rate "${RATE}" \
        --mixup_alpha 0.0 --seed 7 --output_dir "${OUTPUT_ROOT}/no_mixup_${RATE}"
done
