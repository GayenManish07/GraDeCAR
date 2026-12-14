#!/usr/bin/env bash
# Reproduce Table 5 Ablation Studies on APTOS 2019 (symmetric noise 0.1, 0.3, 0.5)
set -euo pipefail

DATA_DIR="${DATA_DIR:-/path/to/aptos_2019}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/ablations}"
mkdir -p "${OUTPUT_ROOT}"

VAL_ARGS=()
if [[ -f "${DATA_DIR}/val.csv" ]]; then
    VAL_ARGS=(--val_csv "${DATA_DIR}/val.csv")
fi

for RATE in 0.1 0.3 0.5; do
    CLEANLAB_CACHE="${OUTPUT_ROOT}/cleanlab_sym_${RATE}_seed7.pkl"
    COMMON_ARGS=(
        --data_dir "${DATA_DIR}"
        ${VAL_ARGS[@]+"${VAL_ARGS[@]}"}
        --num_classes 5
        --noise_type symmetric
        --noise_rate "${RATE}"
        --seed 7
        --cleanlab_cache_path "${CLEANLAB_CACHE}"
    )

    # 1. Only CNN
    python main.py "${COMMON_ARGS[@]}" --mode only_cnn \
        --output_dir "${OUTPUT_ROOT}/only_cnn_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/only_cnn_${RATE}.log"

    # 2. Only Contrastive
    python main.py "${COMMON_ARGS[@]}" --mode only_contrastive \
        --output_dir "${OUTPUT_ROOT}/only_contrastive_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/only_contrastive_${RATE}.log"

    # 3. Both CNNs
    python main.py "${COMMON_ARGS[@]}" --mode both_cnns \
        --output_dir "${OUTPUT_ROOT}/both_cnns_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/both_cnns_${RATE}.log"

    # 4. No Annealing
    python main.py "${COMMON_ARGS[@]}" --no_annealing \
        --output_dir "${OUTPUT_ROOT}/no_annealing_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/no_annealing_${RATE}.log"

    # 5. No Retraining
    python main.py "${COMMON_ARGS[@]}" --no_retraining \
        --output_dir "${OUTPUT_ROOT}/no_retraining_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/no_retraining_${RATE}.log"

    # 6. No MixUp
    python main.py "${COMMON_ARGS[@]}" --mixup_alpha 0.0 \
        --output_dir "${OUTPUT_ROOT}/no_mixup_${RATE}" \
        2>&1 | tee "${OUTPUT_ROOT}/no_mixup_${RATE}.log"
done
