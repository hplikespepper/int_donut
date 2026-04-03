#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=2,4,6,7
export NCCL_NVLS_ENABLE=0

DEVICES=4
BATCH_SIZE=16
NUM_WORKERS=16
DATA_ROOT="data/av2"
MAX_EPOCHS=60

CKPT_ROOT="ckpts"
LOG_ROOT="logs"

SEED=42
RUN_NAME="cc_a1b2c1d1d3_s${SEED}"
CKPT_DIR="${CKPT_ROOT}/${RUN_NAME}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Train ${RUN_NAME}"
echo "  refine_mode=cross_cache"
echo "  config=A1-B2-C1-D1+D3 (summary_cache=mean_mode, reader=dual, residual=conf_gate, scoring=prior_delta, soft_target=nll)"
echo "  devices=${DEVICES}, batch_size=${BATCH_SIZE}, num_workers=${NUM_WORKERS}"
echo "  target_max_epochs=${MAX_EPOCHS}"

if [[ -d "${CKPT_DIR}" ]] && find "${CKPT_DIR}" -maxdepth 1 -type f | grep -q .; then
    LATEST_CKPT=$(find "${CKPT_DIR}" -maxdepth 1 -type f | sort | tail -n 1)
    echo "  resume_from=${LATEST_CKPT}"
else
    echo "  resume_from=<none>; training will start from scratch"
fi

START_TIME=$(date +%s)

python train_donut.py \
    --name "${RUN_NAME}" \
    --data_root "${DATA_ROOT}" \
    --ckpt_root "${CKPT_ROOT}" \
    --log_root "${LOG_ROOT}" \
    --batch_size "${BATCH_SIZE}" \
    --devices "${DEVICES}" \
    --num_workers "${NUM_WORKERS}" \
    --max_epochs "${MAX_EPOCHS}" \
    --seed "${SEED}" \
    --refine_mode cross_cache \
    --over_predict 1 \
    --cross_cache_summary_cache mean_mode \
    --cross_cache_reader dual \
    --cross_cache_residual conf_gate \
    --cross_cache_scoring prior_delta \
    --cross_cache_soft_target nll

END_TIME=$(date +%s)
ELAPSED_MIN=$(( (END_TIME - START_TIME) / 60 ))
ELAPSED_SEC=$(( (END_TIME - START_TIME) % 60 ))
echo "Total elapsed time: ${ELAPSED_MIN}m ${ELAPSED_SEC}s"
