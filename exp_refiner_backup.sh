#!/bin/bash
set -euo pipefail

# =================================================================
# DONUT 轻量化 Refiner 实验脚本
# 方案 A (rep1) / B (tm1) / C (shared) / D (mlp) + full baseline
# 方案 E (cross_cache) / F (cross_recompute)
# 评估策略: over_predict=1, 2 seeds, 主指标 b-minFDE / minFDE / minADE / MR
# =================================================================

# --------------- 环境配置 (根据实际硬件修改) ---------------
export CUDA_VISIBLE_DEVICES=0,1,5,6
export NCCL_NVLS_ENABLE=0

DEVICES=4
BATCH_SIZE=16
NUM_WORKERS=16
DATA_ROOT="data/av2"
MAX_EPOCHS=1

CKPT_ROOT="ckpts"
LOG_ROOT="logs"
RESULT_ROOT="results/refiner_ablation"

SEEDS=(0 42)

# --------------- 实验方案定义 ---------------
# RUN_EXPERIMENTS: 本次需要实际执行 train/eval 的方案
# SUMMARY_EXPERIMENTS: 需要纳入最终汇总的全部方案（包括历史已完成结果）
# 格式: "name refine_mode [extra_args...]"
EXPERIMENTS=(
    # "full    full"
    # "rep1    rep1"
    # "tm1     tm1"
    "cross_cache_top1w01 cross_cache --top1_cls_loss_weight 0.1"
    "cross_cache_top1w02 cross_cache --top1_cls_loss_weight 0.2"
    # "cross_cache cross_cache"
    # "cross_recompute cross_recompute"
    # "shared  shared"
    # "mlp     mlp"
)

SUMMARY_EXPERIMENTS=(
    "full    full"
    "rep1    rep1"
    "tm1     tm1"
    "cross_cache cross_cache"
    "cross_cache_top1w01 cross_cache"
    "cross_cache_top1w02 cross_cache"
    "cross_recompute cross_recompute"
    "shared  shared"
    "mlp     mlp"
)

# --------------- 辅助函数 ---------------
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_train() {
    local exp_name="$1"
    local refine_mode="$2"
    local seed="$3"
    shift 3
    local run_name="${exp_name}_s${seed}"

    log "=== TRAIN: ${run_name} (refine_mode=${refine_mode}, seed=${seed}) ==="

    local start_ts
    start_ts=$(date +%s)

    python train_donut.py \
        --name "${run_name}" \
        --data_root "${DATA_ROOT}" \
        --ckpt_root "${CKPT_ROOT}" \
        --log_root "${LOG_ROOT}" \
        --batch_size "${BATCH_SIZE}" \
        --devices "${DEVICES}" \
        --num_workers "${NUM_WORKERS}" \
        --max_epochs "${MAX_EPOCHS}" \
        --seed "${seed}" \
        --refine_mode "${refine_mode}" \
        --over_predict 1 \
        "$@"

    local end_ts
    end_ts=$(date +%s)
    local elapsed=$(( end_ts - start_ts ))

    # Save training wall-clock time
    local time_file="${RESULT_ROOT}/${run_name}/train_time.txt"
    mkdir -p "$(dirname "${time_file}")"
    echo "${elapsed}" > "${time_file}"
    log "  Training done in $((elapsed / 60))m $((elapsed % 60))s"
}

run_eval() {
    local exp_name="$1"
    local refine_mode="$2"
    local seed="$3"
    shift 3
    local run_name="${exp_name}_s${seed}"
    local result_file="${RESULT_ROOT}/${run_name}/eval_results.json"

    log "=== EVAL: ${run_name} ==="

    mkdir -p "$(dirname "${result_file}")"

    python eval_donut.py \
        --name "${run_name}" \
        --data_root "${DATA_ROOT}" \
        --ckpt_root "${CKPT_ROOT}" \
        --batch_size 8 \
        --num_workers "${NUM_WORKERS}" \
        --refine_mode "${refine_mode}" \
        --over_predict 1 \
        --result_file "${result_file}" \
        "$@"

    # Append training wall-clock time to result JSON
    local time_file="${RESULT_ROOT}/${run_name}/train_time.txt"
    if [[ -f "${time_file}" ]]; then
        local train_sec
        train_sec=$(cat "${time_file}")
        python -c "
import json, pathlib
p = pathlib.Path('${result_file}')
d = json.loads(p.read_text())
d['train_wall_clock_sec'] = ${train_sec}
p.write_text(json.dumps(d, indent=2))
"
    fi

    log "  Results saved to ${result_file}"
}

# --------------- 汇总函数 ---------------
summarize() {
    log "=== SUMMARY ==="

    local summary_file="${RESULT_ROOT}/summary.csv"
    echo "experiment,seed,val_Brier,val_minFDE,val_minADE,val_MR,train_wall_clock_sec,eval_time_sec,gpu_peak_memory_MB,total_params" \
        > "${summary_file}"

    for exp_line in "${SUMMARY_EXPERIMENTS[@]}"; do
        read -r exp_name refine_mode <<< "${exp_line}"
        for seed in "${SEEDS[@]}"; do
            local run_name="${exp_name}_s${seed}"
            local result_file="${RESULT_ROOT}/${run_name}/eval_results.json"
            if [[ -f "${result_file}" ]]; then
                python -c "
import json
d = json.loads(open('${result_file}').read())
print(','.join([
    '${exp_name}', '${seed}',
    str(d.get('val_Brier', '')),
    str(d.get('val_minFDE', '')),
    str(d.get('val_minADE', '')),
    str(d.get('val_MR', '')),
    str(d.get('train_wall_clock_sec', '')),
    str(d.get('eval_time_sec', '')),
    str(d.get('gpu_peak_memory_MB', '')),
    str(d.get('total_params', '')),
]))
" >> "${summary_file}"
            else
                log "  WARNING: ${result_file} not found, skipping."
            fi
        done
    done

    log "Summary written to ${summary_file}"

    # Also compute per-experiment mean across seeds
    local mean_file="${RESULT_ROOT}/summary_mean.csv"
    python -c "
import csv
from collections import defaultdict

rows = defaultdict(list)
with open('${summary_file}') as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows[row['experiment']].append(row)

metric_cols = ['val_Brier', 'val_minFDE', 'val_minADE', 'val_MR',
               'train_wall_clock_sec', 'eval_time_sec', 'gpu_peak_memory_MB', 'total_params']

with open('${mean_file}', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['experiment', 'n_seeds'] + [f'{c}_mean' for c in metric_cols])
    for exp, exp_rows in rows.items():
        means = []
        for col in metric_cols:
            vals = [float(r[col]) for r in exp_rows if r[col]]
            means.append(round(sum(vals)/len(vals), 6) if vals else '')
        writer.writerow([exp, len(exp_rows)] + means)

print(open('${mean_file}').read())
"
    log "Mean summary written to ${mean_file}"
}

# --------------- 主流程 ---------------
main() {
    mkdir -p "${RESULT_ROOT}"

    log "Starting refiner ablation experiments"
    log "Run modes: $(printf '%s ' "${EXPERIMENTS[@]}")"
    log "Summary modes: $(printf '%s ' "${SUMMARY_EXPERIMENTS[@]}")"
    log "Seeds: ${SEEDS[*]}"
    log "Results: ${RESULT_ROOT}/"

    TOTAL_START=$(date +%s)

    for exp_line in "${EXPERIMENTS[@]}"; do
        read -r -a exp_args <<< "${exp_line}"
        exp_name="${exp_args[0]}"
        refine_mode="${exp_args[1]}"
        for seed in "${SEEDS[@]}"; do
            run_train "${exp_name}" "${refine_mode}" "${seed}" "${exp_args[@]:2}"
            run_eval  "${exp_name}" "${refine_mode}" "${seed}" "${exp_args[@]:2}"
        done
    done

    summarize

    TOTAL_END=$(date +%s)
    TOTAL_ELAPSED=$(( TOTAL_END - TOTAL_START ))
    log "All experiments finished in $((TOTAL_ELAPSED / 3600))h $((TOTAL_ELAPSED % 3600 / 60))m $((TOTAL_ELAPSED % 60))s"
}

main "$@"
