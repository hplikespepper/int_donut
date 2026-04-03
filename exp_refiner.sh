#!/bin/bash
set -euo pipefail

export NCCL_NVLS_ENABLE=0

CUDA_VISIBLE_DEVICES_DEFAULT="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$CUDA_VISIBLE_DEVICES_DEFAULT}"

DEVICES="${DEVICES:-4}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-16}"
DATA_ROOT="${DATA_ROOT:-data/av2}"
MAX_EPOCHS=1

CKPT_ROOT="${CKPT_ROOT:-ckpts}"
LOG_ROOT="${LOG_ROOT:-logs}"
RESULT_ROOT="${RESULT_ROOT:-results/refiner_ablation/screen}"

GROUPS_ARG="all"
SEEDS_ARG="0,42"
FORCE_RERUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --groups)
            GROUPS_ARG="$2"
            shift 2
            ;;
        --seeds)
            SEEDS_ARG="$2"
            shift 2
            ;;
        --force_rerun)
            FORCE_RERUN="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

IFS=',' read -r -a SEEDS <<< "${SEEDS_ARG}"
IFS=',' read -r -a REQUESTED_GROUPS <<< "${GROUPS_ARG}"

declare -A EXP_ARGS
declare -A EXP_ABCD
declare -A EXP_GROUPS
declare -A GROUP_EXPERIMENTS
declare -A LEGACY_RESULT_ALIASES

LEGACY_RESULT_ALIASES["cc_base"]="cross_cache"

register_exp() {
    local name="$1"
    local abcd="$2"
    shift 2
    EXP_ARGS["$name"]="$*"
    EXP_ABCD["$name"]="$abcd"
}

assign_group() {
    local group="$1"
    shift
    GROUP_EXPERIMENTS["$group"]="$*"
    for exp_name in "$@"; do
        if [[ -n "${EXP_GROUPS[$exp_name]:-}" ]]; then
            EXP_GROUPS["$exp_name"]="${EXP_GROUPS[$exp_name]};${group}"
        else
            EXP_GROUPS["$exp_name"]="${group}"
        fi
    done
}

register_exp cc_base A0-B0-C0-D0
register_exp cc_a1b2 A1-B2-C0-D0 \
    --cross_cache_summary_cache mean_mode \
    --cross_cache_reader dual
register_exp cc_c1 A0-B0-C1-D0 \
    --cross_cache_residual conf_gate
register_exp cc_c2 A0-B0-C2-D0 \
    --cross_cache_residual split_heads
register_exp cc_d1 A0-B0-C0-D1 \
    --cross_cache_scoring prior_delta
register_exp cc_d2 A0-B0-C0-D2 \
    --cross_cache_scoring quality
register_exp cc_d1d3 A0-B0-C0-D1+D3 \
    --cross_cache_scoring prior_delta \
    --cross_cache_soft_target nll
register_exp cc_d2d3 A0-B0-C0-D2+D3 \
    --cross_cache_scoring quality \
    --cross_cache_soft_target nll
register_exp cc_a1b2c1 A1-B2-C1-D0 \
    --cross_cache_summary_cache mean_mode \
    --cross_cache_reader dual \
    --cross_cache_residual conf_gate
register_exp cc_a1b2c2 A1-B2-C2-D0 \
    --cross_cache_summary_cache mean_mode \
    --cross_cache_reader dual \
    --cross_cache_residual split_heads
register_exp cc_c2d1 A0-B0-C2-D1 \
    --cross_cache_residual split_heads \
    --cross_cache_scoring prior_delta
register_exp cc_c2d2 A0-B0-C2-D2 \
    --cross_cache_residual split_heads \
    --cross_cache_scoring quality
register_exp cc_c1d1 A0-B0-C1-D1 \
    --cross_cache_residual conf_gate \
    --cross_cache_scoring prior_delta
register_exp cc_c1d1d3 A0-B0-C1-D1+D3 \
    --cross_cache_residual conf_gate \
    --cross_cache_scoring prior_delta \
    --cross_cache_soft_target nll
register_exp cc_a1b2c1d1 A1-B2-C1-D1 \
    --cross_cache_summary_cache mean_mode \
    --cross_cache_reader dual \
    --cross_cache_residual conf_gate \
    --cross_cache_scoring prior_delta
register_exp cc_a1b2c1d1d3 A1-B2-C1-D1+D3 \
    --cross_cache_summary_cache mean_mode \
    --cross_cache_reader dual \
    --cross_cache_residual conf_gate \
    --cross_cache_scoring prior_delta \
    --cross_cache_soft_target nll
register_exp cc_a1b2c2d2 A1-B2-C2-D2 \
    --cross_cache_summary_cache mean_mode \
    --cross_cache_reader dual \
    --cross_cache_residual split_heads \
    --cross_cache_scoring quality

assign_group baseline \
    cc_base cc_a1b2 cc_c1 cc_c2 cc_d1 cc_d2 cc_d1d3 cc_d2d3
assign_group geometry \
    cc_c1 cc_c2 cc_a1b2c1 cc_a1b2c2
assign_group probability \
    cc_d1 cc_d2 cc_d1d3 cc_d2d3 cc_c2d1 cc_c2d2
assign_group balanced \
    cc_c1d1 cc_c1d1d3 cc_a1b2c1d1 cc_a1b2c1d1d3 cc_a1b2c2d2

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

should_skip_execution() {
    local exp_name="$1"
    if [[ "$exp_name" == "cc_base" || "$exp_name" == "cc_a1b2" || "$exp_name" == "cc_a1b2c1" ]]; then
        return 0
    fi

    local seed result_file
    for seed in "${SEEDS[@]}"; do
        result_file="$(resolve_result_file "${exp_name}" "${seed}")"
        if [[ ! -f "${result_file}" ]]; then
            return 1
        fi
    done
    return 0
}

resolve_result_file() {
    local exp_name="$1"
    local seed="$2"
    local primary="${RESULT_ROOT}/${exp_name}_s${seed}/eval_results.json"
    if [[ -f "${primary}" ]]; then
        echo "${primary}"
        return
    fi

    local alias_name="${LEGACY_RESULT_ALIASES[$exp_name]:-}"
    if [[ -n "${alias_name}" ]]; then
        local legacy_file="results/refiner_ablation/${alias_name}_s${seed}/eval_results.json"
        if [[ -f "${legacy_file}" ]]; then
            echo "${legacy_file}"
            return
        fi
    fi

    echo "${primary}"
}

contains_group() {
    local target="$1"
    for item in "${REQUESTED_GROUPS[@]}"; do
        if [[ "$item" == "$target" || "$item" == "all" ]]; then
            return 0
        fi
    done
    return 1
}

build_selected_experiments() {
    declare -gA SELECTED_EXPERIMENTS=()
    local group exp_name
    for group in baseline geometry probability balanced; do
        if contains_group "$group"; then
            for exp_name in ${GROUP_EXPERIMENTS[$group]}; do
                SELECTED_EXPERIMENTS["$exp_name"]=1
            done
        fi
    done
    if [[ ${#SELECTED_EXPERIMENTS[@]} -eq 0 ]]; then
        log "No experiments selected."
        exit 1
    fi
}

validate_selected_experiments() {
    local exp_name
    for exp_name in "${!SELECTED_EXPERIMENTS[@]}"; do
        if [[ -z "${EXP_ABCD[$exp_name]:-}" ]]; then
            log "Missing ABCD config for ${exp_name}"
            exit 1
        fi
        if [[ -z "${EXP_GROUPS[$exp_name]:-}" ]]; then
            log "Missing group mapping for ${exp_name}"
            exit 1
        fi
    done

    if contains_group "all"; then
        if [[ ${#SELECTED_EXPERIMENTS[@]} -ne 17 ]]; then
            log "Expected 17 unique experiments for groups=all, got ${#SELECTED_EXPERIMENTS[@]}"
            exit 1
        fi
    fi
}

write_manifest() {
    local manifest_file="${RESULT_ROOT}/manifest.csv"
    mkdir -p "${RESULT_ROOT}"
    echo "experiment,abcd,groups,extra_args" > "${manifest_file}"
    local exp_name
    for exp_name in $(printf '%s\n' "${!SELECTED_EXPERIMENTS[@]}" | sort); do
        python3 - <<PY >> "${manifest_file}"
import csv, io
row = [
    ${exp_name@Q},
    ${EXP_ABCD[$exp_name]@Q},
    ${EXP_GROUPS[$exp_name]@Q},
    ${EXP_ARGS[$exp_name]@Q},
]
buf = io.StringIO()
csv.writer(buf).writerow(row)
print(buf.getvalue(), end='')
PY
    done
    log "Manifest written to ${manifest_file}"
}

run_train() {
    local exp_name="$1"
    local seed="$2"
    local run_name="${exp_name}_s${seed}"
    local args_string="${EXP_ARGS[$exp_name]}"
    local ckpt_dir="${CKPT_ROOT}/${run_name}"

    log "=== TRAIN: ${run_name} ==="
    local start_ts
    start_ts=$(date +%s)

    read -r -a extra_args <<< "${args_string}"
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
        --refine_mode cross_cache \
        --over_predict 1 \
        "${extra_args[@]}"

    local end_ts
    end_ts=$(date +%s)
    local elapsed=$(( end_ts - start_ts ))
    local time_file="${RESULT_ROOT}/${run_name}/train_time.txt"
    mkdir -p "$(dirname "${time_file}")"
    echo "${elapsed}" > "${time_file}"
    log "  Training done in $((elapsed / 60))m $((elapsed % 60))s"
}

run_eval() {
    local exp_name="$1"
    local seed="$2"
    local run_name="${exp_name}_s${seed}"
    local args_string="${EXP_ARGS[$exp_name]}"
    local result_file="${RESULT_ROOT}/${run_name}/eval_results.json"

    log "=== EVAL: ${run_name} ==="
    read -r -a extra_args <<< "${args_string}"
    python eval_donut.py \
        --name "${run_name}" \
        --data_root "${DATA_ROOT}" \
        --ckpt_root "${CKPT_ROOT}" \
        --batch_size 8 \
        --devices 1 \
        --num_workers "${NUM_WORKERS}" \
        --refine_mode cross_cache \
        --over_predict 1 \
        --result_file "${result_file}" \
        "${extra_args[@]}"

    local time_file="${RESULT_ROOT}/${run_name}/train_time.txt"
    if [[ -f "${time_file}" ]]; then
        local train_sec
        train_sec=$(cat "${time_file}")
        python3 - <<PY
import json
from pathlib import Path
p = Path(${result_file@Q})
d = json.loads(p.read_text())
d['train_wall_clock_sec'] = ${train_sec}
p.write_text(json.dumps(d, indent=2))
PY
    fi
}

run_experiment() {
    local exp_name="$1"
    local seed="$2"
    local run_name="${exp_name}_s${seed}"
    local result_file
    result_file="$(resolve_result_file "${exp_name}" "${seed}")"
    if [[ "${FORCE_RERUN}" != "1" ]] && should_skip_execution "${exp_name}"; then
        log "=== SKIP: ${run_name} execution disabled; reusing existing results if available ==="
        return
    fi
    if [[ "${FORCE_RERUN}" != "1" && -f "${result_file}" ]]; then
        log "=== SKIP: ${run_name} already has ${result_file} ==="
        return
    fi
    run_train "${exp_name}" "${seed}"
    run_eval "${exp_name}" "${seed}"
}

write_summary() {
    local summary_file="${RESULT_ROOT}/summary.csv"
    echo "experiment,seed,val_Brier,val_minFDE,val_minADE,val_MR,train_wall_clock_sec,eval_time_sec,gpu_peak_memory_MB,total_params" > "${summary_file}"
    local exp_name seed result_file
    for exp_name in $(printf '%s\n' "${!SELECTED_EXPERIMENTS[@]}" | sort); do
        for seed in "${SEEDS[@]}"; do
            result_file="$(resolve_result_file "${exp_name}" "${seed}")"
            if [[ -f "${result_file}" ]]; then
                python3 - <<PY >> "${summary_file}"
import json
d = json.loads(open(${result_file@Q}).read())
print(','.join([
    ${exp_name@Q},
    ${seed@Q},
    str(d.get('val_Brier', '')),
    str(d.get('val_minFDE', '')),
    str(d.get('val_minADE', '')),
    str(d.get('val_MR', '')),
    str(d.get('train_wall_clock_sec', '')),
    str(d.get('eval_time_sec', '')),
    str(d.get('gpu_peak_memory_MB', '')),
    str(d.get('total_params', '')),
]))
PY
            else
                log "  WARNING: missing ${result_file}"
            fi
        done
    done
    log "Summary written to ${summary_file}"
}

write_summary_mean() {
    local summary_file="${RESULT_ROOT}/summary.csv"
    local mean_file="${RESULT_ROOT}/summary_mean.csv"
    python3 - <<PY
import csv
from collections import defaultdict

rows = defaultdict(list)
with open(${summary_file@Q}) as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows[row['experiment']].append(row)

metric_cols = ['val_Brier', 'val_minFDE', 'val_minADE', 'val_MR',
               'train_wall_clock_sec', 'eval_time_sec', 'gpu_peak_memory_MB', 'total_params']

with open(${mean_file@Q}, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['experiment', 'n_seeds'] + [f'{c}_mean' for c in metric_cols])
    for exp in sorted(rows):
        exp_rows = rows[exp]
        means = []
        for col in metric_cols:
            vals = [float(r[col]) for r in exp_rows if r[col] != '']
            means.append(round(sum(vals) / len(vals), 6) if vals else '')
        writer.writerow([exp, len(exp_rows)] + means)
PY
    log "Mean summary written to ${mean_file}"
}

write_group_summary() {
    local manifest_file="${RESULT_ROOT}/manifest.csv"
    local mean_file="${RESULT_ROOT}/summary_mean.csv"
    local group_file="${RESULT_ROOT}/group_summary.csv"
    python3 - <<PY
import csv
from collections import defaultdict

mean_rows = {}
with open(${mean_file@Q}) as f:
    reader = csv.DictReader(f)
    for row in reader:
        mean_rows[row['experiment']] = row

with open(${manifest_file@Q}) as f, open(${group_file@Q}, 'w', newline='') as out:
    reader = csv.DictReader(f)
    writer = csv.writer(out)
    writer.writerow([
        'group', 'experiment', 'abcd', 'n_seeds',
        'val_Brier_mean', 'val_minFDE_mean', 'val_minADE_mean', 'val_MR_mean',
        'train_wall_clock_sec_mean', 'eval_time_sec_mean',
        'gpu_peak_memory_MB_mean', 'total_params_mean'
    ])
    for row in reader:
        exp = row['experiment']
        mean = mean_rows.get(exp, {})
        for group in row['groups'].split(';'):
            writer.writerow([
                group, exp, row['abcd'], mean.get('n_seeds', ''),
                mean.get('val_Brier_mean', ''),
                mean.get('val_minFDE_mean', ''),
                mean.get('val_minADE_mean', ''),
                mean.get('val_MR_mean', ''),
                mean.get('train_wall_clock_sec_mean', ''),
                mean.get('eval_time_sec_mean', ''),
                mean.get('gpu_peak_memory_MB_mean', ''),
                mean.get('total_params_mean', ''),
            ])
PY
    log "Group summary written to ${group_file}"
}

main() {
    build_selected_experiments
    validate_selected_experiments
    write_manifest

    log "Starting 1-epoch cross-cache screen"
    log "Groups: ${GROUPS_ARG}"
    log "Seeds: ${SEEDS[*]}"
    log "Experiments: $(printf '%s ' "${!SELECTED_EXPERIMENTS[@]}" | xargs -n1 | sort | xargs)"
    log "Results: ${RESULT_ROOT}"

    local exp_name seed
    for exp_name in $(printf '%s\n' "${!SELECTED_EXPERIMENTS[@]}" | sort); do
        for seed in "${SEEDS[@]}"; do
            run_experiment "${exp_name}" "${seed}"
        done
    done

    write_summary
    write_summary_mean
    write_group_summary
}

main
