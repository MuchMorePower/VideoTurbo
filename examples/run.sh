#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
model="$1"
pattern="$2"
shift 2
export VIDEOTURBO_BACKEND="${VIDEOTURBO_BACKEND:-triton}"
export GSRS_SEARCH_BACKEND="${GSRS_SEARCH_BACKEND:-tilelang}"
entry=wan
frames=81
kc=512
case "$model" in
    wan2.1_1.3B) checkpoint=Wan-AI/Wan2.1-T2V-1.3B-Diffusers ;;
    wan2.1_14B) checkpoint=Wan-AI/Wan2.1-T2V-14B-Diffusers ;;
    wan2.2_A14B) checkpoint=Wan-AI/Wan2.2-T2V-A14B-Diffusers ;;
    hyvideo)
        entry=hyvideo
        checkpoint=tencent/HunyuanVideo
        frames=125
        kc=1024
        ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
esac
cmd=("${PYTHON:-python}" -u "${entry}_t2v_vbench.py"
    --model_id "${MODEL_ID:-$checkpoint}" --pattern "$pattern"
    --prompt "${PROMPT_FILE:-${PROMPT:-A cat walks on the grass, realistic}}"
    --height "${HEIGHT:-720}" --width "${WIDTH:-1280}"
    --num_frames "${NUM_FRAMES:-$frames}" --seed "${SEED:-0}"
    --num_inference_steps "${INFER_STEP:-50}"
    --first_times_fp "${FIRST_TIMES_FP:-0.2}" --first_layers_fp "${FIRST_LAYERS_FP:-0.03}")
read -r -a steps <<< "${SEARCH_STEP:-10 20 30 40}"
read -r -a clusters <<< "${CLUSTERING_STEP:-10 20 30 40}"
case "$pattern" in
    dense) cmd+=(--dense_backend "${DENSE_BACKEND:-native}") ;;
    SVG) cmd+=(--sparsity "${SPARSITY:-0.25}") ;;
    SAP|EAR)
        cmd+=(--num_q_centroids "${QC:-256}" --num_k_centroids "${KC:-1024}"
            --kmeans_iter_init "${KMEANS_ITER_INIT:-5}" --kmeans_iter_step "${KMEANS_ITER_STEP:-2}"
            --top_p_kmeans "${TOP_P_KMEANS:-0.9}" --min_kc_ratio "${MIN_KC_RATIO:-0.15}")
        if [[ "$pattern" == EAR ]]; then
            cmd+=(--ear_attn_compensate "${EAR_ATTN_COMPENSATE:-1}"
                --ear_value_aware_routing "${EAR_VALUE_AWARE_ROUTING:-1}")
        fi
        ;;
    GSRS)
        read -r -a probs <<< "${PROB_THRESHOLD:-0.95 0.9 0.85 0.8}"
        read -r -a ratios <<< "${MIN_TOPK_RATIO:-0.1}"
        cmd+=(--search_step "${steps[@]}" --prob_threshold "${probs[@]}"
            --min_topk_ratio "${ratios[@]}" --gsrs_reorder_mode "${GSRS_REORDER_MODE:-svg}"
            --gsrs_paro_profile "${GSRS_PARO_PROFILE:-auto}")
        cmd+=(--gsrs_attn_compensate "${GSRS_ATTN_COMPENSATE:-1}")
        ;;
    PARK|PARK++)
        read -r -a probs <<< "${PROB_THRESHOLD:-0.8 0.8 0.8 0.8}"
        prefix=""
        if [[ "$entry" == wan ]]; then
            prefix=park_
        fi
        cmd+=("--${prefix}num_q_centroids" "${QC:-128}" "--${prefix}num_k_centroids" "${KC:-$kc}"
            "--${prefix}kmeans_iter_init" "${KMEANS_ITER_INIT:-5}" "--${prefix}kmeans_iter_step" "${KMEANS_ITER_STEP:-2}"
            --search_step "${steps[@]}" --clustering_step "${clusters[@]}"
            --prob_threshold "${probs[@]}" --min_topk_ratio "${MIN_KC_RATIO:-0.15}"
            --park_router_backend "${PARK_ROUTER_BACKEND:-auto}"
            --park_attn_compensate "${PARK_ATTN_COMPENSATE:-1}")
        if [[ "$pattern" == PARK++ ]]; then
            cmd+=(--parkpp_attention_backend "${PARKPP_ATTENTION_BACKEND:-cuda}"
                --parkpp_key_algorithm "${PARKPP_KEY_ALGORITHM:-kmeans}"
                --parkpp_pddp_backend "${PARKPP_PDDP_BACKEND:-triton}"
                --parkpp_q_tile "${PARKPP_Q_TILE:-128}" --parkpp_k_tile "${PARKPP_K_TILE:-128}")
        fi
        ;;
    *) echo "Unknown pattern: $pattern" >&2; exit 2 ;;
esac
cmd+=("$@")

# Collapse uniform schedules, preserving the order of nonuniform values.
schedule_label() {
    local value
    local IFS=_
    for value in "$@"; do
        if [[ "$value" != "$1" ]]; then
            printf '%s' "$*"
            return
        fi
    done
    printf '%s' "$1"
}

# Read the final arguments so trailing CLI overrides also affect the path.
output="${OUTPUT_DIR:-}"
configure_output() {
    local steps_count height qc_count kc_count probability minimum
    local compensate=1
    local option
    local -a values
    while (( $# )); do
        option=$1
        shift
        if [[ "$option" == --*=* ]]; then
            set -- "${option#*=}" "$@"
            option=${option%%=*}
        fi
        case "$option" in
            --output_dir) output=$1 ;;
            --num_inference_steps) steps_count=$1 ;;
            --height) height=$1 ;;
            --park_num_q_centroids|--num_q_centroids) qc_count=$1 ;;
            --park_num_k_centroids|--num_k_centroids) kc_count=$1 ;;
            --gsrs_attn_compensate)
                compensate=1
                if [[ "${1:-}" == 0 ]]; then compensate=0; fi
                ;;
            --park_attn_compensate) compensate=$1 ;;
            --prob_threshold|--min_topk_ratio)
                values=()
                while (( $# )) && [[ "$1" != --* ]]; do
                    values+=("$1")
                    shift
                done
                if [[ "$option" == --prob_threshold ]]; then
                    probability=$(schedule_label "${values[@]}")
                else
                    minimum=$(schedule_label "${values[@]}")
                fi
                ;;
        esac
    done

    if [[ -n "$output" ]]; then return; fi
    output="result/$model/t2v/$pattern"
    case "$pattern" in
        GSRS|PARK|PARK++)
            if [[ "$compensate" == 1 ]]; then output+=/attn_compensate; fi
            output+="/Step_${steps_count}-Res_${height}p"
            if [[ "$pattern" == GSRS ]]; then
                output+="/Prob_${probability}-MinTopK_${minimum}"
            else
                output+="/QC_${qc_count}-KC_${kc_count}/Prob_${probability}-MinKC_${minimum}"
            fi
            ;;
    esac
}
configure_output "${cmd[@]:3}"
cmd+=(--output_dir "$output")
if [[ "$pattern" != dense && "$pattern" != SVG ]]; then
    cmd=("${cmd[@]:0:3}" --logging_file "${LOGGING_FILE:-$output/density_logs/0-0.jsonl}" "${cmd[@]:3}")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
mkdir -p "$output/density_logs"
exec "${cmd[@]}"

