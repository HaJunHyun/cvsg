#!/usr/bin/env bash
# Scaled SDM-cVSG experiment.
# Runs 4 modes (none, sdm_real_only, sdm_gen_only, sdm) in parallel across GPUs.
# Halves memory_size / eval_size on OOM.
#
# Usage:
#   bash scripts/run_sdm_scaled.sh
#
# Override defaults via env vars:
#   IMAGE_DIR, OUT_DIR, MODEL_PATH
#   GPU_NONE, GPU_SDM_REAL, GPU_SDM_GEN, GPU_SDM, GPU_BUILD, GPU_EVAL

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

IMAGE_DIR="${IMAGE_DIR:-/mnt/home2/junhyun/cvsg/outputs/smoke_geodollar/combined_images}"
OUT_DIR="${OUT_DIR:-/mnt/home2/junhyun/cvsg/outputs/scaled_geodollar}"
MODEL_PATH="${MODEL_PATH:-/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5}"
MEMORY_PATH="$OUT_DIR/memory/real_memory.pt"

GPU_BUILD="${GPU_BUILD:-0}"
GPU_NONE="${GPU_NONE:-0}"
GPU_SDM_REAL="${GPU_SDM_REAL:-1}"
GPU_SDM_GEN="${GPU_SDM_GEN:-3}"
GPU_SDM="${GPU_SDM:-4}"
GPU_EVAL="${GPU_EVAL:-0}"

MEMORY_SIZE="${MEMORY_SIZE:-4096}"
EVAL_SIZE="${EVAL_SIZE:-10000}"
BATCH_SIZE=64
NUM_IMAGES=4
NUM_STEPS=50
GUIDANCE_FREQ=5
CFG_SCALE=7.5
CRITERIA_SCALE=2.0
SEED=0

mkdir -p "$OUT_DIR/memory" "$OUT_DIR/generations"

# ------------------------------------------------------------------ #
# Step 1: Build memory with OOM retry (halve sizes each attempt)      #
# ------------------------------------------------------------------ #
echo "=== Step 1: Build real-dataset memory ==="

mem_size=$MEMORY_SIZE
eval_size=$EVAL_SIZE
built=0
for attempt in 1 2 3; do
    echo "  Attempt $attempt: memory_size=$mem_size  eval_size=$eval_size"
    if CUDA_VISIBLE_DEVICES=$GPU_BUILD python "$REPO_DIR/build_real_memory.py" \
            --image_dir   "$IMAGE_DIR" \
            --out         "$MEMORY_PATH" \
            --memory_size "$mem_size" \
            --eval_size   "$eval_size" \
            --batch_size  "$BATCH_SIZE" \
            --device      cuda \
            --seed        "$SEED" 2>&1; then
        built=1
        break
    else
        echo "  OOM or error on attempt $attempt — halving sizes"
        mem_size=$(( mem_size / 2 ))
        eval_size=$(( eval_size / 2 ))
    fi
done

if [ "$built" -eq 0 ]; then
    echo "ERROR: could not build memory after 3 attempts."
    exit 1
fi
echo "Memory built: $MEMORY_PATH"

# ------------------------------------------------------------------ #
# Step 2: Generate — 4 modes in parallel                              #
# ------------------------------------------------------------------ #
echo ""
echo "=== Step 2: Generate (4 modes in parallel) ==="

run_mode() {
    local gpu=$1; local mode=$2; local ld=$3; local lg=$4
    local log="$OUT_DIR/logs/generate_${mode}.log"
    mkdir -p "$OUT_DIR/logs"
    echo "  [GPU $gpu] $mode  lambda_D=$ld  lambda_G=$lg  -> $log"
    CUDA_VISIBLE_DEVICES=$gpu python "$REPO_DIR/generate_sdm_cvsg.py" \
        --model_path              "$MODEL_PATH" \
        --real_memory_path        "$MEMORY_PATH" \
        --prompts                 "$REPO_DIR/configs/sdm_prompts.txt" \
        --out_dir                 "$OUT_DIR/generations" \
        --guidance_modes          "$mode" \
        --num_images_per_prompt   "$NUM_IMAGES" \
        --num_inference_steps     "$NUM_STEPS" \
        --guidance_freq           "$GUIDANCE_FREQ" \
        --cfg_scale               "$CFG_SCALE" \
        --criteria_guidance_scale "$CRITERIA_SCALE" \
        --lambda_D                "$ld" \
        --lambda_G                "$lg" \
        --topk_real               32 \
        --topk_gen                32 \
        --seed                    "$SEED" \
        --device                  cuda \
        --save_guidance_debug     >"$log" 2>&1
    echo "  [GPU $gpu] $mode DONE"
}

run_mode "$GPU_NONE"     none           0.0 0.0 &
PID_NONE=$!
run_mode "$GPU_SDM_REAL" sdm_real_only  1.0 0.0 &
PID_SDM_REAL=$!
run_mode "$GPU_SDM_GEN"  sdm_gen_only   0.0 1.0 &
PID_SDM_GEN=$!
run_mode "$GPU_SDM"      sdm            1.0 0.3 &
PID_SDM=$!

wait $PID_NONE     && echo "  none: OK"        || echo "  none: FAILED"
wait $PID_SDM_REAL && echo "  sdm_real_only: OK" || echo "  sdm_real_only: FAILED"
wait $PID_SDM_GEN  && echo "  sdm_gen_only: OK"  || echo "  sdm_gen_only: FAILED"
wait $PID_SDM      && echo "  sdm: OK"           || echo "  sdm: FAILED"

# ------------------------------------------------------------------ #
# Step 3: Evaluate                                                     #
# ------------------------------------------------------------------ #
echo ""
echo "=== Step 3: Evaluate ==="
CUDA_VISIBLE_DEVICES=$GPU_EVAL python "$REPO_DIR/evaluate_sdm_cvsg.py" \
    --real_memory_path "$MEMORY_PATH" \
    --runs_dir         "$OUT_DIR/generations" \
    --out_csv          "$OUT_DIR/metrics.csv" \
    --out_json         "$OUT_DIR/metrics.json" \
    --batch_size       32 \
    --device           cuda

echo ""
echo "=== Experiment complete ==="
echo "Outputs: $OUT_DIR"
echo ""
echo "--- metrics.csv ---"
cat "$OUT_DIR/metrics.csv"
