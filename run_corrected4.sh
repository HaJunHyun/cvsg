#!/usr/bin/env bash
# corrected4_geodollar: SDM sweep with fixed gradient normalization.
# Fix: _ln now uses raw CLIP feature norm (not latent norm), lambda applied outside
# normalization (separate per-reward gradients). This matches the original working code.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/mnt/home2/junhyun/.conda/envs/cvsg/bin/python

MODEL_PATH=/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5
MEMORY_PATH=/mnt/home2/junhyun/cvsg/outputs/scaled_geodollar/memory/real_memory.pt
OUT_DIR=/mnt/home2/junhyun/cvsg/outputs/corrected4_geodollar
LOG_DIR=$OUT_DIR/logs
GEN_DIR=$OUT_DIR/generations

mkdir -p "$LOG_DIR" "$GEN_DIR"

# Clear diffusers cache so the updated pipeline is reloaded from source.
rm -f ~/.cache/huggingface/modules/diffusers_modules/local/dataset_memory_guided_sampling.py

gen() {
    local gpu=$1 mode=$2 lD=$3 lG=$4 tauG=$5
    local log="$LOG_DIR/${mode}.log"
    CUDA_VISIBLE_DEVICES=$gpu $PY "$SCRIPT_DIR/generate_sdm_cvsg.py" \
        --model_path              "$MODEL_PATH" \
        --real_memory_path        "$MEMORY_PATH" \
        --prompts                 "$SCRIPT_DIR/configs/sdm_prompts.txt" \
        --out_dir                 "$GEN_DIR" \
        --guidance_modes          "$mode" \
        --out_name                "$mode" \
        --num_images_per_prompt   4 \
        --num_inference_steps     50 \
        --guidance_freq           5 \
        --cfg_scale               7.5 \
        --criteria_guidance_scale 2.0 \
        --lambda_D                "$lD" \
        --lambda_G                "$lG" \
        --tau_G                   "$tauG" \
        --topk_real               32 \
        --topk_gen                32 \
        --seed                    0 \
        --device                  cuda \
        --save_guidance_debug \
        >"$log" 2>&1
    echo "[GPU $gpu] $mode DONE"
}

echo "=== corrected4_geodollar: batch 1 (8 modes) ==="
gen 0 none          0.0  0.0  0.3  &
gen 1 sdm_real_only 1.0  0.0  0.3  &
gen 2 sdm_lG0       1.0  0.0  0.3  &
gen 3 sdm_lG0p02    1.0  0.02 0.3  &
gen 4 sdm_lG0p1     1.0  0.1  0.3  &
gen 5 sdm_lG0p2     1.0  0.2  0.3  &
gen 6 sdm_tauG0p1   1.0  0.3  0.1  &
gen 7 sdm_tauG0p3   1.0  0.3  0.3  &
wait
echo "Batch 1 complete."

echo "=== corrected4_geodollar: batch 2 (5 modes) ==="
gen 0 sdm_tauG0p05  1.0  0.3  0.05 &
gen 1 sdm_tauG1p0   1.0  0.3  1.0  &
gen 2 sdm_lD0p25    0.25 0.3  0.3  &
gen 3 sdm_lD1p0     1.0  0.3  0.3  &
gen 4 sdm_lD2p0     2.0  0.3  0.3  &
wait
echo "Batch 2 complete."

echo "=== Evaluating ==="
CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT_DIR/evaluate_sdm_cvsg.py" \
    --real_memory_path "$MEMORY_PATH" \
    --runs_dir         "$GEN_DIR" \
    --out_csv          "$OUT_DIR/metrics.csv" \
    --out_json         "$OUT_DIR/metrics.json" \
    --batch_size       32 \
    --device           cuda

echo ""
echo "=== corrected4 metrics ==="
cat "$OUT_DIR/metrics.csv"
