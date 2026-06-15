#!/usr/bin/env bash
# hpsearch_geodollar: Full hyperparameter search for SDM-cVSG guidance.
# Structure: 3 independent 1D sweeps over tau_G, lambda_G, lambda_D.
# Base config: lambda_D=1.0, lambda_G=0.3, tau_G=0.05 (best from corrected4).
# All runs use criteria_guidance_scale=2.0.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/mnt/home2/junhyun/.conda/envs/cvsg/bin/python

MODEL_PATH=/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5
MEMORY_PATH=/mnt/home2/junhyun/cvsg/outputs/scaled_geodollar/memory/real_memory.pt
OUT_DIR=/mnt/home2/junhyun/cvsg/outputs/hpsearch_geodollar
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

# --- Batch 1: baselines + tau_G sweep (lambda_D=1.0, lambda_G=0.3) ---
# tau_G controls sharpness of soft-max-sim diversity reward.
echo "=== hpsearch batch 1/3: baselines + tau_G sweep ==="
gen 0 none            0.0  0.0  0.05 &   # baseline: no guidance
gen 1 sdm_real_only   1.0  0.0  0.05 &   # only dup-avoidance reward
gen 2 sdm_gen_only    0.0  0.3  0.05 &   # only diversity reward (no real memory)
gen 3 sdm_tauG0p02    1.0  0.3  0.02 &   # tau_G sweep start
gen 4 sdm_tauG0p05    1.0  0.3  0.05 &   # best from corrected4
gen 5 sdm_tauG0p1     1.0  0.3  0.10 &
gen 6 sdm_tauG0p2     1.0  0.3  0.20 &
gen 7 sdm_tauG0p3     1.0  0.3  0.30 &
wait
echo "Batch 1 complete."

# --- Batch 2: tau_G sweep (continued) + lambda_G sweep (lambda_D=1.0, tau_G=0.05) ---
echo "=== hpsearch batch 2/3: tau_G end + lambda_G sweep ==="
gen 0 sdm_tauG0p5     1.0  0.3  0.50 &   # tau_G sweep end
gen 1 sdm_tauG1p0     1.0  0.3  1.00 &
gen 2 sdm_lG0p005     1.0  0.005 0.05 &  # lambda_G sweep
gen 3 sdm_lG0p01      1.0  0.01  0.05 &
gen 4 sdm_lG0p05      1.0  0.05  0.05 &
gen 5 sdm_lG0p1       1.0  0.10  0.05 &
gen 6 sdm_lG0p2       1.0  0.20  0.05 &
gen 7 sdm_lG0p5       1.0  0.50  0.05 &
wait
echo "Batch 2 complete."

# --- Batch 3: lambda_G high + lambda_D sweep (lambda_G=0.3, tau_G=0.05) ---
echo "=== hpsearch batch 3/3: lambda_G high + lambda_D sweep ==="
gen 0 sdm_lG1p0       1.0  1.00  0.05 &  # lambda_G sweep end
gen 1 sdm_lD0p1       0.1  0.3   0.05 &  # lambda_D sweep
gen 2 sdm_lD0p25      0.25 0.3   0.05 &
gen 3 sdm_lD0p5       0.5  0.3   0.05 &
gen 4 sdm_lD1p0       1.0  0.3   0.05 &  # same as sdm_tauG0p05 — duplicate for clarity
gen 5 sdm_lD2p0       2.0  0.3   0.05 &
wait
echo "Batch 3 complete."

echo "=== Evaluating ==="
CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT_DIR/evaluate_sdm_cvsg.py" \
    --real_memory_path "$MEMORY_PATH" \
    --runs_dir         "$GEN_DIR" \
    --out_csv          "$OUT_DIR/metrics.csv" \
    --out_json         "$OUT_DIR/metrics.json" \
    --batch_size       32 \
    --device           cuda

echo ""
echo "=== hpsearch metrics ==="
cat "$OUT_DIR/metrics.csv"
