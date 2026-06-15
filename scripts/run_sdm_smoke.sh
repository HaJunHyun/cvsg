#!/usr/bin/env bash
# SDM-cVSG smoke test.
# Usage:
#   MODEL_PATH=/path/to/model REAL_IMAGE_DIR=/path/to/images bash scripts/run_sdm_smoke.sh
#
# Defaults to the repo's model paths if env vars not set.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

MODEL_PATH="${MODEL_PATH:-$REPO_DIR/../models/stable-diffusion-v1-5}"
REAL_IMAGE_DIR="${REAL_IMAGE_DIR:-}"

if [ -z "$REAL_IMAGE_DIR" ]; then
    echo "ERROR: set REAL_IMAGE_DIR to a directory of real images."
    exit 1
fi

OUT_DIR="${OUT_DIR:-$REPO_DIR/outputs/sdm_smoke}"
MEMORY_PATH="$OUT_DIR/memory/real_memory.pt"

echo "=== Step 1: Build real memory (smoke: 256 vectors) ==="
mkdir -p "$OUT_DIR/memory"
python "$REPO_DIR/build_real_memory.py" \
    --image_dir  "$REAL_IMAGE_DIR" \
    --out        "$MEMORY_PATH" \
    --memory_size 256 \
    --eval_size  1000 \
    --batch_size 32 \
    --device     cuda \
    --seed       0

echo ""
echo "=== Step 2: Generate images (smoke: 2 images/prompt, 2 prompts, modes: none + sdm_real_only) ==="
python "$REPO_DIR/generate_sdm_cvsg.py" \
    --model_path              "$MODEL_PATH" \
    --real_memory_path        "$MEMORY_PATH" \
    --prompts                 "$REPO_DIR/configs/sdm_prompts.txt" \
    --out_dir                 "$OUT_DIR/generations" \
    --guidance_modes          none,sdm_real_only \
    --num_images_per_prompt   2 \
    --num_inference_steps     20 \
    --guidance_freq           10 \
    --cfg_scale               7.5 \
    --criteria_guidance_scale 2.0 \
    --lambda_D                1.0 \
    --lambda_G                0.0 \
    --topk_real               16 \
    --topk_gen                16 \
    --seed                    0 \
    --device                  cuda \
    --save_guidance_debug

echo ""
echo "=== Step 3: Evaluate ==="
python "$REPO_DIR/evaluate_sdm_cvsg.py" \
    --real_memory_path "$MEMORY_PATH" \
    --runs_dir         "$OUT_DIR/generations" \
    --out_csv          "$OUT_DIR/metrics.csv" \
    --out_json         "$OUT_DIR/metrics.json" \
    --batch_size       32 \
    --device           cuda

echo ""
echo "=== Smoke test complete ==="
echo "Outputs: $OUT_DIR"
echo ""
echo "--- metrics.csv ---"
cat "$OUT_DIR/metrics.csv"
