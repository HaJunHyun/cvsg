#!/usr/bin/env bash
# grid2d: fill missing cells of lambda_G x tau_G grid.
# Already have: lG{0.3,0.5,1.0}×tauG0.05 and lG0.3×tauG{0.1,0.2}
# New cells:    lG{0.5,1.0}×tauG{0.1,0.2}  (4 runs)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/mnt/home2/junhyun/.conda/envs/cvsg/bin/python

MODEL_PATH=/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5
MEMORY_PATH=/mnt/home2/junhyun/cvsg/outputs/scaled_geodollar/memory/real_memory.pt
OUT_DIR=/mnt/home2/junhyun/cvsg/outputs/grid2d_geodollar
LOG_DIR=$OUT_DIR/logs
GEN_DIR=$OUT_DIR/generations

mkdir -p "$LOG_DIR" "$GEN_DIR"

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

echo "=== grid2d: 4 missing cells (lG x tauG) ==="
gen 0 sdm_lG0p5_tauG0p1  1.0  0.5  0.1 &
gen 1 sdm_lG0p5_tauG0p2  1.0  0.5  0.2 &
gen 2 sdm_lG1p0_tauG0p1  1.0  1.0  0.1 &
gen 3 sdm_lG1p0_tauG0p2  1.0  1.0  0.2 &
wait
echo "All 4 done."

echo "=== Evaluating new runs ==="
CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT_DIR/evaluate_sdm_cvsg.py" \
    --real_memory_path "$MEMORY_PATH" \
    --runs_dir         "$GEN_DIR" \
    --out_csv          "$OUT_DIR/metrics.csv" \
    --out_json         "$OUT_DIR/metrics.json" \
    --batch_size       32 \
    --device           cuda
echo "Done."
