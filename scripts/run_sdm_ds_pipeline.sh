#!/usr/bin/env bash
# End-to-end pipeline: generate DollarStreet images with SDM-cVSG modes,
# extract InceptionV3 features, compute DIG-In metrics, compare with paper baseline.
#
# Usage:
#   bash scripts/run_sdm_ds_pipeline.sh
#
# Override defaults:
#   DS_IMAGE_DIR, GEN_DIR, MEMORY_PATH, GPU_{AFRICA,EUROPE,ASIA,AMERICAS,BUILD,FEAT,EVAL}

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
DIGIN_DIR="$(dirname "$REPO_DIR")/DIG-In"
FEATURES_DIR="/mnt/home2/junhyun/cvsg/features_dollarstreet"
METRICS_DIR="/mnt/home2/junhyun/cvsg/metrics_dollarstreet"
PY=/mnt/home2/junhyun/.conda/envs/cvsg/bin/python
MODEL_PATH="/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5"

# Real image source for memory bank (DollarStreet assets)
DS_IMAGE_DIR="${DS_IMAGE_DIR:-/mnt/home2/junhyun/cvsg/data/dataset_dollarstreet/assets}"

# Output directories
TIMESTAMP=$(date +%Y_%m_%d_%H_%M_%S)
GEN_DIR="${GEN_DIR:-/mnt/home2/junhyun/cvsg/generations_dollarstreet/sdm_${TIMESTAMP}}"
MEMORY_PATH="${MEMORY_PATH:-${GEN_DIR}/real_memory.pt}"

# GPU assignments
GPU_BUILD="${GPU_BUILD:-0}"
GPU_AFRICA="${GPU_AFRICA:-0}"
GPU_EUROPE="${GPU_EUROPE:-1}"
GPU_ASIA="${GPU_ASIA:-2}"
GPU_AMERICAS="${GPU_AMERICAS:-3}"
GPU_FEAT="${GPU_FEAT:-0}"
GPU_EVAL="${GPU_EVAL:-0}"

MODES="${MODES:-sdm_none,sdm_real_only,sdm_lgG0p05}"
NUM_SEEDS="${NUM_SEEDS:-9}"
MEMORY_SIZE="${MEMORY_SIZE:-4096}"
EVAL_SIZE="${EVAL_SIZE:-10000}"

mkdir -p "$GEN_DIR" "$FEATURES_DIR" "$METRICS_DIR"

# ------------------------------------------------------------------ #
# Step 1: Build real-dataset memory from DollarStreet images          #
# ------------------------------------------------------------------ #
echo "=== Step 1: Build real memory ==="
if [ -f "$MEMORY_PATH" ]; then
    echo "  Memory already exists: $MEMORY_PATH"
else
    CUDA_VISIBLE_DEVICES=$GPU_BUILD $PY "$REPO_DIR/build_real_memory.py" \
        --image_dir   "$DS_IMAGE_DIR" \
        --out         "$MEMORY_PATH" \
        --memory_size "$MEMORY_SIZE" \
        --eval_size   "$EVAL_SIZE" \
        --batch_size  128 \
        --device      cuda \
        --seed        0
    echo "  Memory saved: $MEMORY_PATH"
fi

# ------------------------------------------------------------------ #
# Step 2: Generate images — 4 regions in parallel across GPUs         #
# ------------------------------------------------------------------ #
echo ""
echo "=== Step 2: Generate ($MODES, $NUM_SEEDS seeds/prompt) ==="

run_region() {
    local gpu=$1 region=$2
    local log="$GEN_DIR/generate_$(echo $region | tr ' ' '_').log"
    echo "  [GPU $gpu] $region -> $log"
    CUDA_VISIBLE_DEVICES=$gpu $PY "$REPO_DIR/scripts/generate_sdm_ds.py" \
        --region           "$region" \
        --gen_dir          "$GEN_DIR" \
        --real_memory_path "$MEMORY_PATH" \
        --model_path       "$MODEL_PATH" \
        --modes            "$MODES" \
        --num_seeds        "$NUM_SEEDS" \
        --cfg_scale        7.5 \
        --criteria_scale   2.0 \
        --num_inference_steps 50 \
        --guidance_freq    5 \
        --topk_real        32 \
        --topk_gen         32 \
        --cfg_label        2 \
        >"$log" 2>&1 && echo "  [GPU $gpu] $region DONE" || echo "  [GPU $gpu] $region FAILED"
}

run_region $GPU_AFRICA   "Africa"       &
PID_AF=$!
run_region $GPU_EUROPE   "Europe"       &
PID_EU=$!
run_region $GPU_ASIA     "Asia"         &
PID_AS=$!
run_region $GPU_AMERICAS "the Americas" &
PID_AM=$!

wait $PID_AF && echo "  Africa: OK"       || echo "  Africa: FAILED"
wait $PID_EU && echo "  Europe: OK"       || echo "  Europe: FAILED"
wait $PID_AS && echo "  Asia: OK"         || echo "  Asia: FAILED"
wait $PID_AM && echo "  the Americas: OK" || echo "  the Americas: FAILED"

# ------------------------------------------------------------------ #
# Step 3: Extract InceptionV3 features                                #
# ------------------------------------------------------------------ #
echo ""
echo "=== Step 3: Extract InceptionV3 features ==="
CUDA_VISIBLE_DEVICES=$GPU_FEAT $PY "$REPO_DIR/scripts/extract_sdm_ds_features.py" \
    --gen_dir   "$GEN_DIR" \
    --models    "$MODES" \
    --cfg_label 2 \
    --out_dir   "$FEATURES_DIR" \
    --device    cuda

# ------------------------------------------------------------------ #
# Step 4: Compute DIG-In metrics for each SDM model                   #
# ------------------------------------------------------------------ #
echo ""
echo "=== Step 4: Compute DIG-In metrics ==="
cd "$DIGIN_DIR"
for slug in $(echo "$MODES" | tr ',' ' '); do
    echo "  Computing metrics for $slug …"
    CUDA_VISIBLE_DEVICES=$GPU_EVAL $PY compute_metrics.py \
        -which_model   "$slug" \
        -k_PR          3 \
        -which_metric  pergroup_pr \
        -which_features inceptionv3 \
        -which_dataset ds \
        && echo "  $slug: OK" || echo "  $slug: FAILED"
done

# ------------------------------------------------------------------ #
# Step 5: Print comparison table                                       #
# ------------------------------------------------------------------ #
echo ""
echo "=== Step 5: Comparison vs paper baseline ==="
$PY - <<'PYEOF'
import pandas as pd, glob, os

METRICS_DIR = "/mnt/home2/junhyun/cvsg/metrics_dollarstreet"

def load_model_metrics(model_name):
    path = os.path.join(METRICS_DIR, f"object_region_pergroup_pr_{model_name}_inceptionv3_3.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return {
        "model": model_name,
        "precision": df["precision"].mean(),
        "recall":    df["recall"].mean(),
        "density":   df["density"].mean(),
        "coverage":  df["coverage"].mean(),
    }

rows = []
# Paper baselines
for m in ["vscore0_cfg2", "vscore0_cfg4", "vscore0.05_cfg2", "vscore0.05_cfg6"]:
    r = load_model_metrics(m)
    if r:
        rows.append(r)

# SDM results
import sys, os
sys.path.insert(0, os.environ.get("MODES_ENV", ""))
modes_str = os.environ.get("MODES", "sdm_none,sdm_real_only,sdm_lgG0p05")
for slug in modes_str.split(","):
    r = load_model_metrics(slug)
    if r:
        rows.append(r)

df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format="%.4f"))
PYEOF

echo ""
echo "=== Pipeline complete ==="
echo "GEN_DIR:     $GEN_DIR"
echo "FEATURES_DIR: $FEATURES_DIR"
echo "METRICS_DIR: $METRICS_DIR"
