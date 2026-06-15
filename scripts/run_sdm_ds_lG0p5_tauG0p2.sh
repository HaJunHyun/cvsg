#!/usr/bin/env bash
# Generate DollarStreet images with sdm_lG0p5_tauG0p2 (lambda_G=0.5, tau_G=0.2).
# Config chosen from 3x3 grid search: best Vendi/fidelity trade-off.
# Reuses the existing DollarStreet real memory to save build time.
# Runs all 4 regions in parallel, one GPU per region.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
DIGIN_DIR="$(dirname "$REPO_DIR")/DIG-In"
FEATURES_DIR="/mnt/home2/junhyun/cvsg/features_dollarstreet"
METRICS_DIR="/mnt/home2/junhyun/cvsg/metrics_dollarstreet"
PY=/mnt/home2/junhyun/.conda/envs/cvsg/bin/python
MODEL_PATH="/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5"

TIMESTAMP=$(date +%Y_%m_%d_%H_%M_%S)
GEN_DIR="/mnt/home2/junhyun/cvsg/generations_dollarstreet/sdm_lG0p5_tauG0p2_${TIMESTAMP}"
# Reuse existing memory (features are identical; delta_D recalibrated at runtime)
MEMORY_PATH="/mnt/home2/junhyun/cvsg/generations_dollarstreet/sdm_2026_06_14_15_38_05/real_memory.pt"
MODE="sdm_lG0p5_tauG0p2"

mkdir -p "$GEN_DIR" "$FEATURES_DIR" "$METRICS_DIR"

# Clear diffusers cache so updated pipeline is loaded from source
rm -f ~/.cache/huggingface/modules/diffusers_modules/local/dataset_memory_guided_sampling.py

echo "=== SDM DollarStreet: $MODE ==="
echo "  GEN_DIR:  $GEN_DIR"
echo "  MEMORY:   $MEMORY_PATH"
echo ""

run_region() {
    local gpu=$1 region=$2
    local log="$GEN_DIR/generate_$(echo "$region" | tr ' ' '_').log"
    CUDA_VISIBLE_DEVICES=$gpu $PY "$SCRIPT_DIR/generate_sdm_ds.py" \
        --region              "$region" \
        --gen_dir             "$GEN_DIR" \
        --real_memory_path    "$MEMORY_PATH" \
        --model_path          "$MODEL_PATH" \
        --modes               "$MODE" \
        --num_seeds           9 \
        --cfg_scale           7.5 \
        --criteria_scale      2.0 \
        --num_inference_steps 50 \
        --guidance_freq       5 \
        --topk_real           32 \
        --topk_gen            32 \
        --cfg_label           2 \
        >"$log" 2>&1
    echo "  [GPU $gpu] $region DONE"
}

echo "=== Step 1: Generate (4 regions in parallel) ==="
run_region 0 "Africa"       &
run_region 1 "Europe"       &
run_region 2 "Asia"         &
run_region 3 "the Americas" &
wait
echo "Generation complete."

# Verify image counts
echo ""
echo "=== Image counts per region ==="
for region in Africa Europe Asia "the Americas"; do
    slug=$(echo "$region" | tr ' ' '_')
    folder="$GEN_DIR/${region}_${MODE}_2_0"
    n=$(ls "$folder"/*.png 2>/dev/null | wc -l)
    echo "  $region: $n images (expected 576)"
done

echo ""
echo "=== Step 2: Extract InceptionV3 features ==="
CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT_DIR/extract_sdm_ds_features.py" \
    --gen_dir   "$GEN_DIR" \
    --models    "$MODE" \
    --cfg_label 2 \
    --out_dir   "$FEATURES_DIR" \
    --device    cuda

echo ""
echo "=== Step 3: Compute DIG-In metrics ==="
cd "$DIGIN_DIR"
CUDA_VISIBLE_DEVICES=0 $PY compute_metrics.py \
    -which_model    "$MODE" \
    -k_PR           3 \
    -which_metric   pergroup_pr \
    -which_features inceptionv3 \
    -which_dataset  ds

echo ""
echo "=== Results vs baselines ==="
$PY - <<'PYEOF'
import pandas as pd, os

METRICS_DIR = "/mnt/home2/junhyun/cvsg/metrics_dollarstreet"

def load(name):
    p = os.path.join(METRICS_DIR, f"object_region_pergroup_pr_{name}_inceptionv3_3.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    return {"model": name,
            "precision": df["precision"].mean(),
            "recall":    df["recall"].mean(),
            "density":   df["density"].mean(),
            "coverage":  df["coverage"].mean()}

rows = []
for m in ["vscore0_cfg2", "vscore0_cfg4", "vscore0.05_cfg2", "vscore0.05_cfg6",
          "sdm_none", "sdm_lgG0p05", "sdm_lG0p5_tauG0p2"]:
    r = load(m)
    if r:
        rows.append(r)

if rows:
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format="%.4f"))
else:
    print("No metrics found yet.")
PYEOF

echo ""
echo "=== Done. GEN_DIR: $GEN_DIR ==="
