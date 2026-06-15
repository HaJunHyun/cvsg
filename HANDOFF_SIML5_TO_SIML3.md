# Handoff: SDM-cVSG Streaming Memory Implementation

**Written:** 2026-06-15  
**From machine:** siml5  
**To machine:** siml3  
**Project root:** `/mnt/home2/junhyun/cvsg/Contextualized-Vendi-Score-Guidance/`

---

## 1. Current goal

We are building **streaming mini-batch duplicate-avoidance guidance** for SDM-cVSG (Stable Diffusion Memory — Contextualized Vendi Score Guidance). The core idea: instead of a pre-built offline real-image memory (4K images), we update the memory incrementally as we stream through real-image mini-batches. This lets the method work with arbitrarily large real datasets without loading everything into GPU memory up front.

**Immediate next action:** run a smoke test of `streaming_sdm_constant` (constant mode, reward always fires — no delta_D threshold) with `lambda_G=0.3` to verify the reward actually steers generation. The constant-mode smoke test was interrupted and has NOT been run yet.

After that, the streaming method should be evaluated on DollarStreet with DIG-In metrics, same setup as the offline SDM.

---

## 2. Files modified / created

All under `/mnt/home2/junhyun/cvsg/Contextualized-Vendi-Score-Guidance/`.

### New files

| File | Lines | Purpose |
|---|---|---|
| `streaming_sdm_memory.py` | 495 | `StreamingRealDatasetMemory` class + reward helpers |
| `run_streaming_sdm_cvsg.py` | 385 | CLI runner for the streaming pipeline |
| `tests/test_streaming_sdm_memory.py` | ~120 | 11 unit tests for the streaming memory |
| `results_visualization.ipynb` | — | Jupyter notebook visualising all HP search results |

### Modified files

| File | What changed |
|---|---|
| `dataset_memory_guided_sampling.py` (840 lines) | Added 8 streaming guidance modes; `use_noisy_x0_mixture` default changed from `True` → `False`; gradient scale changed from `latents.norm()` to `features_.norm()`; added `_GeneratedMemory.get_recent_features(n)` |

---

## 3. Key design decisions (already locked in — do not revisit)

### `streaming_sdm_memory.py` — `StreamingRealDatasetMemory`

Three memory stores queried together at inference time:
- **Permanent** (`M_perm`): reservoir-sampled from all committed batches, up to `capacity=4096`
- **Current-batch** (`E_k`): real images in the current real mini-batch (hot, most relevant)
- **Hard-negative** (`M_hard`): real images most similar to recently generated images, up to `hard_capacity=1024`

Lifecycle: `start_batch(features, paths)` → generate images → `commit_batch(recent_gen_features)`.

GPU cache: per-store tensors cached by `(name, device_str)`, invalidated on every update.

### `dataset_memory_guided_sampling.py` — gradient scale

**`_ln_s = features_.detach().float().norm(2)`** (≈12), NOT `latents.norm()` (≈128). Using latents.norm() causes gradient explosion. This is intentional and correct.

### `use_noisy_x0_mixture` default = `False`

Reward is evaluated on the clean DDIMApprox x̂₀,t, not the noisy mixture. This was an explicit bug fix — do not change back to True.

### `calibrate_delta_D`

After `commit_batch`, can compute delta_D as p95 of within-batch NN cosine similarities (same logic as offline SDM calibration). Implemented but found to be **not useful for small streaming batches** — DollarStreet images cluster by object so within-batch p95 ≈ 0.89, still too high. Use **constant mode** instead for streaming.

### Smoothmax for r_G

Diversity reward uses logsumexp (smoothmax): `r_G = -log(Σ exp(s_i / tau_G)) * tau_G`, not hard max.

---

## 4. Guidance modes (all implemented in `dataset_memory_guided_sampling.py`)

```
streaming_sdm_real_only           — r_D only, threshold (delta_D)
streaming_sdm_real_only_constant  — r_D only, always fires (r_D = -max_sim)
streaming_sdm_gen_only            — r_G only (no real_memory needed)
streaming_sdm                     — r_D + r_G, threshold
streaming_sdm_constant            — r_D + r_G, r_D always fires (NEXT TO TEST)
streaming_current_batch_only      — ablation: query only E_k
streaming_permanent_only          — ablation: query only M_perm
streaming_no_hard                 — ablation: M_perm ∪ E_k, no hard memory
```

---

## 5. Commands already tried

### Smoke test 1: `streaming_sdm_real_only` — FAILED (reward never fired)

```bash
cd /mnt/home2/junhyun/cvsg/Contextualized-Vendi-Score-Guidance
python run_streaming_sdm_cvsg.py \
  --real_image_dir /mnt/home2/junhyun/datasets/geodollar/images \
  --prompts configs/sdm_prompts.txt \
  --out_dir /tmp/smoke_streaming \
  --guidance_mode streaming_sdm_real_only \
  --lambda_D 1.0 --lambda_G 0.0 \
  --delta_D 0.85 \
  --real_batch_size 32 --prompts_per_real_batch 8 \
  --num_inference_steps 10 --guidance_freq 1 \
  --topk_real 16 \
  --save_guidance_debug
```

**Result:** `r_D = 0` for all 72 denoising steps across all images.  
`max_real_sim` ranged `0.558 – 0.854` — never exceeded `delta_D = 0.85`.

### Smoke test 2: `streaming_sdm_real_only` with `--calibrate_delta_D` — ALSO FAILED

```bash
python run_streaming_sdm_cvsg.py \
  --real_image_dir /mnt/home2/junhyun/datasets/geodollar/images \
  --prompts configs/sdm_prompts.txt \
  --out_dir /tmp/smoke_calibrate \
  --guidance_mode streaming_sdm_real_only \
  --lambda_D 1.0 --lambda_G 0.0 \
  --calibrate_delta_D \
  --real_batch_size 32 --prompts_per_real_batch 8 \
  --num_inference_steps 10 --guidance_freq 1 \
  --topk_real 16 \
  --save_guidance_debug
```

**Result:** calibrated `delta_D = 0.8899` (p95 of within-batch NN sims for 32 geodollar images). Still higher than `max_real_sim`, reward still never fired. Confirmed: calibration only makes sense after permanent memory reaches capacity (4K+ images).

**Evidence:** `/tmp/smoke_calibrate/guidance_debug.jsonl` — all 72 steps show `r_D: 0.0`.

---

## 6. Errors encountered

### Error: `test_reward_has_finite_gradient` failing

In `tests/test_streaming_sdm_memory.py`, random D=512 vectors have cosine sim ≈ 0 < delta=0.5, so `relu(0 - 0.5) = 0` and gradient is exactly zero. **Fixed** by using `e = l2_normalize(real_vec + 0.01 * randn)` so sim ≈ 1.0 > delta.

### Non-error finding: delta_D = 0.9246 from offline calibration

The offline SDM calibration (4K DollarStreet images) gives `delta_D = 0.9246`. For a 32-image streaming batch the typical `max_real_sim` of a generated image is `0.55 – 0.85`, well below both 0.85 and 0.9246. Threshold mode is essentially disabled for streaming until memory is large.

---

## 7. Current hypothesis

Constant mode (`r_D = -max_sim`, no threshold) is the correct default for streaming SDM because:
1. The threshold was calibrated for a 4K offline memory — irrelevant at batch scale
2. `max_real_sim` of 0.55–0.85 is still meaningful — we want to push away from those images
3. The constant reward is always active and will guide from step 1

The next smoke test (`streaming_sdm_constant`, `lambda_G=0.3`) should confirm that:
- `r_D` and `r_G` are both non-zero throughout generation
- `grad_norm` is reasonable (it was `0.0` in the threshold test)
- Generated images are visually different from each other

---

## 8. Exact next commands to run

### Step 1: smoke test with constant mode (PRIORITY — not yet run)

```bash
cd /mnt/home2/junhyun/cvsg/Contextualized-Vendi-Score-Guidance
python run_streaming_sdm_cvsg.py \
  --real_image_dir /mnt/home2/junhyun/datasets/geodollar/images \
  --prompts configs/sdm_prompts.txt \
  --out_dir /tmp/smoke_constant \
  --guidance_mode streaming_sdm_constant \
  --lambda_D 1.0 --lambda_G 0.3 \
  --delta_D 0.85 \
  --tau_G 0.2 \
  --real_batch_size 32 --prompts_per_real_batch 8 \
  --num_inference_steps 10 --guidance_freq 1 \
  --topk_real 16 --topk_gen 32 \
  --save_guidance_debug
```

Then inspect the debug log:

```bash
python3 -c "
import json
lines = [json.loads(l) for l in open('/tmp/smoke_constant/guidance_debug.jsonl')]
fired = [l for l in lines if l['r_D'] != 0.0]
rG_fired = [l for l in lines if l.get('r_G') is not None and l['r_G'] != 0.0]
sims = [l['max_real_sim'] for l in lines]
gnorms = [l['grad_norm'] for l in lines]
print(f'Steps: {len(lines)}, r_D fired: {len(fired)}, r_G fired: {len(rG_fired)}')
print(f'max_real_sim: {min(sims):.4f} – {max(sims):.4f}')
print(f'grad_norm: {min(gnorms):.4f} – {max(gnorms):.4f}')
print()
for l in lines[:3]:
    print(l)
"
```

Success looks like: `r_D fired = len(lines)`, `grad_norm > 0` throughout, `r_G fired` for most steps after a few images are in generated memory.

### Step 2: run tests to confirm nothing broken

```bash
cd /mnt/home2/junhyun/cvsg/Contextualized-Vendi-Score-Guidance
python -m pytest tests/ -q
# Should be: 48 passed
```

### Step 3: (after smoke test passes) full DollarStreet run with streaming_sdm_constant

To be designed — needs same setup as the offline `generate_sdm_cvsg.py` pipeline but calling `run_streaming_sdm_cvsg.py` instead.

---

## 9. Things to avoid repeating

1. **Do not use `streaming_sdm_real_only` (threshold mode) for initial smoke tests** — it will always report `r_D = 0` until the permanent memory is large (4K+ images). Use `streaming_sdm_constant` or `streaming_sdm_real_only_constant`.

2. **Do not change `use_noisy_x0_mixture` back to `True`** — was a confirmed bug, offline SDM results depended on this being `False`.

3. **Do not use `latents.norm()` for gradient scale** — causes explosion. Must use `features_.detach().float().norm(2)` (≈12).

4. **Do not re-run `--calibrate_delta_D` for small batches** — p95 of a 32-image geodollar batch comes out ≈0.89, higher than typical generated-vs-real sim, so the threshold still doesn't fire. Calibration is only useful once permanent memory has thousands of images.

5. **Do not confuse `sdm_real_only` (offline SDM) with `streaming_sdm_real_only` (streaming)** — the offline `sdm_real_only` uses a pre-built 4K memory and works correctly. The streaming variant needs constant mode at small batch sizes.

6. **The DollarStreet DIG-In comparison between cvsg and SDM showed SDM underperforming** (lower density/coverage). Suspected reasons: (a) SDM HP search was done on geodollar, not DollarStreet; (b) earlier pipeline bugs (since fixed); (c) 86% image completion rate in some runs. Do not conclude SDM is worse without a clean rerun.

7. **The offline delta_D = 0.9246** is what the offline SDM calibration produces on 4K DollarStreet images. Don't use this value for streaming (too high).

---

## 10. Test suite status

```
48 passed, 4 warnings in 16.56s
  ├── tests/test_sdm_cvsg.py      (existing)
  ├── tests/test_sdm_memory.py    (existing)
  └── tests/test_streaming_sdm_memory.py  (11 new tests — all pass)
```

---

## 11. Results summary (for context)

### Geodollar HP search (offline SDM, 32 images each)

Best Vendi scores:
- `sdm_lG1p0` — Vendi 8.83, CLIP 0.260
- `sdm_lG0p5` — Vendi 8.78, CLIP 0.275
- `sdm_lG1p0_tauG0p1` (grid2D) — Vendi 9.32, CLIP 0.262
- **Chosen for full pipeline:** `sdm_lG0p5_tauG0p2` — Vendi 8.89, CLIP 0.275

Baseline `none`: Vendi 4.41, CLIP 0.300.

### DollarStreet DIG-In (4 regions, InceptionV3, k=3)

| Model | Precision | Recall | Density | Coverage |
|---|---|---|---|---|
| vscore0.05_cfg6 (best cvsg) | 0.483 | 0.451 | 0.685 | 0.185 |
| sdm_lG0p5_tauG0p2 | 0.420 | 0.451 | 0.440 | 0.108 |
| sdm_none | 0.402 | 0.459 | 0.405 | 0.093 |

SDM trails cvsg on density/coverage. Likely due to HP transfer problem + old bugs. Clean rerun needed.

---

## 12. Where output data lives

```
/mnt/home2/junhyun/cvsg/outputs/hpsearch_geodollar/metrics.csv   — 22-mode geodollar HP search
/mnt/home2/junhyun/cvsg/outputs/grid2d_geodollar/metrics.csv     — 4-mode 2D grid
/mnt/home2/junhyun/cvsg/metrics_dollarstreet/                     — 19 DIG-In CSVs
/tmp/smoke_calibrate/guidance_debug.jsonl                         — failed threshold smoke test log
/tmp/smoke_calibrate/{00000..00006}.png                           — images from that smoke test
```

Notebook to visualise everything:
```
results_visualization.ipynb
```
Run in the `cvsg` conda env: `conda activate cvsg && jupyter notebook`
