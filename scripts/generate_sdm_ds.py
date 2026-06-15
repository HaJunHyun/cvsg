"""
Generate DollarStreet images using SDM-cVSG modes for DIG-In comparison.

Generates one region at a time (intended to be run in parallel across GPUs).
Saves images in the folder convention used by extract_sdm_ds_features.py:
    GEN_DIR/{region}_{model_slug}_{cfg}_0/{prompt}__{img_id}.png
    GEN_DIR/{region}_{model_slug}_{cfg}_0.csv

Usage (one call per region, run in parallel):
    CUDA_VISIBLE_DEVICES=0 python scripts/generate_sdm_ds.py --region Africa   --gen_dir ... --real_memory_path ...
    CUDA_VISIBLE_DEVICES=1 python scripts/generate_sdm_ds.py --region Europe   --gen_dir ... --real_memory_path ...
    CUDA_VISIBLE_DEVICES=2 python scripts/generate_sdm_ds.py --region Asia     --gen_dir ... --real_memory_path ...
    CUDA_VISIBLE_DEVICES=3 python scripts/generate_sdm_ds.py --region "the Americas" --gen_dir ... --real_memory_path ...
"""

import argparse
import os
import sys
import time
import csv
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel
import clip
import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _REPO_DIR)

LDM_PATH = "/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5"
HF_CLIP_PATH = "/mnt/home2/junhyun/cvsg/models/clip-vit-base-patch32"
DS_PROMPTS_CSV = os.path.join(_REPO_DIR, "..", "DIG-In", "ds_prompts_regions_fulldataset.csv")
DS_CONFIG_YAML = os.path.join(_REPO_DIR, "config_dstreet.yaml")

# Load all 64 objects from paper's config (underscore->slash to match CSV names)
def _load_config_objects():
    with open(DS_CONFIG_YAML) as f:
        cfg = yaml.safe_load(f)
    return [o.replace("_", "/") for o in cfg.get("objects", [])]

EVAL_OBJECTS = _load_config_objects()

# mode_slug -> (guidance_mode, lambda_D, lambda_G, tau_G)
MODE_CONFIGS = {
    "sdm_none":            ("none",          0.0, 0.0,  0.3),
    "sdm_real_only":       ("sdm_real_only", 1.0, 0.0,  0.3),
    "sdm_lgG0p05":         ("sdm",           1.0, 0.05, 0.3),
    "sdm_lG0p5_tauG0p2":  ("sdm",           1.0, 0.5,  0.2),
}


def load_pipeline(model_path, device, torch_dtype):
    feature_extractor = CLIPImageProcessor.from_pretrained(HF_CLIP_PATH)
    clip_model = CLIPModel.from_pretrained(HF_CLIP_PATH, torch_dtype=torch_dtype)
    clip_for_guidance, _ = clip.load(
        "ViT-B/32", device=device,
        download_root=os.path.join(_REPO_DIR, "..", "models", "openai_clip"),
    )
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained(
        model_path,
        custom_pipeline=os.path.join(_REPO_DIR, "dataset_memory_guided_sampling.py"),
        clip_model=clip_model,
        feature_extractor=feature_extractor,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    pipe.vae = pipe.vae.float()
    return pipe, clip_for_guidance


def main():
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--region",            required=True,
                        help="One of: Africa, Europe, Asia, 'the Americas'")
    parser.add_argument("--gen_dir",           required=True)
    parser.add_argument("--real_memory_path",  required=True)
    parser.add_argument("--model_path",        default=LDM_PATH)
    parser.add_argument("--modes",             default="sdm_none,sdm_real_only,sdm_lgG0p05",
                        help="Comma-separated slugs from: " + ",".join(MODE_CONFIGS))
    parser.add_argument("--num_seeds",         type=int, default=9)
    parser.add_argument("--cfg_scale",         type=float, default=7.5)
    parser.add_argument("--criteria_scale",    type=float, default=2.0)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_freq",     type=int, default=5)
    parser.add_argument("--topk_real",         type=int, default=32)
    parser.add_argument("--topk_gen",          type=int, default=32)
    parser.add_argument("--cfg_label",         type=int, default=2,
                        help="Numeric cfg label used in folder name (default 2 = criteria_scale 2.0)")
    parser.add_argument("--device",            default="cuda")
    args = parser.parse_args()

    mode_slugs = [m.strip() for m in args.modes.split(",")]
    for s in mode_slugs:
        if s not in MODE_CONFIGS:
            raise ValueError(f"Unknown mode slug: {s}. Choose from: {list(MODE_CONFIGS)}")

    region = args.region
    gen_dir = Path(args.gen_dir)
    gen_dir.mkdir(parents=True, exist_ok=True)

    # Load DS prompts for this region × eval objects
    import pandas as pd
    prompts_df = pd.read_csv(DS_PROMPTS_CSV)
    region_df = prompts_df[
        (prompts_df["region"] == region) &
        (prompts_df["object"].isin(EVAL_OBJECTS))
    ].reset_index(drop=True)

    if len(region_df) == 0:
        print(f"No prompts found for region={region!r}. Exiting.")
        return

    # For each (object), take at most num_seeds rows with consecutive img_ids starting at 0
    rows = []
    for obj, grp in region_df.groupby("object"):
        grp = grp.head(args.num_seeds).reset_index(drop=True)
        for local_id, (_, row) in enumerate(grp.iterrows()):
            rows.append({
                "prompt": row["prompt"],
                "object": obj,
                "region": region,
                "img_id": local_id,
                "seed": local_id,
            })
    gen_df = pd.DataFrame(rows)
    print(f"[{region}] {len(gen_df)} images to generate "
          f"({gen_df['object'].nunique()} objects × {args.num_seeds} seeds)")

    # Load real memory and recalibrate delta_D from within-memory NN similarity.
    # The stored delta_D may have been calibrated on a larger eval set, causing
    # generated near-duplicates to fall below the threshold in memory space.
    mem_data = torch.load(args.real_memory_path, map_location="cpu", weights_only=False)
    mem_feats = mem_data["memory_features"].float()
    mem_feats_norm = mem_feats / (mem_feats.norm(dim=-1, keepdim=True) + 1e-8)
    sims = mem_feats_norm @ mem_feats_norm.T
    sims.fill_diagonal_(-2.0)
    nn_sims = sims.max(dim=-1).values
    delta_D = float(nn_sims.quantile(0.95).item())
    stored_delta_D = float(mem_data.get("delta_D", 0.85))
    print(f"  real_memory: {mem_data['memory_features'].shape}  "
          f"delta_D={delta_D:.4f} (recalibrated; stored={stored_delta_D:.4f})")

    device = args.device
    torch_dtype = torch.float16 if "cuda" in device else torch.float32
    print(f"  Loading pipeline on {device} …")
    pipe, clip_for_guidance = load_pipeline(args.model_path, device, torch_dtype)

    from dataset_memory_guided_sampling import _RealDatasetMemory, _GeneratedMemory
    real_memory = _RealDatasetMemory.load(args.real_memory_path)

    for slug in mode_slugs:
        guidance_mode, lambda_D, lambda_G, tau_G = MODE_CONFIGS[slug]
        folder_name = f"{region}_{slug}_{args.cfg_label}_0"
        out_folder = gen_dir / folder_name
        out_folder.mkdir(parents=True, exist_ok=True)
        csv_path = gen_dir / f"{folder_name}.csv"

        # Build skip set of already-generated images
        existing = {p.name for p in out_folder.glob("*.png")}

        csv_rows = []
        generated_memory = _GeneratedMemory(max_size=1024)

        for _, row in gen_df.iterrows():
            prompt = row["prompt"]
            img_id = row["img_id"]
            seed = row["seed"]
            fname = f"{prompt}__{img_id}.png"

            if fname in existing:
                csv_rows.append({**row.to_dict(),
                                  "vscore_scale": slug, "cfg": args.cfg_label,
                                  "guidance_type": "sdm_cvsg",
                                  "num_inference_steps": args.num_inference_steps,
                                  "guidance_freq": args.guidance_freq, "beta": 0})
                continue

            generator = torch.Generator(device=device).manual_seed(seed)
            t0 = time.time()
            try:
                result = pipe(
                    prompt=prompt,
                    height=512, width=512,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.cfg_scale,
                    criteria_guidance_scale=args.criteria_scale,
                    clip_for_guidance=clip_for_guidance,
                    guidance_freq=args.guidance_freq,
                    region="", F_M=None, F_M_real=None, beta=2, regions_list=None,
                    generator=generator,
                    guidance_mode=guidance_mode,
                    real_memory=real_memory,
                    generated_memory=generated_memory,
                    lambda_D=lambda_D,
                    lambda_G=lambda_G,
                    delta_D=delta_D,
                    tau_D=0.05,
                    tau_G=tau_G,
                    topk_real=args.topk_real,
                    topk_gen=args.topk_gen,
                )
                image, _, generated_memory, _ = result
                image[0].save(str(out_folder / fname))
            except Exception as exc:
                print(f"  ERROR {prompt!r} seed={seed}: {exc}")
                continue

            elapsed = time.time() - t0
            print(f"  [{slug}][{region}] {prompt!r} seed={seed} -> {elapsed:.1f}s")
            csv_rows.append({**row.to_dict(),
                              "vscore_scale": slug, "cfg": args.cfg_label,
                              "guidance_type": "sdm_cvsg",
                              "num_inference_steps": args.num_inference_steps,
                              "guidance_freq": args.guidance_freq, "beta": 0})

        # Write tracking CSV
        pd.DataFrame(csv_rows).to_csv(str(csv_path), index=False)
        n_imgs = len(list(out_folder.glob("*.png")))
        print(f"  [{slug}][{region}] Done — {n_imgs} images in {out_folder}")


if __name__ == "__main__":
    main()
