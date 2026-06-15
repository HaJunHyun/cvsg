"""
SDM-cVSG experiment runner.

Usage:
    python generate_sdm_cvsg.py \
        --model_path /path/to/stable-diffusion-v1-5 \
        --real_memory_path outputs/memory/real_memory.pt \
        --prompts configs/sdm_prompts.txt \
        --out_dir outputs/sdm_experiment \
        --guidance_modes none,cvsg,sdm_real_only,sdm \
        --num_images_per_prompt 4 \
        --num_inference_steps 50 \
        --guidance_freq 5 \
        --cfg_scale 7.5 \
        --criteria_guidance_scale 2.0 \
        --lambda_D 1.0 \
        --lambda_G 0.3 \
        --topk_real 32 \
        --topk_gen 32 \
        --seed 0 \
        --device cuda
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from transformers import CLIPImageProcessor, CLIPModel

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LDM_PATH      = os.path.join(os.path.dirname(_SCRIPT_DIR), "models", "stable-diffusion-v1-5")
HF_CLIP_PATH  = os.path.join(os.path.dirname(_SCRIPT_DIR), "models", "clip-vit-base-patch32")
OAI_CLIP_PATH = os.path.join(os.path.dirname(_SCRIPT_DIR), "models", "openai_clip")


def slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:max_len]


def load_clip_models(device: str):
    import clip as openai_clip
    torch_dtype = torch.float16
    feature_extractor = CLIPImageProcessor.from_pretrained(HF_CLIP_PATH)
    clip_model        = CLIPModel.from_pretrained(HF_CLIP_PATH, torch_dtype=torch_dtype)
    clip_for_guidance, _ = openai_clip.load(
        "ViT-B/32", device=device, download_root=OAI_CLIP_PATH
    )
    return clip_for_guidance, clip_model, feature_extractor


def load_pipeline(device: str, clip_model, feature_extractor, model_path: str = LDM_PATH):
    torch_dtype = torch.float16
    pipe = DiffusionPipeline.from_pretrained(
        model_path,
        custom_pipeline=os.path.join(_SCRIPT_DIR, "dataset_memory_guided_sampling.py"),
        clip_model=clip_model,
        feature_extractor=feature_extractor,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    pipe = pipe.to(device)
    # Convert VAE to fp32: SDM guidance backprops through the VAE decode,
    # and fp16 backward can produce NaN for out-of-distribution intermediate timesteps.
    pipe.vae = pipe.vae.float()
    return pipe


def read_prompts(path: str):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",            default=LDM_PATH)
    parser.add_argument("--real_memory_path",      required=True)
    parser.add_argument("--prompts",               default=os.path.join(_SCRIPT_DIR, "configs", "sdm_prompts.txt"))
    parser.add_argument("--out_dir",               required=True)
    parser.add_argument("--guidance_modes",        default="none,sdm_real_only")
    parser.add_argument("--num_images_per_prompt", type=int,   default=4)
    parser.add_argument("--num_inference_steps",   type=int,   default=50)
    parser.add_argument("--guidance_freq",         type=int,   default=5)
    parser.add_argument("--cfg_scale",             type=float, default=7.5)
    parser.add_argument("--criteria_guidance_scale", type=float, default=2.0)
    parser.add_argument("--lambda_D",              type=float, default=1.0)
    parser.add_argument("--lambda_G",              type=float, default=0.3)
    parser.add_argument("--tau_G",                 type=float, default=0.3)
    parser.add_argument("--topk_real",             type=int,   default=32)
    parser.add_argument("--topk_gen",              type=int,   default=32)
    parser.add_argument("--generated_memory_max_size", type=int, default=1024)
    parser.add_argument("--seed",                  type=int,   default=0)
    parser.add_argument("--device",                default="cuda")
    parser.add_argument("--save_guidance_debug",   action="store_true")
    parser.add_argument("--out_name",              default=None,
                        help="Override output subdirectory name (default: guidance mode name)")
    args = parser.parse_args()

    # Override model path if provided
    model_path = args.model_path

    guidance_modes = [m.strip() for m in args.guidance_modes.split(",")]
    prompts        = read_prompts(args.prompts)
    out_dir        = Path(args.out_dir)

    # Load real memory and calibrate delta_D from within-memory NN similarity.
    # The stored delta_D was computed from a larger eval set (10K), but guidance
    # queries only the memory subset (4K). Near-duplicates may fall below the stored
    # threshold in memory space; recalibrating from within-memory ensures consistency.
    import torch as _torch
    mem_data = _torch.load(args.real_memory_path, map_location="cpu", weights_only=False)
    mem_feats = mem_data["memory_features"].float()
    mem_feats = mem_feats / (mem_feats.norm(dim=-1, keepdim=True) + 1e-8)
    sims = mem_feats @ mem_feats.T
    sims.fill_diagonal_(-2.0)
    nn_sims = sims.max(dim=-1).values
    delta_D = float(nn_sims.quantile(0.95).item())
    stored_delta_D = float(mem_data.get("delta_D", 0.85))
    print(f"Real memory: {mem_feats.shape[0]} vectors, "
          f"delta_D={delta_D:.4f} (recalibrated from memory; stored={stored_delta_D:.4f})")

    print("Loading CLIP and diffusion pipeline ...")
    clip_for_guidance, clip_model, feature_extractor = load_clip_models(args.device)
    pipe = load_pipeline(args.device, clip_model, feature_extractor, model_path=model_path)

    seeds = list(range(args.seed, args.seed + args.num_images_per_prompt))

    for mode in guidance_modes:
        out_name = args.out_name if args.out_name else mode
        print(f"\n=== guidance_mode={mode} (out_name={out_name}) ===")
        mode_dir = out_dir / out_name
        meta_path = mode_dir / "metadata.jsonl"
        mode_dir.mkdir(parents=True, exist_ok=True)

        # fresh generated memory per mode
        from dataset_memory_guided_sampling import GeneratedMemory, RealDatasetMemory
        generated_memory = GeneratedMemory(max_size=args.generated_memory_max_size)
        real_memory = (
            RealDatasetMemory.load(args.real_memory_path)
            if mode.startswith("sdm")
            else None
        )

        debug_all = []

        with open(meta_path, "w") as meta_fh:
            for prompt in prompts:
                slug   = slugify(prompt)
                img_dir = mode_dir / slug
                img_dir.mkdir(parents=True, exist_ok=True)

                for i_seed, seed in enumerate(seeds):
                    img_path = img_dir / f"seed_{seed:03d}.png"
                    if img_path.exists():
                        print(f"  skip (exists): {img_path}")
                        continue

                    generator = torch.Generator(device=args.device).manual_seed(seed)
                    t_start   = time.time()

                    try:
                        result = pipe(
                            prompt=prompt,
                            guidance_scale=args.cfg_scale,
                            criteria="vscore_clip",
                            criteria_guidance_scale=(
                                args.criteria_guidance_scale if mode != "none" else 0.0
                            ),
                            generator=generator,
                            num_inference_steps=args.num_inference_steps,
                            clip_for_guidance=clip_for_guidance,
                            guidance_freq=args.guidance_freq,
                            region="",
                            F_M=None,
                            F_M_real=None,
                            beta=2,
                            regions_list=None,
                            guidance_mode=mode,
                            real_memory=real_memory,
                            generated_memory=generated_memory,
                            lambda_D=args.lambda_D,
                            lambda_G=args.lambda_G,
                            delta_D=delta_D,
                            tau_D=0.05,
                            tau_G=args.tau_G,
                            topk_real=args.topk_real,
                            topk_gen=args.topk_gen,
                            save_guidance_debug=args.save_guidance_debug,
                        )
                        images, _, generated_memory, dbg_log = result
                        image = images[0]
                    except Exception as exc:
                        print(f"  ERROR for mode={mode} prompt={prompt!r} seed={seed}: {exc}")
                        continue

                    elapsed = time.time() - t_start
                    image.save(str(img_path))

                    meta_row = {
                        "prompt":        prompt,
                        "seed":          seed,
                        "image_path":    str(img_path),
                        "guidance_mode": out_name,
                        "seconds":       round(elapsed, 2),
                        "lambda_D":      args.lambda_D,
                        "lambda_G":      args.lambda_G,
                        "delta_D":       delta_D,
                        "topk_real":     args.topk_real,
                        "topk_gen":      args.topk_gen,
                        "generated_memory_length": len(generated_memory),
                    }
                    meta_fh.write(json.dumps(meta_row) + "\n")
                    meta_fh.flush()

                    if args.save_guidance_debug and dbg_log:
                        debug_all.extend(dbg_log)

                    print(f"  [{mode}] {prompt[:35]!r} seed={seed} -> {elapsed:.1f}s")

        if args.save_guidance_debug and debug_all:
            dbg_path = mode_dir / "guidance_debug.jsonl"
            with open(dbg_path, "w") as f:
                for row in debug_all:
                    f.write(json.dumps(row) + "\n")
            print(f"  Guidance debug log: {dbg_path}")

    print(f"\nDone. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
