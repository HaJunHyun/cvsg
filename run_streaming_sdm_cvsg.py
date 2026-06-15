"""
Streaming SDM-cVSG runner.

Generates images guided by a StreamingRealDatasetMemory that is updated
incrementally as the runner processes real mini-batches.

Usage example
-------------
    python run_streaming_sdm_cvsg.py \\
        --real_image_dir   /path/to/real_images \\
        --model_path       /path/to/stable-diffusion-v1-5 \\
        --prompts          configs/sdm_prompts.txt \\
        --out_dir          /path/to/output \\
        --guidance_mode    streaming_sdm_real_only \\
        --lambda_D         1.0 \\
        --lambda_G         0.0 \\
        --delta_D          0.85 \\
        --memory_capacity  4096 \\
        --real_batch_size  64 \\
        --prompts_per_real_batch 4 \\
        --save_guidance_debug

Loop order
----------
    for each real batch B_k:
        encode B_k with CLIP
        streaming_memory.start_batch(B_k_features)
        for each prompt assigned to this batch:
            generate image with pipe(..., real_memory=streaming_memory)
            save image
        streaming_memory.commit_batch(recent_generated_features)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch
from PIL import Image
from torchvision import transforms
from transformers import CLIPImageProcessor, CLIPModel

import clip

_REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO_DIR)

HF_CLIP_PATH = "/mnt/home2/junhyun/cvsg/models/clip-vit-base-patch32"
LDM_PATH     = "/mnt/home2/junhyun/cvsg/models/stable-diffusion-v1-5"

OPENAI_CLIP_DOWNLOAD = os.path.join(_REPO_DIR, "..", "models", "openai_clip")


# ------------------------------------------------------------------ #
#  Image loading                                                       #
# ------------------------------------------------------------------ #

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(directory: str) -> List[Path]:
    return sorted(
        p for p in Path(directory).rglob("*") if p.suffix.lower() in IMAGE_EXTS
    )


def load_image_for_clip(path: Path, preprocess) -> Optional[torch.Tensor]:
    try:
        img = Image.open(path).convert("RGB")
        return preprocess(img)
    except Exception as e:
        print(f"  Warning: could not load {path}: {e}")
        return None


# ------------------------------------------------------------------ #
#  Pipeline loader                                                     #
# ------------------------------------------------------------------ #

def load_pipeline(model_path: str, device: str, torch_dtype):
    feature_extractor = CLIPImageProcessor.from_pretrained(HF_CLIP_PATH)
    clip_model        = CLIPModel.from_pretrained(HF_CLIP_PATH, torch_dtype=torch_dtype)
    clip_for_guidance, preprocess_clip = clip.load(
        "ViT-B/32",
        device=device,
        download_root=OPENAI_CLIP_DOWNLOAD,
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
    # Clear diffusers module cache so the latest pipeline source is used.
    cache = os.path.expanduser(
        "~/.cache/huggingface/modules/diffusers_modules/local/dataset_memory_guided_sampling.py"
    )
    if os.path.exists(cache):
        os.remove(cache)
    return pipe, clip_for_guidance, preprocess_clip


# ------------------------------------------------------------------ #
#  Batch encoding                                                      #
# ------------------------------------------------------------------ #

@torch.no_grad()
def encode_images(
    paths: List[Path],
    preprocess,
    clip_for_guidance,
    device: str,
    batch_size: int = 32,
) -> torch.Tensor:
    """Encode a list of image paths into L2-normalised CLIP features [N, D]."""
    all_feats = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        tensors = [load_image_for_clip(p, preprocess) for p in chunk]
        tensors = [t for t in tensors if t is not None]
        if not tensors:
            continue
        imgs   = torch.stack(tensors, dim=0).to(device)
        feats  = clip_for_guidance.encode_image(imgs).float()
        feats  = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        all_feats.append(feats.cpu())

    if not all_feats:
        return torch.zeros(0, 512)
    return torch.cat(all_feats, dim=0)


# ------------------------------------------------------------------ #
#  Main                                                                #
# ------------------------------------------------------------------ #

def main():
    from streaming_sdm_memory import StreamingRealDatasetMemory
    from dataset_memory_guided_sampling import _GeneratedMemory

    parser = argparse.ArgumentParser(
        description="Streaming SDM-cVSG image generation runner."
    )
    # I/O
    parser.add_argument("--real_image_dir",    required=True)
    parser.add_argument("--model_path",        default=LDM_PATH)
    parser.add_argument("--prompts",           required=True,
                        help="Text file with one prompt per line.")
    parser.add_argument("--out_dir",           required=True)
    # Memory
    parser.add_argument("--memory_capacity",   type=int, default=4096)
    parser.add_argument("--hard_capacity",     type=int, default=1024)
    parser.add_argument("--generated_memory_max_size", type=int, default=1024)
    parser.add_argument("--recent_generated_for_hard", type=int, default=32,
                        help="How many recent generated features to use for hard-memory update.")
    parser.add_argument("--save_memory_every", type=int, default=10,
                        help="Save streaming memory checkpoint every N real batches.")
    # Batching
    parser.add_argument("--real_batch_size",           type=int, default=64)
    parser.add_argument("--prompts_per_real_batch",    type=int, default=4)
    # Guidance
    parser.add_argument("--guidance_mode",     default="streaming_sdm_real_only",
                        choices=[
                            "none",
                            "streaming_sdm_real_only",
                            "streaming_sdm_real_only_constant",
                            "streaming_sdm_gen_only",
                            "streaming_sdm",
                            "streaming_sdm_constant",
                            "streaming_current_batch_only",
                            "streaming_permanent_only",
                            "streaming_no_hard",
                        ])
    parser.add_argument("--lambda_D",          type=float, default=1.0)
    parser.add_argument("--lambda_G",          type=float, default=0.0)
    parser.add_argument("--delta_D",           type=float, default=0.85,
                        help="Duplicate-avoidance threshold. Ignored by constant modes. "
                             "Overridden at runtime if --calibrate_delta_D is set.")
    parser.add_argument("--calibrate_delta_D", action="store_true",
                        help="After the first commit_batch, compute delta_D as p95 of "
                             "within-batch NN cosine similarities. Overrides --delta_D. "
                             "Ignored by constant modes.")
    parser.add_argument("--calibrate_delta_D_quantile", type=float, default=0.95,
                        help="Quantile for --calibrate_delta_D (default 0.95).")
    parser.add_argument("--tau_D",             type=float, default=0.05)
    parser.add_argument("--tau_G",             type=float, default=0.1)
    parser.add_argument("--topk_real",         type=int,   default=32)
    parser.add_argument("--topk_gen",          type=int,   default=32)
    # Diffusion
    parser.add_argument("--cfg_scale",         type=float, default=7.5)
    parser.add_argument("--criteria_guidance_scale", type=float, default=2.0)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_freq",     type=int,   default=5)
    # Misc
    parser.add_argument("--seed",              type=int,   default=0)
    parser.add_argument("--device",            default="cuda")
    parser.add_argument("--save_guidance_debug", action="store_true")
    parser.add_argument("--max_real_batches",  type=int,   default=None,
                        help="Stop after this many real batches (useful for smoke tests).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = out_dir / "memory_checkpoints"
    mem_dir.mkdir(exist_ok=True)

    device     = args.device
    torch_dtype = torch.float16 if "cuda" in device else torch.float32

    _is_constant_mode = "constant" in args.guidance_mode
    delta_D           = args.delta_D
    _delta_D_calibrated = False

    print(f"=== Streaming SDM-cVSG ===")
    print(f"  guidance_mode : {args.guidance_mode}")
    if _is_constant_mode:
        print(f"  lambda_D={args.lambda_D}  lambda_G={args.lambda_G}  (constant mode — delta_D unused)")
    else:
        cal_note = "will calibrate from first batch" if args.calibrate_delta_D else f"fixed={delta_D}"
        print(f"  lambda_D={args.lambda_D}  lambda_G={args.lambda_G}  delta_D={cal_note}")
    print(f"  memory_capacity={args.memory_capacity}  hard_capacity={args.hard_capacity}")
    print()

    # Load pipeline.
    print("Loading pipeline …")
    pipe, clip_for_guidance, preprocess_clip = load_pipeline(
        args.model_path, device, torch_dtype
    )

    # Load prompts.
    with open(args.prompts) as fh:
        prompts = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    print(f"Loaded {len(prompts)} prompts.")

    # Discover real images.
    all_image_paths = list_images(args.real_image_dir)
    print(f"Found {len(all_image_paths)} real images in {args.real_image_dir}.")

    # Initialise memories.
    streaming_memory = StreamingRealDatasetMemory(
        capacity=args.memory_capacity,
        hard_capacity=args.hard_capacity,
        seed=args.seed,
    )
    generated_memory = _GeneratedMemory(max_size=args.generated_memory_max_size)

    debug_log_path = out_dir / "guidance_debug.jsonl"
    meta_path      = out_dir / "metadata.jsonl"

    # Cycle prompts round-robin across real batches so every batch gets
    # exactly prompts_per_real_batch prompts, regardless of prompt list length.
    num_real_batches = max(
        1,
        (len(all_image_paths) + args.real_batch_size - 1) // args.real_batch_size,
    )
    if args.max_real_batches is not None:
        num_real_batches = min(num_real_batches, args.max_real_batches)
    n_p = len(prompts)
    prompts_per_batch = [
        [prompts[(i * args.prompts_per_real_batch + j) % n_p]
         for j in range(args.prompts_per_real_batch)]
        for i in range(num_real_batches)
    ]

    img_idx = 0

    for k, batch_start in enumerate(range(0, len(all_image_paths), args.real_batch_size)):
        if args.max_real_batches is not None and k >= args.max_real_batches:
            print(f"\nStopping after {args.max_real_batches} real batch(es) (--max_real_batches).")
            break
        batch_paths = all_image_paths[batch_start : batch_start + args.real_batch_size]
        batch_prompts = prompts_per_batch[k] if k < len(prompts_per_batch) else []

        print(f"\n--- Real batch {k+1}/{num_real_batches} "
              f"({len(batch_paths)} images, {len(batch_prompts)} prompts) ---")

        # 1. Encode real mini-batch.
        real_features = encode_images(
            batch_paths, preprocess_clip, clip_for_guidance, device
        )
        if real_features.shape[0] == 0:
            print("  No valid images in batch, skipping.")
            continue

        # 2. Start current-batch memory.
        streaming_memory.start_batch(
            features=real_features,
            paths=[str(p) for p in batch_paths],
        )
        print(f"  Memory — perm={streaming_memory.permanent_size}  "
              f"curr={streaming_memory.current_batch_size}  "
              f"hard={streaming_memory.hard_size}")

        # 3. Generate for each prompt in this batch.
        for prompt in batch_prompts:
            generator = torch.Generator(device=device).manual_seed(args.seed + img_idx)
            t0 = time.time()
            result = pipe(
                prompt=prompt,
                height=512, width=512,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.cfg_scale,
                criteria_guidance_scale=args.criteria_guidance_scale,
                clip_for_guidance=clip_for_guidance,
                guidance_freq=args.guidance_freq,
                region="", F_M=None, F_M_real=None, beta=2, regions_list=None,
                generator=generator,
                guidance_mode=args.guidance_mode,
                real_memory=streaming_memory,
                generated_memory=generated_memory,
                lambda_D=args.lambda_D,
                lambda_G=args.lambda_G,
                delta_D=delta_D,
                tau_D=args.tau_D,
                tau_G=args.tau_G,
                topk_real=args.topk_real,
                topk_gen=args.topk_gen,
                save_guidance_debug=args.save_guidance_debug,
            )
            images, _, generated_memory, dbg = result
            elapsed = time.time() - t0

            # Save image.
            fname = f"{img_idx:05d}.png"
            images[0].save(str(out_dir / fname))

            # Save metadata.
            with open(meta_path, "a") as fh:
                fh.write(json.dumps({
                    "idx": img_idx,
                    "image_path": str(out_dir / fname),
                    "prompt": prompt,
                    "seed": args.seed + img_idx,
                    "seconds": round(elapsed, 2),
                    "real_batch": k,
                    "elapsed_s": round(elapsed, 2),
                    "permanent_size": streaming_memory.permanent_size,
                    "current_batch_size": streaming_memory.current_batch_size,
                    "hard_size": streaming_memory.hard_size,
                    "generated_memory_size": len(generated_memory),
                }) + "\n")

            # Save debug log.
            if args.save_guidance_debug and dbg:
                with open(debug_log_path, "a") as fh:
                    for entry in dbg:
                        entry["img_idx"] = img_idx
                        fh.write(json.dumps(entry) + "\n")

            print(f"  [{img_idx:05d}] {prompt!r:.60s}  {elapsed:.1f}s")
            img_idx += 1

        # 4. Commit current batch.
        recent_gen = generated_memory.get_recent_features(n=args.recent_generated_for_hard)
        streaming_memory.commit_batch(recent_generated_features=recent_gen)
        print(f"  Committed. Memory — perm={streaming_memory.permanent_size}  "
              f"hard={streaming_memory.hard_size}")

        # Calibrate delta_D from first committed batch if requested.
        if (args.calibrate_delta_D and not _delta_D_calibrated
                and not _is_constant_mode
                and streaming_memory.memory_features_cpu is not None):
            from streaming_sdm_memory import calibrate_delta_D as _cal
            delta_D = _cal(
                streaming_memory.memory_features_cpu,
                quantile=args.calibrate_delta_D_quantile,
            )
            _delta_D_calibrated = True
            print(f"  [calibrate_delta_D] p{args.calibrate_delta_D_quantile*100:.0f} "
                  f"of within-batch NN sims → delta_D={delta_D:.4f} "
                  f"(was {args.delta_D:.4f})")

        # 5. Save memory checkpoint.
        if (k + 1) % args.save_memory_every == 0:
            ckpt = mem_dir / f"streaming_memory_batch_{k+1:04d}.pt"
            streaming_memory.save(str(ckpt))
            print(f"  Saved memory checkpoint: {ckpt}")

    # Final checkpoint.
    streaming_memory.save(str(mem_dir / "streaming_memory_final.pt"))
    print(f"\nDone. {img_idx} images → {out_dir}")


if __name__ == "__main__":
    main()
