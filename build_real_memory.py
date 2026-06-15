"""
Build a compressed real-dataset memory bank for SDM-cVSG.

Usage:
    python build_real_memory.py \
        --image_dir DATA/real_images \
        --out outputs/memory/real_memory.pt \
        --memory_size 4096 \
        --eval_size 20000 \
        --batch_size 64 \
        --device cuda \
        --seed 0 \
        --feature_model clip
"""

import argparse
import os
import random
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)


def find_images(root: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = []
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        for fn in filenames:
            if Path(fn).suffix.lower() in exts:
                paths.append(os.path.join(dirpath, fn))
    return sorted(paths)


def make_clip_preprocess(size: int = 224):
    return transforms.Compose([
        transforms.Resize(size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def load_openai_clip(device: str):
    try:
        import clip as openai_clip
        model, preprocess = openai_clip.load("ViT-B/32", device=device,
                                              download_root="../models/openai_clip")
        return model, preprocess, "openai_clip_vitb32"
    except Exception as e:
        raise RuntimeError(f"Could not load OpenAI CLIP: {e}")


@torch.no_grad()
def extract_features(
    paths: List[str],
    model,
    preprocess,
    device: str,
    batch_size: int = 64,
) -> torch.Tensor:
    all_feats = []
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i : i + batch_size]
        imgs = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                imgs.append(preprocess(img))
            except Exception:
                pass
        if not imgs:
            continue
        batch = torch.stack(imgs).to(device)
        feats = model.encode_image(batch).float()
        feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        all_feats.append(feats.cpu())
        if (i // batch_size) % 10 == 0:
            print(f"  [{i + len(imgs)}/{len(paths)}] features extracted", flush=True)
    return torch.cat(all_feats, dim=0) if all_feats else torch.empty(0, 512)


def reservoir_sample(n_total: int, k: int, rng: random.Random) -> List[int]:
    """Reservoir sampling: select k indices from [0, n_total) uniformly."""
    reservoir = list(range(min(k, n_total)))
    for i in range(k, n_total):
        j = rng.randint(0, i)
        if j < k:
            reservoir[j] = i
    return sorted(reservoir)


def compute_delta_D(features: torch.Tensor, max_samples: int = 5000) -> float:
    n = features.shape[0]
    if n < 32:
        return 0.85
    sub = features[:min(max_samples, n)]
    sims = sub @ sub.T                           # [N, N]
    sims.fill_diagonal_(-2.0)                    # exclude self
    nn_sims = sims.max(dim=-1).values            # [N]
    delta = nn_sims.quantile(0.95).item()
    return float(delta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir",   required=True)
    parser.add_argument("--out",         required=True)
    parser.add_argument("--memory_size", type=int,   default=4096)
    parser.add_argument("--eval_size",   type=int,   default=20000)
    parser.add_argument("--batch_size",  type=int,   default=64)
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--seed",        type=int,   default=0)
    parser.add_argument("--feature_model", default="clip")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Scanning images in {args.image_dir} ...")
    all_paths = find_images(args.image_dir)
    print(f"  Found {len(all_paths)} images.")

    if len(all_paths) == 0:
        raise RuntimeError("No images found.")

    print("Loading CLIP model ...")
    model, preprocess, model_name = load_openai_clip(args.device)
    model.eval()

    # decide eval subset
    n_total = len(all_paths)
    if args.eval_size < 0 or args.eval_size >= n_total:
        eval_indices = list(range(n_total))
    else:
        eval_indices = reservoir_sample(n_total, args.eval_size, rng)
    eval_paths = [all_paths[i] for i in eval_indices]

    # extract eval features
    print(f"Extracting eval features for {len(eval_paths)} images ...")
    t0 = time.time()
    eval_features = extract_features(eval_paths, model, preprocess, args.device, args.batch_size)
    print(f"  Extraction done in {time.time()-t0:.1f}s, shape={tuple(eval_features.shape)}")

    # reservoir-sample memory from eval
    n_eval = eval_features.shape[0]
    mem_size = min(args.memory_size, n_eval)
    mem_indices = reservoir_sample(n_eval, mem_size, rng)
    memory_features = eval_features[mem_indices]
    memory_paths    = [eval_paths[i] for i in mem_indices]

    # compute delta_D from the guidance memory subset (consistent with guidance queries).
    # Using eval_features here would give a higher threshold (more near-neighbours in
    # a larger set) that generated images can't reach in the smaller memory space.
    print("Computing delta_D ...")
    delta_D = compute_delta_D(memory_features)
    print(f"  delta_D = {delta_D:.4f} (calibrated from {memory_features.shape[0]}-image guidance memory)")

    D = eval_features.shape[1]
    print(f"\nMemory summary:")
    print(f"  memory_size  = {memory_features.shape[0]}")
    print(f"  eval_size    = {eval_features.shape[0]}")
    print(f"  feature_dim  = {D}")
    print(f"  delta_D      = {delta_D:.4f}")
    print(f"  feature_model= {model_name}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "memory_features": memory_features.float(),
        "eval_features":   eval_features.float(),
        "memory_paths":    memory_paths,
        "eval_paths":      eval_paths,
        "feature_model":   model_name,
        "delta_D":         delta_D,
        "metadata": {
            "memory_size":  memory_features.shape[0],
            "eval_size":    eval_features.shape[0],
            "feature_dim":  D,
            "seed":         args.seed,
            "image_dir":    args.image_dir,
        },
    }
    torch.save(payload, str(out_path))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
