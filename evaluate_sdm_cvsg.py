"""
Evaluate SDM-cVSG experiment outputs.

Usage:
    python evaluate_sdm_cvsg.py \
        --real_memory_path outputs/memory/real_memory.pt \
        --runs_dir outputs/sdm_experiment \
        --out_csv outputs/sdm_experiment/metrics.csv \
        --out_json outputs/sdm_experiment/metrics.json \
        --batch_size 64 \
        --device cuda
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OAI_CLIP_PATH = os.path.join(os.path.dirname(_SCRIPT_DIR), "models", "openai_clip")

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)

_clip_preprocess = transforms.Compose([
    transforms.Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
])


def load_clip(device: str):
    import clip as openai_clip
    model, _ = openai_clip.load("ViT-B/32", device=device, download_root=OAI_CLIP_PATH)
    return model


@torch.no_grad()
def encode_images(paths: List[str], model, device: str, batch_size: int = 64) -> torch.Tensor:
    all_feats = []
    for i in range(0, len(paths), batch_size):
        batch = []
        for p in paths[i : i + batch_size]:
            try:
                img = Image.open(p).convert("RGB")
                batch.append(_clip_preprocess(img))
            except Exception:
                pass
        if not batch:
            continue
        imgs = torch.stack(batch).to(device)
        feats = model.encode_image(imgs).float()
        feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        all_feats.append(feats.cpu())
    return torch.cat(all_feats, dim=0) if all_feats else torch.empty(0, 512)


@torch.no_grad()
def encode_texts(texts: List[str], model, device: str) -> torch.Tensor:
    import clip as openai_clip
    tokens = openai_clip.tokenize(texts, truncate=True).to(device)
    feats  = model.encode_text(tokens).float()
    feats  = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
    return feats.cpu()


def vendi_score(features: torch.Tensor, max_n: int = 512, eps: float = 1e-8) -> float:
    n = features.shape[0]
    if n > max_n:
        idx = torch.randperm(n)[:max_n]
        features = features[idx]
    n = features.shape[0]
    K = (features.float() @ features.float().T) / n
    try:
        eigvals = torch.linalg.eigvalsh(K)
    except Exception:
        eigvals = torch.linalg.eigvals(K).real
    eigvals = eigvals.clamp(min=0)
    total = eigvals.sum()
    if total < eps:
        return 1.0
    eigvals = eigvals / total
    mask = eigvals > eps
    entropy = -(eigvals[mask] * torch.log(eigvals[mask])).sum()
    return torch.exp(entropy).item()


def scan_mode_images(mode_dir: Path):
    """Return list of (image_path, prompt, seed) from metadata.jsonl."""
    meta_path = mode_dir / "metadata.jsonl"
    records = []
    if meta_path.exists():
        with open(meta_path) as f:
            for line in f:
                try:
                    records.append(json.loads(line.strip()))
                except Exception:
                    pass
    else:
        # fallback: scan for pngs
        for p in sorted(mode_dir.rglob("*.png")):
            records.append({"image_path": str(p), "prompt": "", "seed": 0, "seconds": 0.0})
    return records


def compute_metrics_for_mode(
    records: List[dict],
    clip_model,
    eval_features: torch.Tensor,
    delta_D: float,
    device: str,
    batch_size: int,
) -> dict:
    image_paths = [r["image_path"] for r in records]
    prompts     = [r.get("prompt", "") for r in records]
    seconds_list = [r.get("seconds", 0.0) for r in records]
    n = len(image_paths)
    if n == 0:
        return {"n_images": 0}

    print(f"  Encoding {n} generated images ...")
    gen_feats = encode_images(image_paths, clip_model, device, batch_size)

    # CLIP text-image score
    unique_prompts = list(dict.fromkeys(p for p in prompts if p))
    clip_text_scores = []
    if unique_prompts:
        text_feats_map = {}
        for up in unique_prompts:
            tf = encode_texts([up], clip_model, device)
            text_feats_map[up] = tf.squeeze(0)

        for i, (gf, pr) in enumerate(zip(gen_feats, prompts)):
            if pr and pr in text_feats_map:
                score = (gf @ text_feats_map[pr]).item()
                clip_text_scores.append(score)

    # generated diversity
    gen_vendi = vendi_score(gen_feats)
    n_gen = gen_feats.shape[0]
    if n_gen > 1:
        sims_gen = gen_feats @ gen_feats.T
        idx = torch.triu_indices(n_gen, n_gen, offset=1)
        upper = sims_gen[idx[0], idx[1]]
        gen_pw_mean = upper.mean().item()
        gen_pw_p95  = upper.quantile(0.95).item()
    else:
        gen_pw_mean = gen_pw_p95 = 0.0

    # real NN metrics
    E = eval_features.shape[0]
    chunk = 512
    all_nn_sims = []
    for i in range(0, n_gen, chunk):
        gf_chunk = gen_feats[i : i + chunk].to(device)
        ef_gpu   = eval_features.to(device)
        sims     = gf_chunk @ ef_gpu.T           # [B, E]
        nn_sims  = sims.max(dim=-1).values.cpu()  # [B]
        all_nn_sims.append(nn_sims)
    all_nn_sims = torch.cat(all_nn_sims)

    real_nn_mean = all_nn_sims.mean().item()
    real_nn_p95  = all_nn_sims.quantile(0.95).item()
    real_nn_max  = all_nn_sims.max().item()
    dup_rate     = (all_nn_sims > delta_D).float().mean().item()

    return {
        "n_images":                   n,
        "seconds_per_image_mean":     float(sum(seconds_list) / max(len(seconds_list), 1)),
        "clip_text_score_mean":       float(sum(clip_text_scores) / len(clip_text_scores)) if clip_text_scores else None,
        "gen_vendi_score":            float(gen_vendi),
        "gen_pairwise_cosine_mean":   float(gen_pw_mean),
        "gen_pairwise_cosine_p95":    float(gen_pw_p95),
        "real_nn_cosine_mean":        float(real_nn_mean),
        "real_nn_cosine_p95":         float(real_nn_p95),
        "real_nn_cosine_max":         float(real_nn_max),
        "duplicate_rate_at_delta_D":  float(dup_rate),
        "delta_D":                    float(delta_D),
    }


def compute_nn_report(records, gen_feats, eval_features, eval_paths, mode, device, chunk=512):
    rows = []
    E = eval_features.shape[0]
    for i, (r, gf) in enumerate(zip(records, gen_feats)):
        gf_dev = gf.unsqueeze(0).to(device)
        ef_dev = eval_features.to(device)
        sims   = (gf_dev @ ef_dev.T).squeeze(0)  # [E]
        best_i = sims.argmax().item()
        best_s = sims[best_i].item()
        rows.append({
            "generated_image":    r["image_path"],
            "nearest_real_path":  eval_paths[best_i] if best_i < len(eval_paths) else "",
            "nearest_real_cosine": round(best_s, 5),
            "mode":               mode,
            "prompt":             r.get("prompt", ""),
            "seed":               r.get("seed", 0),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_memory_path", required=True)
    parser.add_argument("--runs_dir",         required=True)
    parser.add_argument("--out_csv",          required=True)
    parser.add_argument("--out_json",         required=True)
    parser.add_argument("--batch_size",       type=int, default=64)
    parser.add_argument("--device",           default="cuda")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_csv  = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print("Loading real memory ...")
    mem_data      = torch.load(args.real_memory_path, map_location="cpu", weights_only=False)
    eval_features = mem_data["eval_features"].float()
    eval_paths    = mem_data.get("eval_paths", [])
    delta_D       = float(mem_data.get("delta_D", 0.85))
    eval_features = eval_features / (eval_features.norm(dim=-1, keepdim=True) + 1e-8)
    print(f"  eval_features={eval_features.shape}, delta_D={delta_D:.4f}")

    print("Loading CLIP ...")
    clip_model = load_clip(args.device)
    clip_model.eval()

    # discover modes
    mode_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
    if not mode_dirs:
        print("No mode directories found in", runs_dir)
        return

    all_metrics   = {}
    nn_report_rows = []

    for mode_dir in mode_dirs:
        mode = mode_dir.name
        if mode.startswith("."):
            continue
        print(f"\n--- mode: {mode} ---")
        records = scan_mode_images(mode_dir)
        if not records:
            print("  No images found, skipping.")
            continue

        metrics = compute_metrics_for_mode(
            records, clip_model, eval_features, delta_D, args.device, args.batch_size
        )
        metrics["mode"] = mode
        all_metrics[mode] = metrics

        # NN report
        image_paths = [r["image_path"] for r in records]
        gen_feats   = encode_images(image_paths, clip_model, args.device, args.batch_size)
        nn_rows     = compute_nn_report(records, gen_feats, eval_features, eval_paths, mode, args.device)
        nn_report_rows.extend(nn_rows)

        print(f"  real_nn_cosine_mean={metrics['real_nn_cosine_mean']:.4f}  "
              f"dup_rate={metrics['duplicate_rate_at_delta_D']:.4f}  "
              f"vendi={metrics['gen_vendi_score']:.3f}")

    # write CSV
    if all_metrics:
        fieldnames = [
            "mode", "n_images", "seconds_per_image_mean", "clip_text_score_mean",
            "gen_vendi_score", "gen_pairwise_cosine_mean", "gen_pairwise_cosine_p95",
            "real_nn_cosine_mean", "real_nn_cosine_p95", "real_nn_cosine_max",
            "duplicate_rate_at_delta_D", "delta_D",
        ]
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for m in all_metrics.values():
                writer.writerow(m)
        print(f"\nMetrics CSV: {out_csv}")

        with open(out_json, "w") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"Metrics JSON: {out_json}")

    # write NN report
    nn_path = runs_dir / "nearest_neighbors.jsonl"
    with open(nn_path, "w") as f:
        for row in nn_report_rows:
            f.write(json.dumps(row) + "\n")
    print(f"NN report: {nn_path}")


if __name__ == "__main__":
    main()
