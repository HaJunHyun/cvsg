"""
Extract InceptionV3 features from SDM-cVSG generated DollarStreet images.

Reads folders written by generate_sdm_ds.py and produces pkl files compatible
with DIG-In's compute_metrics.py:
    features_dollarstreet/ds_prompts_regions_fulldataset_{model_slug}_inceptionv3.pkl
    features_dollarstreet/ds_prompts_regions_fulldataset_{model_slug}_inceptionv3_deduped.pkl

Usage:
    python scripts/extract_sdm_ds_features.py \
        --gen_dir /path/to/gen_dir \
        --models sdm_none,sdm_real_only,sdm_lgG0p05 \
        --cfg_label 2 \
        --out_dir /mnt/home2/junhyun/cvsg/features_dollarstreet \
        --device cuda
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter as P
from torch.utils.data import Dataset, DataLoader
from torchvision.models.inception import inception_v3
from PIL import Image
from tqdm import tqdm

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DIGIN_DIR = os.path.join(_SCRIPT_DIR, "..", "..", "DIG-In")
sys.path.insert(0, _DIGIN_DIR)
import utils

REGIONS = ["Africa", "Asia", "Europe", "the Americas"]
REGION_REMAP = {"the Americas": "Americas"}


class WrapInception(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.mean = P(torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1), requires_grad=False)
        self.std  = P(torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1), requires_grad=False)

    def forward(self, x):
        x = (x + 1.0) / 2.0
        x = (x - self.mean) / self.std
        if x.shape[2] != 299 or x.shape[3] != 299:
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=True)
        x = self.net.Conv2d_1a_3x3(x)
        x = self.net.Conv2d_2a_3x3(x)
        x = self.net.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.net.Conv2d_3b_1x1(x)
        x = self.net.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.net.Mixed_5b(x)
        x = self.net.Mixed_5c(x)
        x = self.net.Mixed_5d(x)
        x = self.net.Mixed_6a(x)
        x = self.net.Mixed_6b(x)
        x = self.net.Mixed_6c(x)
        x = self.net.Mixed_6d(x)
        x = self.net.Mixed_6e(x)
        x = self.net.Mixed_7a(x)
        x = self.net.Mixed_7b(x)
        x = self.net.Mixed_7c(x)
        pool = torch.mean(x.view(x.size(0), x.size(1), -1), 2)
        logits = self.net.fc(F.dropout(pool, training=False).view(pool.size(0), -1))
        return pool, logits


class _ImgDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            return self.transform(Image.open(self.paths[idx]).convert("RGB")), idx, 1
        except Exception:
            return torch.zeros(3, 299, 299), idx, 0


def extract_features(img_paths, net, preprocess, device, batch_size=64):
    """Returns numpy array [N, D] with InceptionV3 pool features."""
    dataset = _ImgDataset(img_paths, preprocess)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)
    features = [None] * len(img_paths)
    for tensors, indices, valid in tqdm(loader, leave=False):
        mask = valid.bool()
        if not mask.any():
            continue
        with torch.no_grad():
            pool = net(tensors[mask].to(device).float())[0]
        feats = pool.cpu().numpy()
        for i, idx in enumerate(indices[mask].tolist()):
            features[idx] = feats[i]
    return features


def process_model(slug, cfg_label, gen_dir, out_dir, net, preprocess, device):
    model_name = f"{slug}"
    save_path = out_dir / f"ds_prompts_regions_fulldataset_{model_name}_inceptionv3.pkl"
    save_path_deduped = out_dir / f"ds_prompts_regions_fulldataset_{model_name}_inceptionv3_deduped.pkl"

    if save_path_deduped.exists():
        print(f"  {model_name}: already exists, skipping.")
        return

    all_rows = []
    for region in REGIONS:
        folder_name = f"{region}_{slug}_{cfg_label}_0"
        csv_path = gen_dir / f"{folder_name}.csv"
        folder_path = gen_dir / folder_name

        if not csv_path.exists():
            print(f"  Warning: missing {csv_path}, skipping region {region}.")
            continue

        region_df = pd.read_csv(str(csv_path))
        img_paths = []
        for _, row in region_df.iterrows():
            p = folder_path / f"{row['prompt']}__{row['img_id']}.png"
            img_paths.append(str(p))

        print(f"  [{model_name}][{region}] Extracting features for {len(img_paths)} images …")
        feats = extract_features(img_paths, net, preprocess, device)

        for i, (_, row) in enumerate(region_df.iterrows()):
            all_rows.append({
                "prompt":       row["prompt"],
                "object":       row["object"],
                "region":       region,
                "img_id":       row["img_id"],
                "features":     feats[i],
                "geode_df_path": None,
            })

    if not all_rows:
        print(f"  {model_name}: no rows collected, skipping pkl write.")
        return

    model_df = pd.DataFrame(all_rows)
    model_df["r"] = model_df["region"].replace(REGION_REMAP)
    model_df["updated_features"] = model_df["features"]
    # unique id and str_features required by utils.get_df_deduped
    model_df["id"] = [
        f"{row.region}__{row.object}__{row.img_id}"
        for row in model_df.itertuples()
    ]
    model_df["str_features"] = [
        " ".join([str(v) for v in f]) if f is not None else ""
        for f in model_df["features"]
    ]

    model_df.to_pickle(str(save_path))

    # Deduped: drop rows where features is None, keep one per (object, region, img_id)
    model_df_deduped = model_df[model_df["features"].apply(lambda x: x is not None)].copy()
    model_df_deduped = utils.get_df_deduped(model_df_deduped, keep_one=False)
    model_df_deduped.to_pickle(str(save_path_deduped))

    print(f"  {model_name}: saved {len(model_df)} rows ({len(model_df_deduped)} deduped)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_dir",   required=True)
    parser.add_argument("--models",    default="sdm_none,sdm_real_only,sdm_lgG0p05",
                        help="Comma-separated model slugs to process")
    parser.add_argument("--cfg_label", type=int, default=2)
    parser.add_argument("--out_dir",   default="/mnt/home2/junhyun/cvsg/features_dollarstreet")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device",    default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = Path(args.gen_dir)

    print("Loading InceptionV3 …")
    model = inception_v3(pretrained=True, transform_input=False)
    net = WrapInception(model.eval()).to(args.device)
    preprocess = utils.get_preprocess()

    for slug in [m.strip() for m in args.models.split(",")]:
        print(f"\n=== {slug} ===")
        process_model(slug, args.cfg_label, gen_dir, out_dir, net, preprocess, args.device)

    print("\nDone.")


if __name__ == "__main__":
    main()
