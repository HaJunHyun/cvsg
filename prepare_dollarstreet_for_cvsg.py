import argparse
import os
import pickle
import re
from pathlib import Path

import pandas as pd
import yaml


REGIONS = ["Europe", "Africa", "the Americas", "Asia"]

REGION_MAP = {
    "eu": "Europe",
    "europe": "Europe",
    "af": "Africa",
    "africa": "Africa",
    "am": "the Americas",
    "america": "the Americas",
    "americas": "the Americas",
    "the americas": "the Americas",
    "as": "Asia",
    "asia": "Asia",
}


def norm_key(x: object) -> str:
    x = "" if pd.isna(x) else str(x)
    x = x.lower().strip()
    x = x.replace("&", " and ")
    x = re.sub(r"[/_\\\-]+", " ", x)
    x = re.sub(r"[^a-z0-9]+", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def find_col(df: pd.DataFrame, candidates: list[str], required_name: str) -> str:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]

    # fuzzy fallback
    for c in df.columns:
        nc = norm_key(c)
        for cand in candidates:
            if norm_key(cand) == nc:
                return c

    raise ValueError(
        f"Could not find {required_name} column. "
        f"Tried {candidates}. Available columns: {list(df.columns)}"
    )


def to_region(x: object) -> str | None:
    key = norm_key(x)
    return REGION_MAP.get(key)


def rel_path(path_value: object, ds_root: Path) -> str:
    p = str(path_value).replace("\\", "/").strip()

    # If CSV stores a URL, keep only the final filename and search under assets.
    if p.startswith("http://") or p.startswith("https://"):
        p = p.rstrip("/").split("/")[-1]

    if "assets/" in p:
        p = p[p.index("assets/"):]

    candidates = [
        ds_root / p,
        ds_root / "assets" / p,
        ds_root / "assets" / Path(p).name,
    ]

    for cand in candidates:
        if cand.exists():
            try:
                return str(cand.relative_to(ds_root)).replace("\\", "/")
            except ValueError:
                return str(cand).replace("\\", "/")

    # Return best guess; the validator below will report missing examples.
    return p


def load_and_standardize(
    csv_path: Path,
    ds_root: Path,
    cvsg_object_map: dict[str, str],
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"\nLoaded {csv_path}")
    print("Columns:", list(df.columns))

    topic_col = find_col(
        df,
        ["object_reformatted", "object", "topic", "topics", "topic_name", "class_name", "label"],
        "topic/object",
    )
    region_col = find_col(
        df,
        ["region", "region.id", "region_id", "region_name"],
        "region",
    )
    path_col = find_col(
        df,
        ["file_path", "filepath", "image_path", "imageRelPath", "image_rel_path", "path", "filename", "image"],
        "image path",
    )

    out = df.copy()
    out["_raw_topic"] = out[topic_col]
    out["_raw_region"] = out[region_col]
    out["object_reformatted"] = out[topic_col].map(lambda x: cvsg_object_map.get(norm_key(x)))
    out["region_cvsg"] = out[region_col].map(to_region)
    out["file_path"] = out[path_col].map(lambda x: rel_path(x, ds_root))

    before = len(out)
    out = out.dropna(subset=["object_reformatted", "region_cvsg", "file_path"]).copy()
    print(f"Kept {len(out)}/{before} rows after object/region/path matching.")

    missing = []
    for fp in out["file_path"].head(1000):
        if not (ds_root / fp).exists():
            missing.append(fp)
            if len(missing) >= 10:
                break
    if missing:
        raise FileNotFoundError(
            "Some image paths do not resolve under DOLLARSTREET_ROOT. "
            f"Examples: {missing}"
        )

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds_root", required=True)
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--eval_csv", required=True)
    ap.add_argument("--config", default="config_dstreet.yaml")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--exclude_bed_kids", action="store_true", default=True)
    args = ap.parse_args()

    ds_root = Path(args.ds_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    config_objects = list(cfg["objects"])
    cvsg_object_map = {norm_key(o): o for o in config_objects}

    train = load_and_standardize(Path(args.train_csv), ds_root, cvsg_object_map)
    eval_df = load_and_standardize(Path(args.eval_csv), ds_root, cvsg_object_map)

    available = []
    skipped = []

    for obj in config_objects:
        if args.exclude_bed_kids and norm_key(obj) == "bed kids":
            skipped.append((obj, "excluded bed kids"))
            continue

        n_train = (train["object_reformatted"] == obj).sum()
        n_eval = (eval_df["object_reformatted"] == obj).sum()

        if n_train < 4:
            skipped.append((obj, f"only {n_train} train images; need at least 4"))
            continue
        if n_eval == 0:
            skipped.append((obj, "no eval images"))
            continue

        available.append(obj)

    print(f"\nAvailable objects: {len(available)}")
    print(f"Skipped objects: {len(skipped)}")
    if skipped[:20]:
        print("Skipped examples:")
        for obj, reason in skipped[:20]:
            print(f"  - {obj}: {reason}")

    # c-VSG generate.py expects exactly 4 real exemplar images per object.
    train_rows = []
    for obj in available:
        sub = train[train["object_reformatted"] == obj]
        sampled = sub.sample(n=4, random_state=args.seed, replace=False)
        train_rows.append(sampled[["object_reformatted", "file_path"]])

    dollar_street_train = pd.concat(train_rows, ignore_index=True)
    dollar_street_train.to_pickle(out_dir / "dollar_street_train.pkl")

    # populate_csv.py expects keys like f"{object}_{region}".
    counts = {}
    for obj in available:
        for region in REGIONS:
            counts[f"{obj}_{region}"] = int(
                ((eval_df["object_reformatted"] == obj) & (eval_df["region_cvsg"] == region)).sum()
            )

    with open(out_dir / "dollarstreet_counts_per_obj_region.pkl", "wb") as f:
        pickle.dump(counts, f)

    # Auto config: keep the repo defaults, but restrict to valid objects.
    cfg["objects"] = available
    cfg["list_regions"] = REGIONS
    cfg["count_per_obj"] = None

    with open(out_dir / "config_dstreet.auto.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Real eval CSV for DIG-In feature extraction.
    real = eval_df[eval_df["object_reformatted"].isin(available)].copy()
    id_map = {"Europe": "eu", "Africa": "af", "the Americas": "am", "Asia": "as"}
    real["img_id"] = range(len(real))
    real["object"] = real["object_reformatted"]
    real["region"] = real["region_cvsg"]
    real["region.id"] = real["region_cvsg"].map(id_map)
    real["topics"] = real["_raw_topic"]
    real["prompt"] = real["object"] + " in " + real["region"]
    real["geode_df_filename"] = real["file_path"]

    cols = [
        "prompt",
        "img_id",
        "object",
        "region",
        "region.id",
        "topics",
        "file_path",
        "geode_df_filename",
    ]
    real[cols].to_csv(out_dir / "dollarstreet_real_for_features.csv", index=False)

    print("\nWrote:")
    print(out_dir / "dollar_street_train.pkl")
    print(out_dir / "dollarstreet_counts_per_obj_region.pkl")
    print(out_dir / "config_dstreet.auto.yaml")
    print(out_dir / "dollarstreet_real_for_features.csv")

    total_per_condition = sum(counts.values())
    print(f"\nImages per generated condition: {total_per_condition}")
    print("Total images with current config:",
          total_per_condition * len(cfg["list_cfgs"]) * len(cfg["list_vscore_scales"]) * len(cfg["list_starting_seed"]))


if __name__ == "__main__":
    main()
