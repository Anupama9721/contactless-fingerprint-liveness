"""
data_prep.py
------------
Part A: Data Preparation for the Liveness / PAD assignment.

Takes raw images from:
    data/live/*.jpg
    data/spoof/*.jpg

and produces a properly split, resized dataset:
    data/train/live/, data/train/spoof/
    data/val/live/,   data/val/spoof/
    data/test/live/,  data/test/spoof/

Split ratio: 70% train / 15% val / 15% test (stratified per class).
All images are resized to 224x224 before being written out, so the
training script can just point torchvision.datasets.ImageFolder at
data/train and data/val.

Usage:
    python data_prep.py --raw_dir data --out_dir data --seed 42
"""

import argparse
import shutil
from pathlib import Path

import cv2
from sklearn.model_selection import train_test_split

IMG_SIZE = (224, 224)
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(folder: Path):
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in VALID_EXT])


def split_class(files, seed):
    """70/15/15 split. train_test_split twice: first carve out 70% train,
    then split the remaining 30% evenly into val/test."""
    train, rest = train_test_split(files, train_size=0.70, random_state=seed)
    val, test = train_test_split(rest, train_size=0.50, random_state=seed)
    return train, val, test


def resize_and_save(src_path: Path, dst_path: Path):
    img = cv2.imread(str(src_path))
    if img is None:
        print(f"  [WARN] could not read {src_path}, skipping")
        return False
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), img)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data", help="Folder containing live/ and spoof/ subfolders")
    ap.add_argument("--out_dir", default="data", help="Where to write train/val/test splits")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    classes = {"live": raw_dir / "live", "spoof": raw_dir / "spoof"}
    for cls, folder in classes.items():
        if not folder.exists():
            raise FileNotFoundError(
                f"Expected folder {folder} — put your images there first "
                f"(see Assignment 3, Part A / Dataset Options)."
            )

    total_counts = {"train": 0, "val": 0, "test": 0}

    for cls, folder in classes.items():
        files = list_images(folder)
        if len(files) < 10:
            print(f"[WARN] only {len(files)} images found for class '{cls}' — "
                  f"assignment asks for a minimum of 30 per class.")

        train, val, test = split_class(files, args.seed)
        print(f"Class '{cls}': {len(files)} total -> "
              f"train={len(train)}, val={len(val)}, test={len(test)}")

        for split_name, split_files in [("train", train), ("val", val), ("test", test)]:
            for src in split_files:
                dst = out_dir / split_name / cls / src.name
                if resize_and_save(src, dst):
                    total_counts[split_name] += 1

    print("\nDone. Final counts per split:")
    for k, v in total_counts.items():
        print(f"  {k}: {v} images")
    print(f"\nDataset ready at: {out_dir}/train, {out_dir}/val, {out_dir}/test")


if __name__ == "__main__":
    main()
