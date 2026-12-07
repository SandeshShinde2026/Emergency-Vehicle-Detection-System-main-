"""
prepare_merged_dataset.py
─────────────────────────
Builds a balanced 8-class YOLO dataset at datasets/merged_emergency_vehicles/
by combining:
  - Existing Roboflow emergency vehicle splits (ambulance_off, ambulance_on,
    firetruck_off, firetruck_on)
  - Real normal-vehicle samples from COCO val2017 (car, truck, bus, motorcycle)
    so the trained YOLO model learns to reject normal cars/trucks on its own.

Usage:
    python prepare_merged_dataset.py
"""

from __future__ import annotations

import os
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from ultralytics.utils import ASSETS_URL

BASE_DIR = Path(__file__).resolve().parent
ROBOFLOW_DIR = (
    BASE_DIR
    / "datasets"
    / "emergency_vehicles"
    / "Emergency Vehicles Detection.v2i.yolov8"
)
OUT_DIR = BASE_DIR / "datasets" / "merged_emergency_vehicles"
TMP_DIR = BASE_DIR / "datasets" / "_coco_tmp"

# COCO class ID -> merged 8-class ID
# 0: ambulance_off, 1: ambulance_on, 2: firetruck_off, 3: firetruck_on,
# 4: car, 5: truck, 6: bus, 7: motorcycle
COCO_TO_MERGED: Dict[int, int] = {
    2: 4,  # car
    7: 5,  # truck
    5: 6,  # bus
    3: 7,  # motorcycle
}

MERGED_NAMES: List[str] = [
    "ambulance_off",
    "ambulance_on",
    "firetruck_off",
    "firetruck_on",
    "car",
    "truck",
    "bus",
    "motorcycle",
]

# Target image budget from COCO val2017 (total ~550 images across splits)
TARGET_COCO_IMAGES = 550
SEED = 42


def copy_roboflow_splits() -> Dict[str, int]:
    """Copy existing Roboflow emergency dataset splits into OUT_DIR."""
    if not ROBOFLOW_DIR.is_dir():
        raise FileNotFoundError(f"Roboflow dataset not found at {ROBOFLOW_DIR}")

    counts: Dict[str, int] = {}
    for split in ("train", "valid", "test"):
        src_img_dir = ROBOFLOW_DIR / split / "images"
        src_lbl_dir = ROBOFLOW_DIR / split / "labels"
        dst_img_dir = OUT_DIR / split / "images"
        dst_lbl_dir = OUT_DIR / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        n = 0
        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            shutil.copy2(img_path, dst_img_dir / img_path.name)
            shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
            n += 1
        counts[split] = n
    return counts


def ensure_coco_val_labels() -> Path:
    """Download and extract Ultralytics coco2017labels.zip if not present."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    val_lbl_dir = TMP_DIR / "coco" / "labels" / "val2017"
    if val_lbl_dir.is_dir() and any(val_lbl_dir.iterdir()):
        print(f"[prepare] Using cached COCO labels at {val_lbl_dir}")
        return val_lbl_dir

    zip_path = TMP_DIR / "coco2017labels.zip"
    if not zip_path.exists():
        url = f"{ASSETS_URL}/coco2017labels.zip"
        print(f"[prepare] Downloading {url} …")
        urllib.request.urlretrieve(url, zip_path)

    print(f"[prepare] Extracting {zip_path} …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        val_members = [
            m for m in zf.namelist()
            if m.startswith("coco/labels/val2017/") and m.endswith(".txt")
        ]
        zf.extractall(TMP_DIR, members=val_members)

    if not val_lbl_dir.is_dir():
        raise RuntimeError(f"Expected {val_lbl_dir} after extraction")
    return val_lbl_dir


def select_coco_vehicle_labels(
    val_lbl_dir: Path, max_images: int = TARGET_COCO_IMAGES
) -> List[Tuple[str, List[str]]]:
    """
    Scan COCO val2017 labels and collect a balanced sample of images
    containing car/truck/bus/motorcycle annotations (excluding giant crowds
    or images with tiny boxes only).
    """
    by_primary_cls: Dict[int, List[Tuple[str, List[str]]]] = {c: [] for c in COCO_TO_MERGED}

    for lbl_file in sorted(val_lbl_dir.glob("*.txt")):
        lines = lbl_file.read_text().strip().splitlines()
        remapped: List[str] = []
        present_coco_cls: List[int] = []
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            if cls_id not in COCO_TO_MERGED:
                continue
            _, xc, yc, bw, bh = parts
            # Skip tiny background slivers (<2% width/height)
            if float(bw) < 0.03 or float(bh) < 0.03:
                continue
            new_cls = COCO_TO_MERGED[cls_id]
            remapped.append(f"{new_cls} {xc} {yc} {bw} {bh}")
            present_coco_cls.append(cls_id)

        if not remapped:
            continue

        # Prefer assigning to rarer vehicle classes first for balanced coverage
        for pref in (5, 7, 3, 2):  # bus, truck, motorcycle, car
            if pref in present_coco_cls:
                by_primary_cls[pref].append((lbl_file.stem, remapped))
                break

    rng = random.Random(SEED)
    for bucket in by_primary_cls.values():
        rng.shuffle(bucket)

    # Quotas: prioritize cars (sedans/SUVs/sports cars) plus truck/bus/motorcycle
    quotas = {
        2: int(max_images * 0.45),  # car
        7: int(max_images * 0.20),  # truck
        5: int(max_images * 0.20),  # bus
        3: int(max_images * 0.15),  # motorcycle
    }
    selected: List[Tuple[str, List[str]]] = []
    used_stems = set()
    for coco_cls, quota in quotas.items():
        for stem, lines in by_primary_cls[coco_cls][:quota]:
            if stem not in used_stems:
                used_stems.add(stem)
                selected.append((stem, lines))

    # Top up with remaining cars if needed
    if len(selected) < max_images:
        for stem, lines in by_primary_cls[2]:
            if stem not in used_stems:
                used_stems.add(stem)
                selected.append((stem, lines))
                if len(selected) >= max_images:
                    break

    rng.shuffle(selected)
    return selected


def _download_one(stem: str, dst_path: Path) -> bool:
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return True
    url = f"http://images.cocodataset.org/val2017/{stem}.jpg"
    try:
        urllib.request.urlretrieve(url, dst_path)
        return dst_path.exists() and dst_path.stat().st_size > 0
    except Exception:
        return False


def add_coco_splits(selected: List[Tuple[str, List[str]]]) -> Dict[str, int]:
    """Download selected COCO images in parallel into train/valid/test splits."""
    n_total = len(selected)
    n_train = int(n_total * 0.75)
    n_valid = int(n_total * 0.15)

    split_assignments: List[Tuple[str, str, List[str]]] = []
    for idx, (stem, lines) in enumerate(selected):
        if idx < n_train:
            split = "train"
        elif idx < n_train + n_valid:
            split = "valid"
        else:
            split = "test"
        split_assignments.append((split, stem, lines))

    counts = {"train": 0, "valid": 0, "test": 0}
    print(f"[prepare] Downloading {n_total} COCO val2017 vehicle images …")

    def worker(item: Tuple[str, str, List[str]]) -> Tuple[str, bool, str, List[str]]:
        split, stem, lines = item
        img_dst = OUT_DIR / split / "images" / f"coco_{stem}.jpg"
        ok = _download_one(stem, img_dst)
        return split, ok, stem, lines

    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(worker, item) for item in split_assignments]
        for fut in as_completed(futures):
            split, ok, stem, lines = fut.result()
            if ok:
                lbl_dst = OUT_DIR / split / "labels" / f"coco_{stem}.txt"
                lbl_dst.write_text("\n".join(lines) + "\n")
                counts[split] += 1

    return counts


def write_dataset_yaml() -> Path:
    yaml_path = BASE_DIR / "dataset.yaml"
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(MERGED_NAMES))
    yaml_path.write_text(
        f"path: {OUT_DIR}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"test: test/images\n\n"
        f"names:\n{names_block}\n"
    )
    return yaml_path


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    rf_counts = copy_roboflow_splits()
    print(f"[prepare] Copied Roboflow splits: {rf_counts}")

    val_lbl_dir = ensure_coco_val_labels()
    selected = select_coco_vehicle_labels(val_lbl_dir, max_images=TARGET_COCO_IMAGES)
    coco_counts = add_coco_splits(selected)
    print(f"[prepare] Added COCO normal-vehicle splits: {coco_counts}")

    yaml_path = write_dataset_yaml()
    print(f"[prepare] Wrote 8-class dataset config to {yaml_path}")

    # Clean temporary coco zip/labels to keep disk tidy
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    print("[prepare] Done!")


if __name__ == "__main__":
    main()
