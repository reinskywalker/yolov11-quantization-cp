"""
YOLOv11 Small - Retraining Script with Indonesian Data
=======================================================
This script:
1. Prepares data from COCO annotation (data/others/_annotations.coco.json)
2. Prepares data from LabelMe annotation (data/others/pothole_kemayoran.json)
3. Moves Indonesian images from test to train for batch visualization
4. Runs training with configurable parameters

Usage: python 35_train_small_others_25ep.py [--epochs N] [--batch N] [--lr0 F] [--run-name NAME]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from ultralytics import YOLO

# =============================================================================
# CONFIGURABLE PARAMETERS (can be overridden via CLI)
# =============================================================================
EPOCHS = 25
BATCH_SIZE = 16
LR0 = 0.001
LRF = 0.01
IMGSZ = 640
OPTIMIZER = "AdamW"
PATIENCE = 10
WORKERS = 4
DEVICE = 0
SEED = 42
RUN_NAME = "yolo11s_baseline_v2"

# Number of Indonesian images to move from test to train for batch visualization
INDO_IMAGES_TO_MOVE = 3
INDO_VAL_SAMPLES = 4

# =============================================================================
# PATHS
# =============================================================================
ROOT = Path(__file__).resolve().parents[1]
OTHERS_DIR = ROOT / "data" / "others"
COCO_PATH = OTHERS_DIR / "_annotations.coco.json"
LABELME_PATH = OTHERS_DIR / "pothole_kemayoran.json"

TRAIN_IMAGES_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "train" / "images"
TRAIN_LABELS_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "train" / "labels"
VAL_IMAGES_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "val" / "images"
VAL_LABELS_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "val" / "labels"
TEST_IMAGES_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "test" / "images"
TEST_LABELS_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "test" / "labels"

MODEL_PATH = ROOT / "artifacts" / "runs" / "yolo11s_baseline" / "weights" / "best.pt"
DATA_YAML = ROOT / "configs" / "dataset.yaml"
PROJECT_DIR = ROOT / "artifacts" / "runs"

# YOLO class mapping: 0 = pothole, 1 = crack
COCO_TO_YOLO_CLASS = {
    "D40": 0,      # pothole
    "D00": 1,      # crack
    "D20": 1,      # crack
    "pothole": 0,  # direct label
    "crack": 1,    # direct label
    "Repair": None # ignored
}


def ensure_dirs() -> None:
    TRAIN_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    VAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    VAL_LABELS_DIR.mkdir(parents=True, exist_ok=True)


def coco_to_yolo_bbox(bbox: List[float], w: float, h: float) -> Tuple[float, float, float, float]:
    x, y, bw, bh = map(float, bbox)
    xc = (x + bw / 2.0) / w
    yc = (y + bh / 2.0) / h
    wn = bw / w
    hn = bh / h
    return xc, yc, wn, hn


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def polygon_to_bbox(points: List[List[float]]) -> Tuple[float, float, float, float]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return x_min, y_min, x_max - x_min, y_max - y_min


def convert_coco() -> Dict[str, int]:
    """Convert COCO annotations from Roboflow to YOLO format."""
    if not COCO_PATH.exists():
        print(f"[COCO] File not found: {COCO_PATH}")
        return {"images_copied": 0, "labels_written": 0, "boxes_written": 0, "boxes_ignored": 0}

    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
    images = {img["id"]: img for img in coco.get("images", [])}

    ann_by_img: Dict[int, List[dict]] = {}
    for ann in coco.get("annotations", []):
        ann_by_img.setdefault(ann["image_id"], []).append(ann)

    images_copied = 0
    labels_written = 0
    boxes_written = 0
    boxes_ignored = 0

    for image_id, img in images.items():
        src_img = OTHERS_DIR / img["file_name"]
        if not src_img.exists():
            continue

        dst_stem = f"others_coco_{src_img.stem}"
        dst_img = TRAIN_IMAGES_DIR / f"{dst_stem}{src_img.suffix.lower()}"
        dst_lbl = TRAIN_LABELS_DIR / f"{dst_stem}.txt"

        # Skip if already exists
        if dst_img.exists():
            continue

        shutil.copy2(src_img, dst_img)
        images_copied += 1

        lines: List[str] = []
        width = float(img["width"])
        height = float(img["height"])

        for ann in ann_by_img.get(image_id, []):
            cat_name = categories.get(ann["category_id"], "")
            class_id = COCO_TO_YOLO_CLASS.get(cat_name, None)
            if class_id is None:
                boxes_ignored += 1
                continue

            xc, yc, wn, hn = coco_to_yolo_bbox(ann["bbox"], width, height)
            xc, yc, wn, hn = clamp01(xc), clamp01(yc), clamp01(wn), clamp01(hn)
            if wn <= 0 or hn <= 0:
                boxes_ignored += 1
                continue

            lines.append(f"{class_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            boxes_written += 1

        dst_lbl.write_text("\n".join(lines), encoding="utf-8")
        labels_written += 1

    return {
        "images_copied": images_copied,
        "labels_written": labels_written,
        "boxes_written": boxes_written,
        "boxes_ignored": boxes_ignored,
    }


def convert_labelme() -> Dict[str, int]:
    """Convert LabelMe annotation for Kemayoran image to YOLO format."""
    if not LABELME_PATH.exists():
        print(f"[LabelMe] File not found: {LABELME_PATH}")
        return {"images_copied": 0, "labels_written": 0, "boxes_written": 0, "boxes_ignored": 0}

    doc = json.loads(LABELME_PATH.read_text(encoding="utf-8"))
    image_name = doc.get("imagePath", "pothole_kemayoran.jpeg")
    width = float(doc.get("imageWidth", 0))
    height = float(doc.get("imageHeight", 0))

    if width <= 0 or height <= 0:
        src_img = OTHERS_DIR / image_name
        if src_img.exists():
            from PIL import Image
            with Image.open(src_img) as im:
                width, height = im.size
        else:
            raise RuntimeError("LabelMe width/height missing and image not found")

    src_img = OTHERS_DIR / image_name
    if not src_img.exists():
        src_img = OTHERS_DIR / "pothole_kemayoran.jpeg"
    if not src_img.exists():
        raise FileNotFoundError("pothole_kemayoran image not found in data/others")

    dst_stem = f"others_kemayoran_labelme"
    dst_img = TRAIN_IMAGES_DIR / f"{dst_stem}{src_img.suffix.lower()}"
    dst_lbl = TRAIN_LABELS_DIR / f"{dst_stem}.txt"

    # Skip if already exists
    if dst_img.exists():
        return {"images_copied": 0, "labels_written": 0, "boxes_written": 0, "boxes_ignored": 0}

    shutil.copy2(src_img, dst_img)

    lines: List[str] = []
    boxes_written = 0
    boxes_ignored = 0

    for shape in doc.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        class_id = COCO_TO_YOLO_CLASS.get(label, None)
        if class_id is None:
            boxes_ignored += 1
            continue

        points = shape.get("points", [])
        if not points:
            boxes_ignored += 1
            continue

        x, y, bw, bh = polygon_to_bbox(points)
        xc, yc, wn, hn = coco_to_yolo_bbox([x, y, bw, bh], width, height)
        xc, yc, wn, hn = clamp01(xc), clamp01(yc), clamp01(wn), clamp01(hn)
        if wn <= 0 or hn <= 0:
            boxes_ignored += 1
            continue

        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
        boxes_written += 1

    dst_lbl.write_text("\n".join(lines), encoding="utf-8")

    return {
        "images_copied": 1,
        "labels_written": 1,
        "boxes_written": boxes_written,
        "boxes_ignored": boxes_ignored,
    }


def move_indonesia_from_test(n: int = 3) -> Dict[str, int]:
    """
    Move N Indonesian images from test to train.
    This ensures Indonesian images appear in training batch visualizations.
    """
    # Find Indonesian images in test set (format: "Indonesia_ (N).jpg")
    indo_images = sorted(TEST_IMAGES_DIR.glob("Indonesia_*.jpg"))[:n]
    
    moved_images = 0
    moved_labels = 0

    for img_path in indo_images:
        # New name for train set
        dst_stem = f"indo_test_{img_path.stem}"
        dst_img = TRAIN_IMAGES_DIR / f"{dst_stem}{img_path.suffix.lower()}"
        lbl_name = f"{img_path.stem}.txt"
        src_lbl = TEST_LABELS_DIR / lbl_name
        dst_lbl = TRAIN_LABELS_DIR / f"{dst_stem}.txt"

        # Skip if already exists
        if dst_img.exists():
            continue

        # Copy image
        shutil.copy2(img_path, dst_img)
        moved_images += 1

        # Copy label if exists
        if src_lbl.exists():
            shutil.copy2(src_lbl, dst_lbl)
            moved_labels += 1
        else:
            # Create empty label file if no annotation
            dst_lbl.write_text("", encoding="utf-8")

    return {
        "images_copied": moved_images,
        "labels_copied": moved_labels,
        "source_images": [p.name for p in indo_images],
    }


def prepare_indo_val_samples(n: int = 4) -> Dict[str, int]:
    """
    Copy N Indonesian samples from test split into val split.
    These samples are prefixed with aa_indo_val_ so they appear early in val
    dataloader order and are included in val_batch visualization images.
    """
    candidates = sorted(TEST_IMAGES_DIR.glob("Indonesia_*.*"))
    candidates = [p for p in candidates if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]

    # Clean previous generated Indo val sample files
    removed = 0
    for old_img in VAL_IMAGES_DIR.glob("aa_indo_val_*.*"):
        if old_img.is_file():
            old_img.unlink(missing_ok=True)
            removed += 1
    for old_lbl in VAL_LABELS_DIR.glob("aa_indo_val_*.txt"):
        if old_lbl.is_file():
            old_lbl.unlink(missing_ok=True)

    copied_images = 0
    copied_labels = 0
    selected = candidates[:max(0, n)]

    for idx, img_path in enumerate(selected, start=1):
        dst_stem = f"aa_indo_val_{idx:02d}_{img_path.stem}"
        dst_img = VAL_IMAGES_DIR / f"{dst_stem}{img_path.suffix.lower()}"

        src_lbl = TEST_LABELS_DIR / f"{img_path.stem}.txt"
        dst_lbl = VAL_LABELS_DIR / f"{dst_stem}.txt"

        shutil.copy2(img_path, dst_img)
        copied_images += 1

        if src_lbl.exists():
            shutil.copy2(src_lbl, dst_lbl)
            copied_labels += 1
        else:
            dst_lbl.write_text("", encoding="utf-8")

    return {
        "images_copied": copied_images,
        "labels_copied": copied_labels,
        "removed_old": removed,
        "source_images": [p.name for p in selected],
    }


def prepare_data(indo_val_samples: int = INDO_VAL_SAMPLES) -> None:
    """Prepare all data for training."""
    print("=" * 80)
    print("STEP 1: DATA PREPARATION")
    print("=" * 80)
    
    ensure_dirs()
    
    print("\n[1/4] Converting COCO annotations (Roboflow data)...")
    coco_stats = convert_coco()
    print(f"      Images: {coco_stats['images_copied']}, Boxes: {coco_stats['boxes_written']}, Ignored: {coco_stats['boxes_ignored']}")
    
    print("\n[2/4] Converting LabelMe annotation (Kemayoran)...")
    labelme_stats = convert_labelme()
    print(f"      Images: {labelme_stats['images_copied']}, Boxes: {labelme_stats['boxes_written']}, Ignored: {labelme_stats['boxes_ignored']}")
    
    print(f"\n[3/4] Moving {INDO_IMAGES_TO_MOVE} Indonesian images from test to train...")
    indo_stats = move_indonesia_from_test(INDO_IMAGES_TO_MOVE)
    print(f"      Moved: {indo_stats['images_copied']} images, {indo_stats['labels_copied']} labels")
    if indo_stats['source_images']:
        print(f"      Source images: {indo_stats['source_images']}")

    print(f"\n[4/4] Preparing {indo_val_samples} Indonesian samples for val batch visualization...")
    val_stats = prepare_indo_val_samples(indo_val_samples)
    print(f"      Copied: {val_stats['images_copied']} images, {val_stats['labels_copied']} labels")
    print(f"      Removed old generated val samples: {val_stats['removed_old']}")
    if val_stats['source_images']:
        print(f"      Source images: {val_stats['source_images']}")
    
    print("\n" + "=" * 80)


def run_training(
    epochs: int = EPOCHS,
    batch: int = BATCH_SIZE,
    lr0: float = LR0,
    lrf: float = LRF,
    run_name: str = RUN_NAME,
    workers: int = WORKERS,
    fraction: float = 1.0,
) -> Path:
    """Run YOLO training with the specified parameters."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Data yaml not found: {DATA_YAML}")

    print("=" * 80)
    print("STEP 2: TRAINING")
    print("=" * 80)
    print(f"Model:     {MODEL_PATH}")
    print(f"Data:      {DATA_YAML}")
    print(f"Project:   {PROJECT_DIR}")
    print(f"Run name:  {run_name}")
    print("-" * 80)
    print(f"Epochs:    {epochs}")
    print(f"Batch:     {batch}")
    print(f"LR0:       {lr0}")
    print(f"LRF:       {lrf}")
    print(f"ImgSize:   {IMGSZ}")
    print(f"Optimizer: {OPTIMIZER}")
    print(f"Patience:  {PATIENCE}")
    print(f"Device:    {DEVICE}")
    print(f"Workers:   {workers}")
    print(f"Fraction:  {fraction}")
    print(f"Seed:      {SEED}")
    print("=" * 80)

    model = YOLO(str(MODEL_PATH))

    model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=IMGSZ,
        batch=batch,
        device=DEVICE,
        workers=workers,
        optimizer=OPTIMIZER,
        lr0=lr0,
        lrf=lrf,
        fraction=fraction,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,
        patience=PATIENCE,
        seed=SEED,
        deterministic=True,
    )

    best_weights = PROJECT_DIR / run_name / "weights" / "best.pt"
    
    print("=" * 80)
    print("TRAINING FINISHED")
    print(f"Best weights: {best_weights}")
    print("=" * 80)
    
    return best_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO11-Small Retraining with Indonesian Data")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"Number of epochs (default: {EPOCHS})")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE, help=f"Batch size (default: {BATCH_SIZE})")
    parser.add_argument("--lr0", type=float, default=LR0, help=f"Initial learning rate (default: {LR0})")
    parser.add_argument("--lrf", type=float, default=LRF, help=f"Final learning rate ratio (default: {LRF})")
    parser.add_argument("--run-name", type=str, default=RUN_NAME, help=f"Run name (default: {RUN_NAME})")
    parser.add_argument("--workers", type=int, default=WORKERS, help=f"Dataloader workers (default: {WORKERS})")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction for faster/debug training (default: 1.0)")
    parser.add_argument("--indo-val-samples", type=int, default=INDO_VAL_SAMPLES, help=f"Number of Indonesian val samples for val_batch visualization (default: {INDO_VAL_SAMPLES})")
    parser.add_argument("--skip-data-prep", action="store_true", help="Skip data preparation step")
    args = parser.parse_args()

    # Step 1: Data preparation
    if not args.skip_data_prep:
        prepare_data(indo_val_samples=args.indo_val_samples)
    else:
        print("Skipping data preparation (--skip-data-prep)")

    # Step 2: Training
    run_training(
        epochs=args.epochs,
        batch=args.batch,
        lr0=args.lr0,
        lrf=args.lrf,
        run_name=args.run_name,
        workers=args.workers,
        fraction=args.fraction,
    )


if __name__ == "__main__":
    main()
