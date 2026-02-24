from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
OTHERS_DIR = ROOT / "data" / "others"
COCO_PATH = OTHERS_DIR / "_annotations.coco.json"
LABELME_PATH = OTHERS_DIR / "pothole_kemayoran.json"
TRAIN_IMAGES_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "train" / "images"
TRAIN_LABELS_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT" / "train" / "labels"

# Final YOLO classes in this project:
# 0 = pothole, 1 = crack
COCO_TO_YOLO_CLASS = {
    "D40": 0,      # pothole
    "D00": 1,      # crack
    "D20": 1,      # crack
    "Repair": None # ignored (not pothole/crack)
}


def ensure_dirs() -> None:
    TRAIN_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_LABELS_DIR.mkdir(parents=True, exist_ok=True)


def coco_to_yolo_bbox(bbox: List[float], w: float, h: float) -> Tuple[float, float, float, float]:
    x, y, bw, bh = map(float, bbox)
    xc = (x + bw / 2.0) / w
    yc = (y + bh / 2.0) / h
    wn = bw / w
    hn = bh / h
    return xc, yc, wn, hn


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def convert_coco() -> Dict[str, int]:
    if not COCO_PATH.exists():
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

        dst_stem = f"others_{src_img.stem}"
        dst_img = TRAIN_IMAGES_DIR / f"{dst_stem}{src_img.suffix.lower()}"
        dst_lbl = TRAIN_LABELS_DIR / f"{dst_stem}.txt"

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


def polygon_to_bbox(points: List[List[float]]) -> Tuple[float, float, float, float]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return x_min, y_min, x_max - x_min, y_max - y_min


def convert_labelme() -> Dict[str, int]:
    if not LABELME_PATH.exists():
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

    dst_stem = f"others_{src_img.stem}_labelme"
    dst_img = TRAIN_IMAGES_DIR / f"{dst_stem}{src_img.suffix.lower()}"
    dst_lbl = TRAIN_LABELS_DIR / f"{dst_stem}.txt"

    shutil.copy2(src_img, dst_img)

    lines: List[str] = []
    boxes_written = 0
    boxes_ignored = 0

    for shape in doc.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        if label not in {"pothole", "crack"}:
            boxes_ignored += 1
            continue

        class_id = 0 if label == "pothole" else 1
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


def main() -> None:
    ensure_dirs()
    coco_stats = convert_coco()
    labelme_stats = convert_labelme()

    print("=" * 80)
    print("PREPARE OTHERS DATA FOR TRAINING - DONE")
    print("=" * 80)
    print("COCO import stats:")
    for k, v in coco_stats.items():
        print(f"  - {k}: {v}")
    print("LabelMe import stats:")
    for k, v in labelme_stats.items():
        print(f"  - {k}: {v}")
    print("Destination train images:", TRAIN_IMAGES_DIR)
    print("Destination train labels:", TRAIN_LABELS_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()
