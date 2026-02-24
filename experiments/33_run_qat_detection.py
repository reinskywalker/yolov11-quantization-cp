from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

from ultralytics import YOLO

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_images(target: Path) -> List[Path]:
    if not target.exists():
        raise FileNotFoundError(f"Target not found: {target}")

    if target.is_file():
        if target.suffix.lower() not in VALID_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {target.suffix}")
        return [target]

    images = [p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    if not images:
        raise FileNotFoundError(f"No supported image found in folder: {target}")
    return sorted(images)


def format_table(rows: List[List[str]], headers: List[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, col in enumerate(row):
            widths[idx] = max(widths[idx], len(col))

    def line(cols: List[str]) -> str:
        return "| " + " | ".join(col.ljust(widths[idx]) for idx, col in enumerate(cols)) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    out = [line(headers), sep]
    out.extend(line(r) for r in rows)
    return "\n".join(out)


def apply_crack_pothole_swap(model: YOLO) -> None:
    names = model.names
    if isinstance(names, dict):
        swapped = {}
        for idx, name in names.items():
            if name == "crack":
                swapped[idx] = "pothole"
            elif name == "pothole":
                swapped[idx] = "crack"
            else:
                swapped[idx] = name
        model.model.names = swapped
    elif isinstance(names, list):
        swapped_list = []
        for name in names:
            if name == "crack":
                swapped_list.append("pothole")
            elif name == "pothole":
                swapped_list.append("crack")
            else:
                swapped_list.append(name)
        model.model.names = swapped_list


def run_detection(
    model: YOLO,
    image_paths: List[Path],
    conf: float,
    iou: float,
    max_det: int,
    save_predictions: bool,
    save_project: Path,
    save_name: str,
) -> Dict[str, object]:
    total_detections = 0
    total_inference_ms = 0.0
    class_counts: Dict[str, int] = {}

    for image_path in image_paths:
        start = time.perf_counter()
        results = model.predict(
            source=str(image_path),
            conf=conf,
            iou=iou,
            max_det=max_det,
            save=save_predictions,
            project=str(save_project),
            name=save_name,
            exist_ok=True,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        result = results[0]
        boxes = result.boxes
        detections = 0 if boxes is None else len(boxes)

        total_detections += detections
        total_inference_ms += elapsed_ms

        if boxes is not None and len(boxes) > 0:
            for class_id in boxes.cls.tolist():
                class_name = model.names.get(int(class_id), str(int(class_id)))
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

    total_images = len(image_paths)
    return {
        "images": total_images,
        "total_detections": total_detections,
        "avg_detections": total_detections / total_images if total_images else 0.0,
        "avg_inference_ms": total_inference_ms / total_images if total_images else 0.0,
        "class_counts": class_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run QAT detection on file/folder and show baseline vs QAT comparison table."
    )
    parser.add_argument("target", help="Path to an image file or folder of images")
    parser.add_argument("--conf", type=float, default=0.02, help="Confidence threshold (default: 0.02)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--max-det", type=int, default=80, help="Maximum detections per image (default: 80)")
    parser.add_argument(
        "--no-swap-labels",
        action="store_true",
        help="Disable crack↔pothole label swap (swap is enabled by default)",
    )
    parser.add_argument(
        "--project",
        default="artifacts/predictions/qat_scan",
        help="Output project folder for saved QAT predictions",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    target_path = (root / args.target).resolve() if not Path(args.target).is_absolute() else Path(args.target)
    image_paths = resolve_images(target_path)

    baseline_path = root / "artifacts" / "runs" / "yolo11s_baseline" / "weights" / "best.pt"
    qat_path = root / "artifacts" / "runs" / "yolo11s_qat" / "weights" / "best.pt"

    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline model not found: {baseline_path}")
    if not qat_path.exists():
        raise FileNotFoundError(f"QAT model not found: {qat_path}")

    print("=" * 80)
    print("QAT DETECTION SCAN")
    print("=" * 80)
    print(f"Target: {target_path}")
    print(f"Images found: {len(image_paths)}")
    print(f"Confidence: {args.conf}")
    print(f"IoU: {args.iou}")
    print(f"MaxDet: {args.max_det}")

    baseline_model = YOLO(str(baseline_path))
    qat_model = YOLO(str(qat_path))

    if not args.no_swap_labels:
        apply_crack_pothole_swap(baseline_model)
        apply_crack_pothole_swap(qat_model)
        print("Label mapping: swapped crack↔pothole")

    save_project = (root / args.project).resolve()

    baseline_stats = run_detection(
        model=baseline_model,
        image_paths=image_paths,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        save_predictions=False,
        save_project=save_project,
        save_name="baseline_unused",
    )

    qat_stats = run_detection(
        model=qat_model,
        image_paths=image_paths,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        save_predictions=True,
        save_project=save_project,
        save_name="qat",
    )

    pothole_key = "pothole"
    crack_key = "crack"

    rows = [
        [
            "Small Baseline",
            str(baseline_stats["images"]),
            str(baseline_stats["total_detections"]),
            f"{baseline_stats['avg_detections']:.2f}",
            str(baseline_stats["class_counts"].get(pothole_key, 0)),
            str(baseline_stats["class_counts"].get(crack_key, 0)),
            f"{baseline_stats['avg_inference_ms']:.2f}",
        ],
        [
            "Small + QAT",
            str(qat_stats["images"]),
            str(qat_stats["total_detections"]),
            f"{qat_stats['avg_detections']:.2f}",
            str(qat_stats["class_counts"].get(pothole_key, 0)),
            str(qat_stats["class_counts"].get(crack_key, 0)),
            f"{qat_stats['avg_inference_ms']:.2f}",
        ],
    ]

    headers = ["Model", "Images", "TotalDet", "AvgDet/Image", "Pothole", "Crack", "AvgInf(ms)"]

    print("\nCOMPARISON TABLE")
    print(format_table(rows, headers))

    print("\nQAT class counts (all classes):")
    if qat_stats["class_counts"]:
        for class_name, count in sorted(qat_stats["class_counts"].items(), key=lambda kv: kv[1], reverse=True):
            print(f"  - {class_name}: {count}")
    else:
        print("  - No detections")

    print(f"\nSaved QAT predictions: {save_project / 'qat'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
