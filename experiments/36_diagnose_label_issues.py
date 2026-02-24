"""
Diagnose label/detection issues between baseline and QAT models.
"""
from pathlib import Path
import json
from ultralytics import YOLO
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT"
ARTIFACTS_DIR = ROOT / "artifacts" / "runs"

def analyze_label_files():
    """Check class distribution in the training labels."""
    print("\n" + "="*60)
    print("1. LABEL FILE ANALYSIS")
    print("="*60)
    
    for split in ["train", "val", "test"]:
        label_dir = DATASET_DIR / split / "labels"
        if not label_dir.exists():
            print(f"  {split}: folder not found")
            continue
        
        class_counts = Counter()
        total_boxes = 0
        
        for txt in label_dir.glob("*.txt"):
            with open(txt) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        class_counts[cls_id] += 1
                        total_boxes += 1
        
        print(f"\n  {split.upper()} split ({total_boxes} boxes total):")
        for cls_id in sorted(class_counts.keys()):
            pct = class_counts[cls_id] / total_boxes * 100 if total_boxes > 0 else 0
            print(f"    Class {cls_id}: {class_counts[cls_id]:,} boxes ({pct:.1f}%)")


def check_model_class_names():
    """Load models and compare their class name mappings."""
    print("\n" + "="*60)
    print("2. MODEL CLASS NAME MAPPINGS")
    print("="*60)
    
    models_to_check = [
        ("yolo11s_baseline", ARTIFACTS_DIR / "yolo11s_baseline" / "weights" / "best.pt"),
        ("yolo11s_qat", ARTIFACTS_DIR / "yolo11s_qat" / "weights" / "best.pt"),
        ("small_qat_indonesia_retrained2", ARTIFACTS_DIR / "small_qat_indonesia_retrained2" / "weights" / "best.pt"),
    ]
    
    for name, path in models_to_check:
        if not path.exists():
            print(f"\n  {name}: model not found at {path}")
            continue
        
        model = YOLO(str(path))
        names = model.names
        print(f"\n  {name}:")
        if isinstance(names, dict):
            for idx, class_name in names.items():
                print(f"    {idx}: {class_name}")
        else:
            for idx, class_name in enumerate(names):
                print(f"    {idx}: {class_name}")


def compare_metrics():
    """Compare mAP and per-class precision between baseline and QAT."""
    print("\n" + "="*60)
    print("3. METRICS COMPARISON (from results.csv)")
    print("="*60)
    
    import csv
    
    runs_to_compare = [
        "yolo11s_baseline",
        "yolo11s_qat",
        "small_qat_indonesia_retrained2",
    ]
    
    for run_name in runs_to_compare:
        results_csv = ARTIFACTS_DIR / run_name / "results.csv"
        if not results_csv.exists():
            print(f"\n  {run_name}: results.csv not found")
            continue
        
        with open(results_csv) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        if not rows:
            print(f"\n  {run_name}: empty results")
            continue
        
        # Get last epoch
        last = rows[-1]
        print(f"\n  {run_name} (final epoch):")
        print(f"    mAP50:     {float(last.get('metrics/mAP50(B)', 0)):.4f}")
        print(f"    mAP50-95:  {float(last.get('metrics/mAP50-95(B)', 0)):.4f}")
        print(f"    Precision: {float(last.get('metrics/precision(B)', 0)):.4f}")
        print(f"    Recall:    {float(last.get('metrics/recall(B)', 0)):.4f}")


def run_validation_with_class_breakdown():
    """Run validation and get per-class metrics."""
    print("\n" + "="*60)
    print("4. PER-CLASS VALIDATION METRICS")
    print("="*60)
    
    dataset_yaml = ROOT / "configs" / "dataset.yaml"
    models_to_test = [
        ("yolo11s_baseline", ARTIFACTS_DIR / "yolo11s_baseline" / "weights" / "best.pt"),
        ("yolo11s_qat", ARTIFACTS_DIR / "yolo11s_qat" / "weights" / "best.pt"),
    ]
    
    for name, path in models_to_test:
        if not path.exists():
            print(f"\n  {name}: model not found")
            continue
        
        print(f"\n  Validating {name}...")
        model = YOLO(str(path))
        results = model.val(data=str(dataset_yaml), split='val', verbose=False)
        
        print(f"\n  {name} per-class metrics:")
        # Get class names from model
        class_names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
        
        # Box metrics per class
        if hasattr(results, 'box') and hasattr(results.box, 'ap50'):
            ap50_per_class = results.box.ap50  # shape: (num_classes,)
            print(f"    {'Class':<12} {'AP50':>8} {'Precision':>10} {'Recall':>8}")
            print(f"    {'-'*12} {'-'*8} {'-'*10} {'-'*8}")
            
            for idx, cls_name in class_names.items():
                ap50 = ap50_per_class[idx] if idx < len(ap50_per_class) else 0
                print(f"    {cls_name:<12} {ap50:>8.4f}")
            
            print(f"\n    mAP50 (all): {results.box.map50:.4f}")
            print(f"    mAP50-95 (all): {results.box.map:.4f}")


def sample_detection_comparison():
    """Run detection on a sample image with both models to compare."""
    print("\n" + "="*60)
    print("5. SAMPLE DETECTION COMPARISON")
    print("="*60)
    
    # Find a test image with labels
    test_images = list((DATASET_DIR / "test" / "images").glob("Indonesia_*"))[:3]
    
    if not test_images:
        print("  No Indonesia test images found")
        return
    
    models = [
        ("baseline", ARTIFACTS_DIR / "yolo11s_baseline" / "weights" / "best.pt"),
        ("qat", ARTIFACTS_DIR / "yolo11s_qat" / "weights" / "best.pt"),
    ]
    
    for img_path in test_images:
        print(f"\n  Image: {img_path.name}")
        
        # Check ground truth label
        label_path = DATASET_DIR / "test" / "labels" / (img_path.stem + ".txt")
        if label_path.exists():
            with open(label_path) as f:
                gt_classes = [int(line.split()[0]) for line in f if line.strip()]
            gt_names = ["pothole" if c == 0 else "crack" for c in gt_classes]
            print(f"    Ground Truth: {gt_names if gt_names else 'none'}")
        else:
            print(f"    Ground Truth: label file not found")
        
        for model_name, model_path in models:
            if not model_path.exists():
                continue
            
            model = YOLO(str(model_path))
            results = model.predict(str(img_path), conf=0.1, verbose=False)
            result = results[0]
            
            if result.boxes is not None and len(result.boxes) > 0:
                detections = []
                for box in result.boxes:
                    cls_id = int(box.cls)
                    conf = float(box.conf)
                    cls_name = model.names[cls_id]
                    detections.append(f"{cls_name}@{conf:.2f}")
                print(f"    {model_name}: {detections}")
            else:
                print(f"    {model_name}: no detections")


def main():
    print("\n" + "="*60)
    print("  LABEL ISSUE DIAGNOSTIC REPORT")
    print("="*60)
    
    analyze_label_files()
    check_model_class_names()
    compare_metrics()
    
    print("\n" + "="*60)
    print("Running model validations (this may take a moment)...")
    print("="*60)
    
    run_validation_with_class_breakdown()
    sample_detection_comparison()
    
    print("\n" + "="*60)
    print("DIAGNOSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
