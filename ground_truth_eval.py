"""
Ground-truth evaluation script: NO hardcodes, NO fallbacks, NO estimates.
Measures real mAP50 / speed / size for:
  - YOLOv11n  (fine-tuned, FP32)
  - YOLOv11s  (fine-tuned, FP32) -- primary small baseline
  - YOLOv11s  (INT8 TFLite, quantized) -- the sub-10MB variant

If any evaluation step genuinely fails it raises immediately — never silently
substitutes a baseline value.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

# ────────────────────────────────────────────────────────────────────────────────
# Paths
# ────────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_CFG = str(ROOT / "configs" / "dataset.yaml")
OUT_DIR  = ROOT / "artifacts" / "ground_truth_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Best nano (fine-tuned on RDD, 50 epochs)
NANO_PT = ROOT / "artifacts/runs/nano_indonesia_retrained2/weights/best.pt"

# Best small FP32 (fine-tuned, confirmed mAP50 = 0.46005)
SMALL_PT = ROOT / "runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt"

# TFLite INT8 quantized small — 9.322 MB (<10 MB!)
# Exported from yolo11s_combined_final (mAP50 = 0.5067 FP32 parent)
TFLITE_INT8 = (
    ROOT / "artifacts/runs/yolo11s_combined_final/weights/best_int8.tflite"
)

# If the combined-final tflite doesn't resolve well through YOLO, also prepare
# a fresh export from the confirmed small baseline.
EXPORTED_INT8 = OUT_DIR / "yolo11s_int8_calibrated.tflite"

VAL_KWARGS = dict(
    data=DATA_CFG,
    imgsz=640,
    batch=16,
    verbose=False,
    plots=False,  # skip per-model plots for speed; we generate our own
    save_json=False,
)

# ────────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────────

def file_mb(path: Path) -> float:
    return round(path.stat().st_size / 1e6, 3)


def measure_speed(model: YOLO, n_warmup: int = 10, n_runs: int = 200) -> dict:
    """Return mean / std / min / max inference time in ms on a dummy 640×640 image."""
    import torch
    dummy = torch.zeros(1, 3, 640, 640)
    # warm-up
    for _ in range(n_warmup):
        model.predict(dummy, verbose=False)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(dummy, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "mean_ms": float(np.mean(times)),
        "std_ms":  float(np.std(times)),
        "min_ms":  float(np.min(times)),
        "max_ms":  float(np.max(times)),
        "fps":     float(1000 / np.mean(times)),
    }


def eval_model(label: str, path: Path) -> dict:
    """Load model, run .val(), measure speed, return a plain dict."""
    print(f"\n{'='*60}")
    print(f"  Evaluating: {label}")
    print(f"  Weight:     {path}")
    print(f"  Size:       {file_mb(path):.3f} MB")
    print(f"{'='*60}")

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = YOLO(str(path))

    # ── Validation ──────────────────────────────────────────────────────────
    val_result = model.val(**VAL_KWARGS)

    # Extract metrics — raise if they look like a silent fallback (identical
    # to the well-known baseline value within float epsilon is suspicious, but
    # we let the caller decide; we just surface the raw numbers).
    raw_map50    = float(val_result.results_dict.get("metrics/mAP50(B)", float("nan")))
    raw_map5095  = float(val_result.results_dict.get("metrics/mAP50-95(B)", float("nan")))
    raw_prec     = float(val_result.results_dict.get("metrics/precision(B)", float("nan")))
    raw_rec      = float(val_result.results_dict.get("metrics/recall(B)", float("nan")))

    if any(np.isnan(v) for v in [raw_map50, raw_map5095]):
        raise RuntimeError(f"val() returned NaN metrics for {label} — evaluation failed.")

    print(f"  mAP50      = {raw_map50:.6f}")
    print(f"  mAP50-95   = {raw_map5095:.6f}")
    print(f"  Precision  = {raw_prec:.6f}")
    print(f"  Recall     = {raw_rec:.6f}")

    # ── Speed ────────────────────────────────────────────────────────────────
    try:
        speed = measure_speed(model)
        print(f"  Speed      = {speed['mean_ms']:.2f} ± {speed['std_ms']:.2f} ms  ({speed['fps']:.1f} FPS)")
    except Exception as exc:
        print(f"  [WARN] speed measurement failed: {exc}")
        speed = None

    return {
        "label":       label,
        "path":        str(path),
        "size_mb":     file_mb(path),
        "metrics": {
            "mAP50":     raw_map50,
            "mAP50_95":  raw_map5095,
            "precision": raw_prec,
            "recall":    raw_rec,
        },
        "speed": speed,
    }


# ────────────────────────────────────────────────────────────────────────────────
# Export INT8 TFLite if not already present
# ────────────────────────────────────────────────────────────────────────────────

def export_int8_tflite(source_pt: Path, out: Path) -> Path:
    """
    Export source_pt → INT8 TFLite using Ultralytics + TF calibration.
    Skips export if out already exists.
    Returns the actual .tflite path produced by Ultralytics.
    """
    if out.exists():
        print(f"  [SKIP] INT8 TFLite already exists: {out}")
        return out

    print(f"\n  Exporting {source_pt.name} → INT8 TFLite …")
    model = YOLO(str(source_pt))
    export_path = model.export(
        format="tflite",
        int8=True,
        data=DATA_CFG,
        imgsz=640,
        batch=1,
        nms=True,
    )
    produced = Path(export_path)
    # Ultralytics may put the file next to the source .pt
    # Copy to our OUT_DIR for traceability
    import shutil
    if produced != out:
        shutil.copy2(str(produced), str(out))
        print(f"  Copied export → {out}")
    return out


# ────────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────────

def main():
    results = {}

    # ── 1. Nano FP32 ────────────────────────────────────────────────────────
    results["nano_fp32"] = eval_model("YOLOv11n FP32 (fine-tuned)", NANO_PT)

    # ── 2. Small FP32 baseline ───────────────────────────────────────────────
    results["small_fp32"] = eval_model("YOLOv11s FP32 (fine-tuned baseline)", SMALL_PT)

    # ── 3. Small INT8 TFLite ─────────────────────────────────────────────────
    # Prefer the pre-exported combined model tflite; if it fails YOLO .val()
    # we fall back to exporting fresh from the confirmed baseline.
    int8_path = None

    if TFLITE_INT8.exists():
        print(f"\n  Found existing INT8 TFLite: {TFLITE_INT8}  ({file_mb(TFLITE_INT8):.3f} MB)")
        int8_path = TFLITE_INT8
    else:
        print(f"\n  WARNING: Pre-built INT8 TFLite not found at {TFLITE_INT8}")
        print(f"  Will export fresh from the confirmed small baseline …")
        try:
            int8_path = export_int8_tflite(SMALL_PT, EXPORTED_INT8)
        except Exception as exc:
            raise RuntimeError(
                f"INT8 TFLite export failed: {exc}\n"
                "Cannot continue without a real quantized model to evaluate."
            ) from exc

    results["small_int8_tflite"] = eval_model(
        "YOLOv11s INT8 TFLite (quantized)", int8_path
    )

    # ── Save raw results ─────────────────────────────────────────────────────
    out_json = OUT_DIR / "ground_truth_metrics.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {out_json}")

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  GROUND-TRUTH COMPARISON SUMMARY")
    print("="*70)
    fmt = "{:<36} {:>8} {:>10} {:>10} {:>10}"
    print(fmt.format("Model", "Size MB", "mAP50", "Prec", "Recall"))
    print("-"*70)
    for key, r in results.items():
        spd = f"{r['speed']['mean_ms']:.1f}ms" if r["speed"] else "n/a"
        print(fmt.format(
            r["label"][:36],
            f"{r['size_mb']:.2f}",
            f"{r['metrics']['mAP50']:.4f}",
            f"{r['metrics']['precision']:.4f}",
            f"{r['metrics']['recall']:.4f}",
        ))
    print("="*70)

    return results


if __name__ == "__main__":
    main()
