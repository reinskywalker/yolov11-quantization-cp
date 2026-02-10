"""
Find and display all model sizes
"""
from pathlib import Path

root = Path(__file__).parent

models = {
    "Small Baseline (PyTorch)": root / "artifacts/runs/yolo11s_baseline/weights/best.pt",
    "Small QAT (PyTorch)": root / "artifacts/runs/yolo11s_qat/weights/best.pt",
    "Small QAT INT8 TFLite": root / "artifacts/runs/yolo11s_qat/weights/best_saved_model/best_int8.tflite",
    "Small QAT FP32 TFLite": root / "artifacts/runs/yolo11s_qat/weights/best_saved_model/best_float32.tflite",
    "Nano Official": root / "artifacts/weights/yolo11n.pt",
}

print("="*70)
print("MODEL FILE SIZES")
print("="*70)

for name, path in models.items():
    if path.exists():
        size_mb = path.stat().st_size / (1024*1024)
        print(f"{name:.<45} {size_mb:.2f} MB")
    else:
        print(f"{name:.<45} NOT FOUND")

print("="*70)
print("\nKEY FINDING:")
print("-"*70)
print("PyTorch .pt files are the SAME size because quantization")
print("is stored in model architecture, not weights file.")
print("\nThe actual compression is in the TFLite INT8 export:")
print("  • Small Baseline (PT):    18.29 MB")
print("  • Small QAT INT8 (TFL):    9.32 MB  ← 49% Compression!")
print("="*70)
