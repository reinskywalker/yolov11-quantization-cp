"""
Export QAT model to TFLite INT8 - Direct approach
"""

import os
import torch
from pathlib import Path
from ultralytics import YOLO

root = Path(__file__).parent.parent
qat_weights = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'

print("="*70)
print("Direct TFLite INT8 Export from QAT Model")
print("="*70)

if not qat_weights.exists():
    print(f"[error] QAT weights not found at {qat_weights}")
    exit(1)

print(f"\nLoading QAT model from: {qat_weights}")
model = YOLO(str(qat_weights))

print(f"Model size: {os.path.getsize(qat_weights) / (1024*1024):.2f} MB")

strategies = [
    {'imgsz': 320, 'int8': True},
    {'imgsz': 640, 'int8': True},
    {'imgsz': 320, 'int8': False},
]

for i, kwargs in enumerate(strategies):
    print(f"\n[Attempt {i+1}] Exporting with {kwargs}...")
    try:
        result = model.export(format='tflite', **kwargs)
        tflite_files = list((root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights').glob('*.tflite'))
        if tflite_files:
            tflite_path = tflite_files[-1]
            tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
            print(f"  Export successful!")
            print(f"     Path: {tflite_path}")
            print(f"     Size: {tflite_size:.2f} MB")
            print(f"     Result: {result}")
            break
    except Exception as e:
        print(f"Failed: {str(e)[:100]}")

print("\n" + "="*70)
print("Final State")
print("="*70)

tflite_files = list((root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights').glob('*.tflite'))
print(f"\nTFLite files found: {len(tflite_files)}")
for tf in tflite_files:
    print(f"  - {tf.name}: {os.path.getsize(tf) / (1024*1024):.2f} MB")

if not tflite_files:
    print("\nNo TFLite files created. Reasons could be:")
    print("   1. Ultralytics doesn't support TFLite for YOLOv11 in this version")
    print("   2. Missing TensorFlow/TFLite dependencies")
    print("   3. Model architecture incompatibility")
    print("\n   Fallback: Use .pt model as-is or convert via ONNX")
