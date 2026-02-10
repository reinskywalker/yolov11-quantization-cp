"""
Debug and fix QAT INT8 export
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import subprocess
import sys

root = Path(__file__).parent.parent

print("="*70)
print("DIAGNOSING QAT INT8 EXPORT FAILURE")
print("="*70)

print("\n1. Environment Check:")
print(f"   PyTorch version: {torch.__version__}")
print(f"   CUDA available: {torch.cuda.is_available()}")

try:
    import tensorflow as tf
    print(f"   TensorFlow version: {tf.__version__}")
except ImportError:
    print("   TensorFlow: NOT INSTALLED")
    print("   → Installing tensorflow...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorflow", "-q"])

try:
    import onnx
    print(f"   ONNX version: {onnx.__version__}")
except ImportError:
    print("   ONNX: NOT INSTALLED")

print(f"\n2. Ultralytics Check:")
qat_weights = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
print(f"   QAT weights exist: {qat_weights.exists()}")

if qat_weights.exists():
    model = YOLO(str(qat_weights))
    print(f"   Model loaded: {type(model)}")
    print(f"   Task: {model.task}")
    print(f"   Model: {model.model.__class__.__name__}")

print("\n3. Testing Export Methods:")

print("\n   Method A: model.export(format='tflite', int8=True)")
try:
    result = model.export(format='tflite', int8=True, imgsz=320)
    print(f"   ✓ Returned: {result}")
    import os
    tflite_files = list((root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights').glob('**/*.tflite'))
    if tflite_files:
        for tf in tflite_files:
            size_mb = os.path.getsize(tf) / (1024*1024)
            print(f"     - {tf.name}: {size_mb:.2f} MB")
except Exception as e:
    print(f"   ✗ Failed: {e}")

print("\n   Method B: Export to ONNX → TFLite (quantization aware)")
try:
    print("   Exporting to ONNX...")
    onnx_result = model.export(format='onnx', simplify=True, dynamic=False)
    print(f"   ONNX exported: {onnx_result}")
    
    print("   Note: TFLite INT8 quantization requires representative dataset")
    print("         Consider post-training quantization with RDD validation set")
except Exception as e:
    print(f"   Failed: {e}")

print("\n4. Checking actual TFLite exports:")
import os
saved_model_dir = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best_saved_model'
if saved_model_dir.exists():
    for f in saved_model_dir.rglob('*.tflite'):
        size_mb = os.path.getsize(f) / (1024*1024)
        print(f"   {f.relative_to(root)}")
        print(f"     Size: {size_mb:.2f} MB")
        
        print(f"     Type: FP32 vs INT8 detection...")
        expected_fp32 = 18.28 * 4
        print(f"     Expected FP32: ~{expected_fp32:.0f} MB")
        print(f"     Expected INT8: ~{expected_fp32/4:.0f} MB")
        if size_mb > 30:
            print(f"FP32")
        elif size_mb < 10:
            print(f"INT8 or FP16")

print("\n" + "="*70)
print("="*70)