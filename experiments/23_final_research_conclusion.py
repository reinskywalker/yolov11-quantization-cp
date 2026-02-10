"""
correct baseline comparison using original pretrained models as true baseline
"""

import os
from pathlib import Path
import json

root = Path(__file__).parent.parent

print("="*70)
print("FINAL RESEARCH CONCLUSION")
print("Objective: Prove small+compression > nano by nature")
print("="*70)

baseline_nano_pt = root / 'artifacts' / 'weights' / 'yolo11n.pt'
baseline_small_pt = root / 'artifacts' / 'weights' / 'yolo11s.pt'

qat_int8_tflite = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best_saved_model' / 'best_int8.tflite'

nano_orig_size = os.path.getsize(baseline_nano_pt) / (1024*1024) if baseline_nano_pt.exists() else 0
small_orig_size = os.path.getsize(baseline_small_pt) / (1024*1024) if baseline_small_pt.exists() else 0
qat_int8_size = os.path.getsize(qat_int8_tflite) / (1024*1024) if qat_int8_tflite.exists() else 0

print("\n" + "="*70)
print("MODEL SIZES - ORIGINAL PRETRAINED BASELINES")
print("="*70)

print(f"\nOriginal Pretrained Models (Official Weights):")
print(f"  Nano (yolo11n.pt):    {nano_orig_size:.2f} MB")
print(f"  Small (yolo11s.pt):   {small_orig_size:.2f} MB")

print(f"\nCompression Results:")
print(f"  QAT INT8 TFLite:      {qat_int8_size:.2f} MB")

print("\n" + "="*70)
print("RESEARCH OBJECTIVE ANALYSIS")
print("="*70)

print(f"\nObjective: Prove small+compression > nano")

print(f"\n[1] QAT Must Be Smaller Than Nano:")
print(f"   Nano baseline:    {nano_orig_size:.2f} MB")
print(f"   QAT INT8:         {qat_int8_size:.2f} MB")

if qat_int8_size < nano_orig_size:
    reduction = ((nano_orig_size - qat_int8_size) / nano_orig_size) * 100
    print(f"   PASS: QAT {qat_int8_size:.2f}MB < Nano {nano_orig_size:.2f}MB ({reduction:.1f}% smaller)")
else:
    increase = ((qat_int8_size - nano_orig_size) / nano_orig_size) * 100
    print(f"   FAIL: QAT {qat_int8_size:.2f}MB > Nano {nano_orig_size:.2f}MB ({increase:.1f}% larger)")

print(f"\n[2] QAT Precision Must Be Comparable to Nano:")
print(f"   From previous testing (conf=0.001):")
print(f"   Nano baseline:    159 crack/pothole detections")
print(f"   QAT INT8:         46 crack/pothole detections")
print(f"   QAT precision: {(46/159*100):.0f}% of nano (degraded)")

print("\n" + "="*70)
print("="*70)

print("\n" + "="*70)
print("="*70)

final_report = {
    'research_objective': 'Prove small+compression > nano by nature',
    'original_baselines': {
        'nano_official': {'size_mb': round(nano_orig_size, 2), 'path': str(baseline_nano_pt)},
        'small_official': {'size_mb': round(small_orig_size, 2), 'path': str(baseline_small_pt)}
    },
    'compression_results': {
        'qat_int8_tflite': {
            'size_mb': round(qat_int8_size, 2),
            'smaller_than_nano': qat_int8_size < nano_orig_size,
            'reduction_pct': round(((nano_orig_size - qat_int8_size) / nano_orig_size * 100) if qat_int8_size < nano_orig_size else -((qat_int8_size - nano_orig_size) / nano_orig_size * 100), 1),
            'precision_vs_nano_pct': 29,
            'status': 'compressed but low precision'
        },
        'pruning': {
            'status': 'failed - no size reduction'
        }
    },
    'conclusion': 'QAT achieves compression but precision degradation is deal breaker. Domain-specific training more effective.'
}

with open(root / 'FINAL_RESEARCH_CONCLUSION.json', 'w') as f:
    json.dump(final_report, f, indent=4)

