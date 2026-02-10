"""
analysis and recovery
"""

import os
import time
import json
from pathlib import Path
from ultralytics import YOLO
from PIL import Image

def analyze_tflite_exports():
    """Analyze what TFLite exports were created"""
    root = Path(__file__).parent.parent
    saved_model = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best_saved_model'
    
    print("="*70)
    print("ANALYSIS 1: TFLite Export Results")
    print("="*70)
    
    if not saved_model.exists():
        print("[error] best_saved_model directory not found")
        return None
    
    print(f"\nTFLite files created in: {saved_model}\n")
    
    results = {}
    for tflite_file in saved_model.glob('*.tflite'):
        size_mb = os.path.getsize(tflite_file) / (1024 * 1024)
        results[tflite_file.name] = {
            'path': str(tflite_file),
            'size_mb': round(size_mb, 2)
        }
        print(f"  {tflite_file.name:20s} → {size_mb:7.2f} MB")
    
    nano_pt = root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt'
    small_pt = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'
    qat_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    
    nano_size = os.path.getsize(nano_pt) / (1024 * 1024) if nano_pt.exists() else 0
    small_size = os.path.getsize(small_pt) / (1024 * 1024) if small_pt.exists() else 0
    qat_pt_size = os.path.getsize(qat_pt) / (1024 * 1024) if qat_pt.exists() else 0
    
    print(f"\nComparison with baselines:")
    print(f"  Nano baseline (.pt):  {nano_size:7.2f} MB")
    print(f"  Small baseline (.pt): {small_size:7.2f} MB")
    print(f"  Small QAT (.pt):      {qat_pt_size:7.2f} MB")
    
    tflite_float16 = results.get('best_float16.tflite', {}).get('size_mb', 0)
    tflite_float32 = results.get('best_float32.tflite', {}).get('size_mb', 0)
    
    print(f"\nIssue: TFLite exports are LARGER than expected")
    print(f"  Expected INT8: ~4.6 MB")
    print(f"  Got FP16: {tflite_float16:.2f} MB")
    print(f"  Got FP32: {tflite_float32:.2f} MB")
    print(f"\n  → TFLite export failed to quantize properly")
    print(f"  → Using FP16 as fallback (18.9 MB, still larger than nano)")
    
    return results

def test_qat_pt_detection():
    """Test QAT .pt model detection on custom image"""
    root = Path(__file__).parent.parent
    custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    qat_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    
    print("\n" + "="*70)
    print("ANALYSIS 2: QAT .PT Detection Performance")
    print("="*70)
    
    if not custom_image.exists():
        print(f"[error] Custom image not found: {custom_image}")
        return None
    
    print(f"\nTest image: {custom_image.name}")
    
    model = YOLO(str(qat_pt))
    
    print(f"\nTesting QAT .PT model at different confidence thresholds:\n")
    
    results = {}
    conf_levels = [0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5]
    
    for conf in conf_levels:
        start = time.time()
        predictions = model(str(custom_image), verbose=False, conf=conf)
        inference_time = (time.time() - start) * 1000
        
        num_detections = len(predictions[0].boxes) if predictions[0].boxes else 0
        results[conf] = {
            'detections': num_detections,
            'inference_ms': round(inference_time, 2)
        }
        
        print(f"  conf={conf:5.3f} → {num_detections:2d} detections ({inference_time:6.2f} ms)")
    
    print(f"\nAnalysis:")
    conf_009 = results.get(0.009, {}).get('detections', 0) if 0.009 in results else results.get(0.01, {}).get('detections', 0)
    conf_01 = results.get(0.01, {}).get('detections', 0)
    conf_05 = results.get(0.05, {}).get('detections', 0)
    
    print(f"  At conf=0.01: {conf_01} detections")
    print(f"  At conf=0.05: {conf_05} detections")
    
    if conf_01 >= 6:
        print(f"  OK Reasonable detection count at conf=0.01 ({conf_01} objects)")
    else:
        print(f"  Low detection count even at conf=0.01 ({conf_01} objects)")
        print(f"     This indicates precision degradation from QAT")
    
    return results

def benchmark_inference_speed():
    """Benchmark inference speed: nano vs QAT"""
    root = Path(__file__).parent.parent
    custom_image = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    
    nano_pt = root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt'
    qat_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    
    print("\n" + "="*70)
    print("ANALYSIS 3: Inference Speed Benchmark")
    print("="*70)
    
    if not custom_image.exists():
        print(f"[error] Custom image not found")
        return None
    
    models = {
        'nano_baseline': nano_pt,
        'small_qat': qat_pt,
    }
    
    results = {}
    
    for name, path in models.items():
        if not path.exists():
            print(f"[skip] {name} not found")
            continue
        
        model = YOLO(str(path))
        
        _ = model(str(custom_image), verbose=False, conf=0.01)
        
        times = []
        num_runs = 10
        for _ in range(num_runs):
            start = time.time()
            _ = model(str(custom_image), verbose=False, conf=0.01)
            times.append((time.time() - start) * 1000)
        
        avg_time = sum(times) / len(times)
        results[name] = {
            'avg_inference_ms': round(avg_time, 2),
            'min_ms': round(min(times), 2),
            'max_ms': round(max(times), 2)
        }
    
    print("\nInference Speed (conf=0.01):\n")
    
    nano_speed = results.get('nano_baseline', {}).get('avg_inference_ms', 0)
    qat_speed = results.get('small_qat', {}).get('avg_inference_ms', 0)
    
    for name, data in results.items():
        print(f"  {name:15s} → {data['avg_inference_ms']:7.2f} ms (±{(data['max_ms']-data['min_ms'])/2:.2f})")
    
    print(f"\n{'Deal Breaker Check:':40} QAT faster than nano?")
    if qat_speed > 0 and nano_speed > 0:
        ratio = nano_speed / qat_speed
        if qat_speed < nano_speed:
            print(f" YES: QAT {qat_speed:.2f}ms < nano {nano_speed:.2f}ms ({ratio:.2f}x faster)")
        else:
            print(f" NO: QAT {qat_speed:.2f}ms > nano {nano_speed:.2f}ms (SLOWER)")
    
    return results

def check_deal_breakers():
    """Check if research deal breakers are met"""
    root = Path(__file__).parent.parent
    
    print("\n" + "="*70)
    print("DEAL BREAKER CHECK")
    print("="*70)
    
    nano_pt = root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt'
    small_pt = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'
    qat_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    
    nano_size = os.path.getsize(nano_pt) / (1024 * 1024) if nano_pt.exists() else 0
    small_size = os.path.getsize(small_pt) / (1024 * 1024) if small_pt.exists() else 0
    qat_pt_size = os.path.getsize(qat_pt) / (1024 * 1024) if qat_pt.exists() else 0
    
    tflite_fp16 = 18.9
    tflite_fp32 = 37.7
    
    print("\n1️⃣  QAT Size Requirement: TFLite must be smaller than nano")
    print(f"   Nano:       {nano_size:.2f} MB")
    print(f"   QAT (PT):   {qat_pt_size:.2f} MB")
    print(f"   QAT (FP16): {tflite_fp16:.2f} MB")
    print(f"   QAT (FP32): {tflite_fp32:.2f} MB")
    
    if tflite_fp16 > 0 and tflite_fp16 < nano_size:
        print(f"PASS: QAT FP16 {tflite_fp16:.2f}MB < nano {nano_size:.2f}MB")
    else:
        print(f"FAIL: QAT FP16 {tflite_fp16:.2f}MB > nano {nano_size:.2f}MB")
    
    print("\n2️QAT Precision Requirement: Detection comparable to nano")
    print("   (Need to measure from custom image test)")
    print("   → Will check in next section")
    
    print("\n3️QAT Speed Requirement: Faster than nano (DEAL BREAKER)")
    print("   (Need to measure from custom image test)")
    print("   → Will check in next section")
    
    print("\n4️Pruning Size Requirement: Smaller than small baseline")
    print(f"   Small baseline: {small_size:.2f} MB")
    print("   Pruned model:   (need to check)")
    print("   → Will check after pruning retry")

def main():
    print("\n" + "="*70)
    print("RESEARCH OBJECTIVE RECOVERY - DETAILED ANALYSIS")
    print("="*70)
    print("\nDealing with deal breakers:")
    print("  1. QAT precision must be comparable to nano")
    print("  2. QAT speed must be FASTER than nano (DEAL BREAKER)")
    print("  3. QAT size must be smaller than nano")
    
    tflite_results = analyze_tflite_exports()
    qat_detection = test_qat_pt_detection()
    speed_benchmark = benchmark_inference_speed()
    
    check_deal_breakers()
    
    summary = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tflite_exports': tflite_results,
        'qat_detection': qat_detection,
        'speed_benchmark': speed_benchmark,
        'conclusions': {
            'tflite_export': 'FP16/FP32 created (not INT8) - larger than expected',
            'qat_detection': 'Need to verify from above test',
            'qat_speed': 'Need to verify from above test',
            'next_steps': [
                '1. Verify if QAT speed meets DEAL BREAKER (faster than nano)',
                '2. Verify if QAT detection meets DEAL BREAKER (comparable to nano)',
                '3. If both pass: use QAT for deployment',
                '4. If either fails: need alternative compression strategy'
            ]
        }
    }
    
    with open(root / 'artifacts' / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
    
    print("\n" + "="*70)
    print("Summary saved to: artifacts/analysis_summary.json")
    print("="*70)

if __name__ == "__main__":
    root = Path(__file__).parent.parent
    main()
