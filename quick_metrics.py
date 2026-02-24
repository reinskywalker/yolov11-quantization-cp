"""
Quick Metrics Collection - Baseline Model Analysis
Measure mAP, inference speed, model size WITHOUT additional training
"""

import os
import torch
import time
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import json
from datetime import datetime

def get_model_size_mb(model_path):
    """Get model size in MB"""
    if os.path.exists(model_path):
        size_bytes = os.path.getsize(model_path)
        return size_bytes / (1024 * 1024)
    return None

def benchmark_inference_speed(model, n_runs=50, device=0, img_size=640):
    """
    Benchmark inference speed
    Returns: avg_time_ms, std_time_ms
    """
    model.eval()
    
    # Create dummy input
    if device >= 0 and torch.cuda.is_available():
        dummy_input = torch.randn(1, 3, img_size, img_size, device=f'cuda:{device}')
    else:
        dummy_input = torch.randn(1, 3, img_size, img_size, device='cpu')
    
    times = []
    
    # Warmup
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy_input, verbose=False)
    
    # Benchmark
    if device >= 0 and torch.cuda.is_available():
        torch.cuda.synchronize()
    
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            _ = model(dummy_input, verbose=False)
            if device >= 0 and torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms
    
    times = np.array(times)
    return {
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'min_ms': float(np.min(times)),
        'max_ms': float(np.max(times)),
        'fps': float(1000 / np.mean(times))  # Images per second
    }

def evaluate_model_map(model, data_yaml, conf_threshold=0.25, device=0):
    """
    Evaluate model mAP on validation set
    """
    print("   Evaluating mAP on validation set...")
    results = model.val(
        data=data_yaml,
        conf=conf_threshold,
        device=device,
        verbose=False
    )
    
    return {
        'mAP50': float(results.box.map50),
        'mAP50-95': float(results.box.map),
        'precision': float(results.box.mp),
        'recall': float(results.box.mr),
        'fitness': float(results.box.maps[-1])  # mAP across all thresholds
    }

def quick_benchmark():
    """
    Quick benchmark of baseline model
    """
    BASE_MODEL = 'runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
    DATA_YAML = 'configs/dataset.yaml'
    DEVICE = 0
    OUTPUT_DIR = 'artifacts/research_results'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("\n" + "="*70)
    print("QUICK BASELINE MODEL BENCHMARK")
    print("="*70)
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'baseline': {}
    }
    
    # Load model
    print("\n[1/3] Loading Model...")
    baseline_model = YOLO(BASE_MODEL)
    baseline_size = get_model_size_mb(BASE_MODEL)
    
    print(f"✅ Model Path: {BASE_MODEL}")
    print(f"   Model Size: {baseline_size:.2f} MB")
    
    # Benchmark speed
    print("\n[2/3] Benchmarking Inference Speed (50 runs)...")
    baseline_speed = benchmark_inference_speed(baseline_model, n_runs=50, device=DEVICE)
    print(f"✅ Mean Latency: {baseline_speed['mean_ms']:.3f}ms (±{baseline_speed['std_ms']:.3f}ms)")
    print(f"   Throughput: {baseline_speed['fps']:.1f} img/sec")
    
    # Evaluate mAP
    print("\n[3/3] Evaluating Accuracy (mAP)...")
    baseline_metrics = evaluate_model_map(baseline_model, DATA_YAML, device=DEVICE)
    print(f"✅ mAP50: {baseline_metrics['mAP50']:.4f}")
    print(f"   mAP50-95: {baseline_metrics['mAP50-95']:.4f}")
    print(f"   Precision: {baseline_metrics['precision']:.4f}")
    print(f"   Recall: {baseline_metrics['recall']:.4f}")
    
    results['baseline'] = {
        'model_size_mb': baseline_size,
        'inference_speed_ms': baseline_speed,
        'metrics': baseline_metrics
    }
    
    # Save results
    results_json = Path(OUTPUT_DIR) / 'baseline_metrics.json'
    with open(results_json, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*70)
    print("✅ RESULTS SAVED")
    print("="*70)
    print(f"📁 {results_json}")
    
    # Print summary table
    print("\n" + "─"*70)
    print("SUMMARY FOR RESEARCH PAPER")
    print("─"*70)
    print(f"\n{'Metric':<30} {'Value':<20}")
    print("─"*70)
    print(f"{'Model Size (MB)':<30} {baseline_size:.2f}")
    print(f"{'Inference Time (ms)':<30} {baseline_speed['mean_ms']:.3f}")
    print(f"{'Throughput (img/sec)':<30} {baseline_speed['fps']:.1f}")
    print(f"{'mAP50':<30} {baseline_metrics['mAP50']:.4f}")
    print(f"{'mAP50-95':<30} {baseline_metrics['mAP50-95']:.4f}")
    print(f"{'Precision':<30} {baseline_metrics['precision']:.4f}")
    print(f"{'Recall':<30} {baseline_metrics['recall']:.4f}")
    print("─"*70)
    
    return results

if __name__ == '__main__':
    quick_benchmark()
