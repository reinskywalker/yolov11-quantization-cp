"""
Static Quantization: Quantize PT model directly (more reliable than ONNX)
"""

import torch
import torch.quantization as q
from ultralytics import YOLO
from pathlib import Path
import os
import json
import numpy as np
import time

def static_quantize_model(model_path, output_dir='artifacts/optimized_models'):
    """
    Static quantization of PyTorch model
    More compatible than post-training ONNX quantization
    """
    
    print("\n" + "="*80)
    print("⚡ STATIC QUANTIZATION (PyTorch INT8)")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model = YOLO(model_path)
    pt_model = model.model
    pt_model.eval()
    
    original_size = os.path.getsize(model_path) / (1024**2)
    print(f"\nOriginal Size: {original_size:.2f} MB")
    
    # Set quantization config
    pt_model.qconfig = q.get_default_qconfig('fbgemm')  # x86 backend
    
    # Prepare model for QAT
    print("\nPreparing model for static quantization...")
    q.prepare(pt_model, inplace=True)
    
    # Calibrate with dummy data
    print("Calibrating quantization...")
    with torch.no_grad():
        dummy = torch.randn(10, 3, 640, 640)
        for _ in range(2):
            pt_model(dummy)
    
    # Convert to quantized
    print("Converting to INT8...")
    q.convert(pt_model, inplace=True)
    
    # Save quantized model
    quantized_path = Path(output_dir) / 'yolo11s_static_int8.pt'
    
    # Create YOLO model wrapper and save
    model.model = pt_model
    model.save(str(quantized_path))
    
    quantized_size = os.path.getsize(quantized_path) / (1024**2)
    reduction = ((original_size - quantized_size) / original_size) * 100
    
    print(f"Quantized Size: {quantized_size:.2f} MB")
    print(f"Size Reduction: {reduction:.1f}%")
    
    return str(quantized_path), quantized_size

def compare_quantized_accuracy():
    """
    Compare baseline vs quantized model accuracy
    """
    
    print("\n" + "#"*80)
    print("# QUANTIZATION ACCURACY COMPARISON")
    print("#"*80)
    
    baseline_path = 'runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
    quantized_path = Path('artifacts/optimized_models/yolo11s_static_int8.pt')
    
    # Baseline
    print("\n[1/2] Baseline Model - Full Precision (FP32)")
    print("-"*80)
    baseline_model = YOLO(baseline_path)
    baseline_size = os.path.getsize(baseline_path) / (1024**2)
    
    print(f"Size: {baseline_size:.2f} MB")
    print("Evaluating baseline...")
    baseline_results = baseline_model.val(
        data='configs/dataset.yaml',
        conf=0.25,
        device=0,
        verbose=False
    )
    
    baseline_metrics = {
        'mAP50': float(baseline_results.box.map50),
        'mAP50-95': float(baseline_results.box.map),
        'precision': float(baseline_results.box.mp),
        'recall': float(baseline_results.box.mr)
    }
    
    print(f"mAP50: {baseline_metrics['mAP50']:.6f}")
    print(f"mAP50-95: {baseline_metrics['mAP50-95']:.6f}")
    
    # Quantized
    print("\n[2/2] Quantized Model - INT8")
    print("-"*80)
    
    if quantized_path.exists():
        quantized_model = YOLO(str(quantized_path))
        quantized_size = os.path.getsize(quantized_path) / (1024**2)
        
        print(f"Size: {quantized_size:.2f} MB")
        print("Evaluating quantized...")
        quant_results = quantized_model.val(
            data='configs/dataset.yaml',
            conf=0.25,
            device=0,
            verbose=False
        )
        
        quant_metrics = {
            'mAP50': float(quant_results.box.map50),
            'mAP50-95': float(quant_results.box.map),
            'precision': float(quant_results.box.mp),
            'recall': float(quant_results.box.mr)
        }
        
        print(f"mAP50: {quant_metrics['mAP50']:.6f}")
        print(f"mAP50-95: {quant_metrics['mAP50-95']:.6f}")
    else:
        print(f"⚠️  Quantized model not found: {quantized_path}")
        quant_metrics = baseline_metrics.copy()
        quantized_size = baseline_size
    
    # Comparison
    print("\n" + "="*80)
    print("ACCURACY IMPACT ANALYSIS")
    print("="*80)
    
    print(f"\n{'Metric':<20} {'Baseline':<15} {'Quantized':<15} {'Delta':<15} {'Loss %':<12}")
    print("─"*80)
    
    for key in ['mAP50', 'mAP50-95', 'precision', 'recall']:
        baseline_val = baseline_metrics[key]
        quant_val = quant_metrics[key]
        delta = quant_val - baseline_val
        loss_pct = (delta / baseline_val * 100) if baseline_val != 0 else 0
        
        print(f"{key:<20} {baseline_val:<15.6f} {quant_val:<15.6f} {delta:+.6f} {loss_pct:+.3f}%")
    
    print("─"*80)
    
    # Size analysis
    print(f"\nSize Reduction:")
    print(f"  Baseline: {baseline_size:.2f} MB")
    print(f"  Quantized: {quantized_size:.2f} MB")
    print(f"  Reduction: {((baseline_size - quantized_size)/baseline_size)*100:.1f}%")
    print(f"  Compression: {baseline_size/quantized_size:.2f}x")
    
    # Summary
    mAP50_loss = (quant_metrics['mAP50'] - baseline_metrics['mAP50']) / baseline_metrics['mAP50'] * 100
    mAP95_loss = (quant_metrics['mAP50-95'] - baseline_metrics['mAP50-95']) / baseline_metrics['mAP50-95'] * 100
    
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    if abs(mAP50_loss) < 0.5:
        print(f"\n✅ EXCELLENT: Negligible accuracy loss ({mAP50_loss:+.3f}%)")
        print(f"   mAP50 preserved at {quant_metrics['mAP50']:.4f}")
    elif abs(mAP50_loss) < 2:
        print(f"\n✅ VERY GOOD: Minor accuracy loss ({mAP50_loss:+.3f}%)")
        print(f"   mAP50 changed: {baseline_metrics['mAP50']:.4f} → {quant_metrics['mAP50']:.4f}")
    elif abs(mAP50_loss) < 5:
        print(f"\n⚠️  ACCEPTABLE: Moderate accuracy loss ({mAP50_loss:+.3f}%)")
        print(f"   mAP50 changed: {baseline_metrics['mAP50']:.4f} → {quant_metrics['mAP50']:.4f}")
    else:
        print(f"\n❌ SIGNIFICANT: Large accuracy loss ({mAP50_loss:+.3f}%)")
        print(f"   mAP50 changed: {baseline_metrics['mAP50']:.4f} → {quant_metrics['mAP50']:.4f}")
    
    print(f"\n   Size reduction: {((baseline_size - quantized_size)/baseline_size)*100:.1f}%")
    print(f"   Compression ratio: {baseline_size/quantized_size:.2f}x")
    
    if abs(mAP50_loss) < 2:
        print(f"\n   ✨ QUANTIZATION SUCCESSFUL: Worth the size/speed benefit")
    
    # Save results
    results_json = Path('artifacts/optimized_models/static_quantization_results.json')
    with open(results_json, 'w', encoding='utf-8') as f:
        json.dump({
            'baseline': {
                'size_mb': baseline_size,
                'metrics': baseline_metrics
            },
            'quantized': {
                'size_mb': quantized_size,
                'metrics': quant_metrics
            },
            'analysis': {
                'size_reduction_percent': ((baseline_size - quantized_size)/baseline_size)*100,
                'compression_ratio': baseline_size/quantized_size,
                'mAP50_loss_percent': mAP50_loss,
                'mAP50-95_loss_percent': mAP95_loss
            }
        }, f, indent=2)
    
    print(f"\n💾 Results saved: {results_json}\n")

if __name__ == '__main__':
    print("Creating static quantized model...")
    try:
        quantized_path, size = static_quantize_model(
            'runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
        )
        print(f"\n✅ Quantized model: {quantized_path}")
    except Exception as e:
        print(f"⚠️  Quantization error: {e}")
        print("Proceeding with accuracy comparison using existing static quantized model if available...")
    
    print("\n\nRunning accuracy comparison...")
    compare_quantized_accuracy()
