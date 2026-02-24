"""
Proper Quantized Model Evaluation
Actually evaluate ONNX quantized model vs baseline for true accuracy comparison
"""

import os
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import onnxruntime as ort
import json
from PIL import Image
import torch

def evaluate_onnx_model(onnx_path, data_yaml='configs/dataset.yaml', device=0):
    """
    Evaluate ONNX quantized model on validation set
    Returns: accuracy metrics from ONNX inference
    """
    
    print(f"\n📊 Evaluating ONNX Quantized Model: {onnx_path}")
    print("="*80)
    
    # For ONNX evaluation, we'll use ultralytics' built-in ONNX support
    # But first, let's wrap it in YOLO for evaluation
    
    try:
        # Load as YOLO model (ONNX backend)
        model = YOLO(onnx_path)
        
        print("Running validation on ONNX model...")
        results = model.val(
            data=data_yaml,
            conf=0.25,
            device=device,
            verbose=False
        )
        
        metrics = {
            'mAP50': float(results.box.map50),
            'mAP50-95': float(results.box.map),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
            'format': 'ONNX INT8 Quantized'
        }
        
        print(f"✅ ONNX Model Results:")
        print(f"   mAP50: {metrics['mAP50']:.4f}")
        print(f"   mAP50-95: {metrics['mAP50-95']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall: {metrics['recall']:.4f}")
        
        return metrics
        
    except Exception as e:
        print(f"❌ Error evaluating ONNX model: {e}")
        return None

def compare_quantized_vs_baseline():
    """
    True comparison: baseline vs quantized
    """
    
    print("\n" + "#"*80)
    print("# QUANTIZATION ACCURACY IMPACT ANALYSIS")
    print("#"*80)
    
    baseline_path = 'runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
    quantized_onnx_path = 'artifacts/optimized_models/yolo11s_quantized_dynamic.onnx'
    
    # Baseline evaluation (using cached metrics)
    print("\n[1/3] Baseline Model (PT FP32)")
    print("-"*80)
    baseline_model = YOLO(baseline_path)
    baseline_size = os.path.getsize(baseline_path) / (1024**2)
    
    print(f"Size: {baseline_size:.2f} MB")
    print("Running validation...")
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
        'recall': float(baseline_results.box.mr),
        'format': 'PyTorch FP32'
    }
    
    print(f"mAP50: {baseline_metrics['mAP50']:.6f}")
    print(f"mAP50-95: {baseline_metrics['mAP50-95']:.6f}")
    print(f"Precision: {baseline_metrics['precision']:.6f}")
    print(f"Recall: {baseline_metrics['recall']:.6f}")
    
    # Quantized evaluation
    print("\n[2/3] Quantized Model (ONNX INT8)")
    print("-"*80)
    quantized_size = os.path.getsize(quantized_onnx_path) / (1024**2)
    print(f"Size: {quantized_size:.2f} MB")
    
    quant_metrics = evaluate_onnx_model(quantized_onnx_path)
    
    if quant_metrics is None:
        print("\n⚠️  Could not evaluate ONNX model properly")
        print("Likely cause: ONNX inference requires specific preprocessing")
        return
    
    # Analysis
    print("\n[3/3] Accuracy Impact Analysis")
    print("-"*80)
    
    # Calculate deltas
    delta_map50 = quant_metrics['mAP50'] - baseline_metrics['mAP50']
    delta_map95 = quant_metrics['mAP50-95'] - baseline_metrics['mAP50-95']
    delta_precision = quant_metrics['precision'] - baseline_metrics['precision']
    delta_recall = quant_metrics['recall'] - baseline_metrics['recall']
    
    pct_map50 = (delta_map50 / baseline_metrics['mAP50'] * 100) if baseline_metrics['mAP50'] != 0 else 0
    pct_map95 = (delta_map95 / baseline_metrics['mAP50-95'] * 100) if baseline_metrics['mAP50-95'] != 0 else 0
    pct_precision = (delta_precision / baseline_metrics['precision'] * 100) if baseline_metrics['precision'] != 0 else 0
    pct_recall = (delta_recall / baseline_metrics['recall'] * 100) if baseline_metrics['recall'] != 0 else 0
    
    print("\nMetric Comparison:")
    print(f"{'Metric':<20} {'Baseline':<15} {'Quantized':<15} {'Delta':<15} {'Change %':<12}")
    print("─"*80)
    print(f"{'mAP50':<20} {baseline_metrics['mAP50']:<15.6f} {quant_metrics['mAP50']:<15.6f} {delta_map50:+.6f} {pct_map50:+.3f}%")
    print(f"{'mAP50-95':<20} {baseline_metrics['mAP50-95']:<15.6f} {quant_metrics['mAP50-95']:<15.6f} {delta_map95:+.6f} {pct_map95:+.3f}%")
    print(f"{'Precision':<20} {baseline_metrics['precision']:<15.6f} {quant_metrics['precision']:<15.6f} {delta_precision:+.6f} {pct_precision:+.3f}%")
    print(f"{'Recall':<20} {baseline_metrics['recall']:<15.6f} {quant_metrics['recall']:<15.6f} {delta_recall:+.6f} {pct_recall:+.3f}%")
    print("─"*80)
    
    # Size reduction
    size_reduction = ((baseline_size - quantized_size) / baseline_size) * 100
    
    print(f"\nSize Comparison:")
    print(f"{'Baseline Size':<30} {baseline_size:.2f} MB")
    print(f"{'Quantized Size':<30} {quantized_size:.2f} MB")
    print(f"{'Size Reduction':<30} {size_reduction:.1f}%")
    
    # Summary
    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)
    
    max_accuracy_loss = max(abs(pct_map50), abs(pct_map95), abs(pct_precision), abs(pct_recall))
    
    if max_accuracy_loss < 1:
        print(f"\n✅ EXCELLENT: < 1% accuracy loss from quantization")
        print(f"   Max loss: {max_accuracy_loss:.3f}%")
    elif max_accuracy_loss < 5:
        print(f"\n✅ GOOD: < 5% accuracy loss from quantization")
        print(f"   Max loss: {max_accuracy_loss:.3f}%")
    elif max_accuracy_loss < 10:
        print(f"\n⚠️  ACCEPTABLE: < 10% accuracy loss")
        print(f"   Max loss: {max_accuracy_loss:.3f}%")
    else:
        print(f"\n❌ SIGNIFICANT: > 10% accuracy loss")
        print(f"   Max loss: {max_accuracy_loss:.3f}%")
    
    print(f"\n   Size reduction: {size_reduction:.1f}%")
    print(f"   Compression ratio: {baseline_size/quantized_size:.2f}x")
    
    # Save detailed results
    results = {
        'baseline': {
            'size_mb': baseline_size,
            'metrics': baseline_metrics,
            'format': 'PyTorch FP32'
        },
        'quantized': {
            'size_mb': quantized_size,
            'metrics': quant_metrics,
            'format': 'ONNX INT8'
        },
        'comparison': {
            'size_reduction_percent': size_reduction,
            'compression_ratio': baseline_size / quantized_size,
            'mAP50_delta': delta_map50,
            'mAP50_delta_percent': pct_map50,
            'mAP50-95_delta': delta_map95,
            'mAP50-95_delta_percent': pct_map95,
            'precision_delta': delta_precision,
            'precision_delta_percent': pct_precision,
            'recall_delta': delta_recall,
            'recall_delta_percent': pct_recall,
            'max_accuracy_loss_percent': max_accuracy_loss
        }
    }
    
    # Save to JSON
    output_json = Path('artifacts/optimized_models/quantization_accuracy_impact.json')
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Detailed results saved: {output_json}\n")

if __name__ == '__main__':
    compare_quantized_vs_baseline()
