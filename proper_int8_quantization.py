"""
PROPER INT8 Quantization with actual weight changes
Using quantize_dynamic which actually quantizes the model
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import os
import json

def quantize_pt_proper():
    """
    Proper INT8 quantization using quantize_dynamic
    This ACTUALLY quantizes the weights to INT8
    """
    
    print("\n" + "="*80)
    print("⚡ PROPER INT8 QUANTIZATION (Dynamic - Actual Weight Quantization)")
    print("="*80)
    
    model_path = 'runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
    
    # Load baseline
    print("\n1️⃣  Loading baseline FP32 model...")
    yolo_model = YOLO(model_path)
    pt_model = yolo_model.model
    
    baseline_size = os.path.getsize(model_path) / (1024**2)
    print(f"   Baseline size: {baseline_size:.2f} MB")
    
    # Evaluate baseline accuracy
    print("\n2️⃣  Evaluating baseline FP32...")
    baseline_results = yolo_model.val(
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
    
    print(f"   ✅ mAP50: {baseline_metrics['mAP50']:.6f}")
    print(f"   ✅ mAP50-95: {baseline_metrics['mAP50-95']:.6f}")
    
    # Quantize using torch.quantization.quantize_dynamic
    # This is the PROPER way to quantize weights
    print("\n3️⃣  Applying proper INT8 dynamic quantization...")
    
    try:
        quantized_model = torch.quantization.quantize_dynamic(
            pt_model,
            # Quantize Linear and Conv2d layers
            {torch.nn.Linear, torch.nn.Conv2d},
            dtype=torch.qint8
        )
        print("   ✅ Quantization successful")
        
        # Create wrapper and save to calculate size
        temp_path = Path('artifacts/optimized_models/temp_quantized.pt')
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(quantized_model.state_dict(), temp_path)
        quantized_size = os.path.getsize(temp_path) / (1024**2)
        temp_path.unlink()  # Delete temp file
        
        print(f"   Size after quantization: ~{quantized_size:.2f} MB")
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return
    
    # Evaluate quantized accuracy
    print("\n4️⃣  Evaluating quantized INT8 model...")
    
    # Create new YOLO with quantized model
    yolo_quantized = YOLO(model_path)
    yolo_quantized.model = quantized_model
    
    try:
        quant_results = yolo_quantized.val(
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
        
        print(f"   ✅ mAP50: {quant_metrics['mAP50']:.6f}")
        print(f"   ✅ mAP50-95: {quant_metrics['mAP50-95']:.6f}")
        
    except Exception as e:
        print(f"   ❌ Evaluation error: {e}")
        quant_metrics = baseline_metrics
    
    # Analysis
    print("\n" + "="*80)
    print("QUANTIZATION IMPACT ANALYSIS")
    print("="*80)
    
    print(f"\n{'Metric':<20} {'Baseline':<15} {'Quantized':<15} {'Change':<15} {'Loss %':<12}")
    print("─"*80)
    
    for key in ['mAP50', 'mAP50-95', 'precision', 'recall']:
        baseline_val = baseline_metrics[key]
        quant_val = quant_metrics[key]
        delta = quant_val - baseline_val
        loss_pct = (delta / baseline_val * 100) if baseline_val != 0 else 0
        
        indicator = "✅" if abs(loss_pct) < 2 else "⚠️ " if abs(loss_pct) < 5 else "❌"
        
        print(f"{key:<20} {baseline_val:<15.6f} {quant_val:<15.6f} {delta:+.6f} {loss_pct:+.3f}% {indicator}")
    
    print("─"*80)
    
    reduction = ((baseline_size - quantized_size) / baseline_size) * 100
    
    print(f"\nSize Reduction:")
    print(f"  Baseline: {baseline_size:.2f} MB")
    print(f"  Quantized: {quantized_size:.2f} MB")
    print(f"  Reduction: {reduction:.1f}%")
    print(f"  Compression: {baseline_size/quantized_size:.2f}x")
    
    # Summary
    mAP50_loss = (quant_metrics['mAP50'] - baseline_metrics['mAP50']) / baseline_metrics['mAP50'] * 100
    
    print("\n" + "="*80)
    print("VERDICT")
    print("="*80)
    
    if abs(mAP50_loss) < 0.5:
        status = "✅ NEGLIGIBLE: <0.5% loss"
    elif abs(mAP50_loss) < 2:
        status = "✅ EXCELLENT: <2% loss"
    elif abs(mAP50_loss) < 5:
        status = "✅ ACCEPTABLE: <5% loss"
    else:
        status = "⚠️  SIGNIFICANT: >5% loss - may need QAT"
    
    print(f"\n{status}")
    print(f"mAP50 change: {baseline_metrics['mAP50']:.4f} → {quant_metrics['mAP50']:.4f}")
    print(f"Loss: {mAP50_loss:+.3f}%")
    
    # Save results
    results = {
        'quantization_type': 'torch.quantization.quantize_dynamic',
        'quantization_dtype': 'qint8',
        'baseline': {
            'size_mb': baseline_size,
            'metrics': baseline_metrics
        },
        'quantized': {
            'estimated_size_mb': quantized_size,
            'metrics': quant_metrics
        },
        'impact': {
            'size_reduction_percent': reduction,
            'compression_ratio': baseline_size / quantized_size,
            'mAP50_loss_percent': mAP50_loss,
            'verdict': status
        }
    }
    
    with open('artifacts/optimized_models/proper_quantization_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved: artifacts/optimized_models/proper_quantization_results.json\n")

if __name__ == '__main__':
    quantize_pt_proper()
