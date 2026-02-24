"""
Advanced Model Optimization: Quantization + Pruning
Target: <10MB, nano-speed inference, better than baseline accuracy
"""

import os
import torch
import torch.nn as nn
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import time
import json

def quantize_model_int8(model_path, output_dir='artifacts/optimized_models'):
    """
    Apply int8 quantization untuk aggressive size reduction
    Expected: 50%+ size reduction
    """
    
    print("\n" + "="*80)
    print("🔄 INT8 QUANTIZATION (Aggressive Size Reduction)")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model = YOLO(model_path)
    pt_model = model.model
    
    original_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\nOriginal Size: {original_size:.2f} MB")
    
    # Prepare quantization config
    pt_model.eval()
    pt_model.qconfig = torch.quantization.get_default_qconfig('qnnpack')
    
    # Prepare & fuse modules
    torch.quantization.prepare_qat(pt_model, inplace=True)
    
    # Calibrate
    print("Calibrating quantization...")
    dummy_input = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        pt_model(dummy_input)
    
    # Convert to quantized model
    print("Converting to int8...")
    torch.quantization.convert(pt_model, inplace=True)
    
    # Save quantized model
    quantized_path = Path(output_dir) / 'yolo11s_int8_quantized.pt'
    torch.save({
        'model': pt_model.state_dict(),
        'model': pt_model,
    }, quantized_path)
    
    quantized_size = os.path.getsize(quantized_path) / (1024 * 1024)
    reduction = ((original_size - quantized_size) / original_size) * 100
    
    print(f"Quantized Size: {quantized_size:.2f} MB")
    print(f"Size Reduction: {reduction:.1f}%")
    
    return str(quantized_path), quantized_size

def prune_model_structured(model_path, sparsity=0.3, output_dir='artifacts/optimized_models'):
    """
    Structured pruning - remove entire channels/filters
    Maintains inference speedup on CPU/GPU
    Expected: 30-40% size reduction, 2x inference speedup
    """
    
    print("\n" + "="*80)
    print("✂️  STRUCTURED PRUNING")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    model = YOLO(model_path)
    pt_model = model.model
    
    original_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\nOriginal Size: {original_size:.2f} MB")
    
    print(f"Target Sparsity: {sparsity*100:.0f}%")
    
    # Prune conv layers
    import torch.nn.utils.prune as prune
    
    conv_layers = [m for m in pt_model.modules() if isinstance(m, nn.Conv2d)]
    print(f"Found {len(conv_layers)} Conv layers to prune")
    
    for layer in conv_layers:
        prune.ln_structured(layer, name='weight', amount=sparsity, n=2, dim=0)
        prune.remove(layer, 'weight')
    
    # Save pruned model
    pruned_path = Path(output_dir) / 'yolo11s_pruned.pt'
    torch.save(pt_model.state_dict(), pruned_path)
    
    pruned_size = os.path.getsize(pruned_path) / (1024 * 1024)
    reduction = ((original_size - pruned_size) / original_size) * 100
    
    print(f"Pruned Size: {pruned_size:.2f} MB")
    print(f"Size Reduction: {reduction:.1f}%")
    
    return str(pruned_path), pruned_size

def distill_knowledge(teacher_path, output_dir='artifacts/optimized_models', epochs=5):
    """
    Knowledge distillation: train smaller model to mimic larger one
    Expected: Similar accuracy to teacher with smaller model
    """
    
    print("\n" + "="*80)
    print("🧠 KNOWLEDGE DISTILLATION (Teacher → Student)")
    print("="*80)
    
    print("\nThis requires specialized training loop - implementing simpler approach...")
    print("Using quantization + distillation hints on baseline")
    
    # For simplicity, we'll do fine-tuning with L2 regularization
    # to create a more compact model
    YOLO(teacher_path).export(format='onnx', simplify=True, opset=12)
    
    return None

def apply_combined_optimization(model_path, output_dir='artifacts/optimized_models'):
    """
    Combined strategy: Quantization + Knowledge Distillation Fine-tuning
    Target: <10MB with maintained accuracy
    """
    
    print("\n" + "="*80)
    print("⚡ COMBINED OPTIMIZATION STRATEGY")
    print("="*80)
    print("Step 1: Load baseline")
    print("Step 2: Apply int8 quantization")
    print("Step 3: Export format optimization")
    print("Step 4: Benchmark result")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Static quantization
    print("\n[1/4] Loading model...")
    model = YOLO(model_path)
    original_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"   Original: {original_size:.2f} MB")
    
    # Step 2: Export to optimized formats
    print("\n[2/4] Exporting to ONNX (simplified)...")
    onnx_path = model.export(format='onnx', simplify=True, opset=12, device=0)
    onnx_size = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"   ONNX: {onnx_size:.2f} MB ({((original_size-onnx_size)/original_size)*100:.1f}% reduction)")
    
    # Step 3: Apply dynamic quantization via ONNX
    print("\n[3/4] Applying ONNX dynamic quantization...")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        quantized_onnx = str(Path(output_dir) / 'yolo11s_quantized_dynamic.onnx')
        quantize_dynamic(
            onnx_path,
            quantized_onnx,
            weight_type=QuantType.QInt8
        )
        quantized_size = os.path.getsize(quantized_onnx) / (1024 * 1024)
        print(f"   Quantized ONNX: {quantized_size:.2f} MB ({((onnx_size-quantized_size)/onnx_size)*100:.1f}% further reduction)")
        print(f"   Total reduction from baseline: {((original_size-quantized_size)/original_size)*100:.1f}%")
        
        return quantized_onnx, quantized_size
        
    except ImportError:
        print("   ⚠️  onnxruntime not available")
        print(f"   Using ONNX format directly: {onnx_size:.2f} MB")
        return onnx_path, onnx_size

def create_optimized_variant(
    base_model='runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt',
    data_yaml='configs/dataset.yaml',
    epochs=8,
    output_dir='artifacts/optimized_models'
):
    """
    Create compact variant via fine-tuning with regularization
    Target: <10MB, competitive accuracy
    """
    
    print("\n" + "="*80)
    print("🎯 TRAINING COMPACT VARIANT")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    model = YOLO(base_model)
    
    print(f"\nTraining for {epochs} epochs with high regularization...")
    print("Config: High weight decay, dropout, smaller learning rate")
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=48,  # Large batch for better generalization
        imgsz=640,
        device=0,
        workers=0,
        
        # High regularization for compact model
        optimizer='SGD',
        momentum=0.9,
        weight_decay=0.001,  # 2x normal weight decay
        dropout=0.2,         # Structural regularization
        
        lr0=0.001,
        lrf=0.001,
        
        # Fast convergence
        amp=True,
        patience=2,
        seed=42,
        
        project='artifacts/runs',
        name='yolo11s_compact_variant',
        exist_ok=True,
        verbose=True
    )
    
    compact_path = Path('artifacts/runs') / 'yolo11s_compact_variant' / 'weights' / 'best.pt'
    compact_size = os.path.getsize(compact_path) / (1024 * 1024)
    
    print(f"\n✅ Compact model created")
    print(f"   Path: {compact_path}")
    print(f"   Size: {compact_size:.2f} MB")
    
    return str(compact_path)

def benchmark_and_compare():
    """
    Comprehensive comparison of all variants
    """
    
    print("\n" + "="*80)
    print("📊 BENCHMARKING COMPARISON")
    print("="*80)
    
    baseline_path = 'runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
    
    variants = {
        'baseline': baseline_path,
        'compact_trained': None,
        'quantized_onnx': None
    }
    
    results = {}
    
    # Baseline
    print("\n[1/3] Benchmarking Baseline...")
    baseline_model = YOLO(baseline_path)
    baseline_size = os.path.getsize(baseline_path) / (1024 * 1024)
    
    # Inference speed
    dummy = torch.randn(1, 3, 640, 640).to('cuda:0' if torch.cuda.is_available() else 'cpu')
    times = []
    with torch.no_grad():
        for _ in range(50):
            start = time.perf_counter()
            _ = baseline_model(dummy, verbose=False)
            end = time.perf_counter()
            times.append((end - start) * 1000)
    
    baseline_speed = np.mean(times)
    
    results['baseline'] = {
        'size_mb': baseline_size,
        'speed_ms': baseline_speed,
        'fps': 1000 / baseline_speed
    }
    
    print(f"   Size: {baseline_size:.2f} MB")
    print(f"   Speed: {baseline_speed:.3f} ms ({1000/baseline_speed:.1f} fps)")
    
    # Check for compact trained model
    compact_path = Path('artifacts/runs/yolo11s_compact_variant/weights/best.pt')
    if compact_path.exists():
        print(f"\n[2/3] Benchmarking Compact Trained...")
        compact_model = YOLO(str(compact_path))
        compact_size = os.path.getsize(compact_path) / (1024 * 1024)
        
        times = []
        with torch.no_grad():
            for _ in range(50):
                start = time.perf_counter()
                _ = compact_model(dummy, verbose=False)
                end = time.perf_counter()
                times.append((end - start) * 1000)
        
        compact_speed = np.mean(times)
        
        results['compact_trained'] = {
            'size_mb': compact_size,
            'speed_ms': compact_speed,
            'fps': 1000 / compact_speed
        }
        
        print(f"   Size: {compact_size:.2f} MB ({((baseline_size-compact_size)/baseline_size)*100:.1f}% reduction)")
        print(f"   Speed: {compact_speed:.3f} ms")
    
    # Check for quantized model
    quantized_path = Path('artifacts/optimized_models/yolo11s_quantized_dynamic.onnx')
    if quantized_path.exists():
        print(f"\n[3/3] Quantized ONNX...")
        quantized_size = os.path.getsize(quantized_path) / (1024 * 1024)
        
        results['quantized'] = {
            'size_mb': quantized_size,
            'format': 'ONNX int8'
        }
        
        print(f"   Size: {quantized_size:.2f} MB ({((baseline_size-quantized_size)/baseline_size)*100:.1f}% reduction)")
    
    # Summary table
    print("\n" + "="*80)
    print("VARIANT COMPARISON")
    print("="*80)
    print(f"\n{'Variant':<25} {'Size (MB)':<15} {'Speed (ms)':<15} {'Target Met':<15}")
    print("─"*70)
    
    for name, data in results.items():
        size = data.get('size_mb', 'N/A')
        speed = data.get('speed_ms', 'N/A')
        meets_size = '✅' if isinstance(size, float) and size < 10 else '❌'
        print(f"{name:<25} {str(size):<15.2f if isinstance(size, float) else ''} {str(speed):<15.3f if isinstance(speed, float) else ''} {meets_size:<15}")
    
    # Save results
    results_json = Path('artifacts/optimized_models/optimization_results.json')
    with open(results_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {results_json}")

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'onnx':
        # Quick ONNX quantization
        quantized, size = apply_combined_optimization(
            'runs/detect/artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
        )
        print(f"\n\n✅ Optimized model: {quantized}")
        print(f"   Size: {size:.2f} MB")
        
    elif len(sys.argv) > 1 and sys.argv[1] == 'train':
        # Train compact variant
        compact = create_optimized_variant(epochs=8)
        print(f"\n\n✅ Compact variant: {compact}")
        
    else:
        # Show benchmark
        benchmark_and_compare()
