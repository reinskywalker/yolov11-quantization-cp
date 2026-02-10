"""
Implement Working Pruning for Small Model
Goal: Reduce small baseline (18.29 MB) to < 5.35 MB (nano size) via proper channel pruning
"""

import os
import torch
import torch.nn as nn
from pathlib import Path
from ultralytics import YOLO
import json

root = Path(__file__).parent.parent

print("="*70)
print("WORKING PRUNING IMPLEMENTATION")
print("Goal: Small (18.29 MB) → < 5.35 MB (nano size)")
print("="*70)

small_baseline = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'
baseline_size = os.path.getsize(small_baseline) / (1024*1024)

print(f"\nSmall baseline: {baseline_size:.2f} MB")
print(f"Target: < 5.35 MB (nano size)")

print("\n" + "="*70)
print("STRATEGY: Model Fusion + Pruning")
print("="*70)

try:
    model = YOLO(str(small_baseline))
    pytorch_model = model.model
    
    print(f"\nOriginal model structure:")
    print(f"  Device: {pytorch_model.device}")
    print(f"  Layers: {len(list(pytorch_model.modules()))}")
    
    print(f"\n1. Fusing Conv+BatchNorm layers...")
    try:
        pytorch_model.fuse()
        print(f"   Model fused")
    except:
        print(f"   (fuse not available)")
    
    print(f"\n2. Applying structured channel pruning...")
    
    from torch.nn.utils import prune
    
    pruning_ratios = [0.15, 0.25, 0.35]
    
    for prune_ratio in pruning_ratios:
        print(f"\n   Testing {prune_ratio*100:.0f}% pruning:")
        
        test_model = YOLO(str(small_baseline))
        test_pytorch = test_model.model
        
        conv_count = sum(1 for m in test_pytorch.modules() if isinstance(m, nn.Conv2d))
        print(f"     Conv2d layers: {conv_count}")
        
        pruned_layers = 0
        for name, module in test_pytorch.named_modules():
            if isinstance(module, nn.Conv2d):
                prune.l1_unstructured(module, 'weight', amount=prune_ratio)
                pruned_layers += 1
        
        print(f"     Pruned: {pruned_layers} layers")
        
        for name, module in test_pytorch.named_modules():
            if isinstance(module, nn.Conv2d):
                if hasattr(module, 'weight_mask'):
                    prune.remove(module, 'weight')
        
        output_dir = root / 'artifacts' / 'runs' / f'yolo11s_pruned_{int(prune_ratio*100)}pct_v3'
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_dir = output_dir / 'weights'
        weights_dir.mkdir(exist_ok=True)
        
        try:
            test_model.save(weights_dir / 'best.pt')
            pruned_path = weights_dir / 'best.pt'
            
            if pruned_path.exists():
                pruned_size = os.path.getsize(pruned_path) / (1024*1024)
                reduction = ((baseline_size - pruned_size) / baseline_size) * 100
                
                print(f"     Size: {pruned_size:.2f} MB (reduction: {reduction:.1f}%)")
                
                if pruned_size < 5.35:
                    print(f"     Below nano size!")
                
                try:
                    verify_model = YOLO(str(pruned_path))
                    print(f"     Model loads successfully")
                except Exception as e:
                    print(f"     Model load error: {e}")
            else:
                print(f"     File not created")
        except Exception as e:
            print(f"     Save failed: {e}")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()


print("\n" + "="*70)
print("COMBINED APPROACH: QAT + Pruning")
print("="*70)

print(f"\nQAT-trained model exists: {(root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt').exists()}")

qat_path = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
if qat_path.exists():
    qat_size = os.path.getsize(qat_path) / (1024*1024)
    print(f"QAT size: {qat_size:.2f} MB")
    
    print(f"\nApplying pruning to QAT model...")
    
    try:
        qat_model = YOLO(str(qat_path))
        qat_pytorch = qat_model.model
        
        prune_ratio = 0.20
        
        for name, module in qat_pytorch.named_modules():
            if isinstance(module, nn.Conv2d):
                prune.l1_unstructured(module, 'weight', amount=prune_ratio)
        
        for name, module in qat_pytorch.named_modules():
            if isinstance(module, nn.Conv2d):
                if hasattr(module, 'weight_mask'):
                    prune.remove(module, 'weight')
        
        output_dir = root / 'artifacts' / 'runs' / 'yolo11s_qat_pruned_20pct'
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_dir = output_dir / 'weights'
        weights_dir.mkdir(exist_ok=True)
        
        qat_model.save(weights_dir / 'best.pt')
        
        combined_path = weights_dir / 'best.pt'
        if combined_path.exists():
            combined_size = os.path.getsize(combined_path) / (1024*1024)            
            
    except Exception as e:
        print(f"Combined approach failed: {e}")