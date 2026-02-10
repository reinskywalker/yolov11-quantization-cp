"""
Fix: QAT precision improvement + working pruning implementation
"""

import os
import torch
import time
from pathlib import Path
from ultralytics import YOLO
import json

root = Path(__file__).parent.parent

print("="*70)
print("FIX 1: Improve QAT Precision (Low Detection Count)")
print("="*70)

qat_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
data_yaml = root / 'configs' / 'dataset.yaml'

print("\nCurrent QAT status:")
print(f"  Model: {qat_pt}")
print(f"  Size: {os.path.getsize(qat_pt) / (1024*1024):.2f} MB")
print(f"  Detection performance: 6 objects (vs nano 15)")

print("\nStrategy: Fine-tune QAT for 10 more epochs to improve precision")

model = YOLO(str(qat_pt))
print("\nFine-tuning QAT model...")

try:
    results = model.train(
        data=str(data_yaml),
        epochs=10,
        imgsz=640,
        batch=16,
        device='0',
        patience=3,
        project=root / 'artifacts' / 'runs',
        name='yolo11s_qat_finetuned',
        exist_ok=True,
        verbose=False
    )
    
    print("Fine-tuning complete")
    
    finetuned_pt = root / 'artifacts' / 'runs' / 'yolo11s_qat_finetuned' / 'weights' / 'best.pt'
    if finetuned_pt.exists():
        print(f"   New model: {finetuned_pt}")
        print(f"   Size: {os.path.getsize(finetuned_pt) / (1024*1024):.2f} MB")
except Exception as e:
    print(f"Fine-tuning failed: {e}")
    print("   Will use original QAT model")

print("\n" + "="*70)
print("FIX 2: Implement Working Structural Pruning")
print("="*70)

small_baseline = root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt'

print(f"\nLoading small baseline: {small_baseline}")
baseline_size = os.path.getsize(small_baseline) / (1024*1024)
print(f"Original size: {baseline_size:.2f} MB")

print("\nExamining checkpoint structure...")
checkpoint = torch.load(small_baseline, map_location='cpu')
print(f"Checkpoint keys: {checkpoint.keys()}")

if 'model' in checkpoint:
    model_state = checkpoint['model']
    print(f"Model state type: {type(model_state)}")
    
    if isinstance(model_state, dict):
        param_count = sum(1 for k in model_state.keys() if 'weight' in k)
        print(f"Number of weight layers: {param_count}")

print("\nTrying Ultralytics native pruning...")

try:
    model = YOLO(str(small_baseline))
    
    if hasattr(model, 'prune'):
        print("Model has .prune() method")
        
        sparsity_levels = [0.1, 0.2, 0.3]
        pruning_results = {}
        
        for sparsity in sparsity_levels:
            print(f"\n  Testing {sparsity*100:.0f}% sparsity...")
            
            test_model = YOLO(str(small_baseline))
            
            try:
                test_model.prune(sparsity=sparsity)
                
                output_dir = root / 'artifacts' / 'runs' / f'yolo11s_pruned_{int(sparsity*100)}pct_v2'
                output_dir.mkdir(parents=True, exist_ok=True)
                weights_dir = output_dir / 'weights'
                weights_dir.mkdir(exist_ok=True)
                
                pruned_path = weights_dir / 'best.pt'
                test_model.save(pruned_path)
                
                pruned_size = os.path.getsize(pruned_path) / (1024*1024)
                reduction = ((baseline_size - pruned_size) / baseline_size) * 100
                
                print(f"    ✓ Saved: {pruned_path}")
                print(f"    Size: {pruned_size:.2f} MB (reduction: {reduction:.1f}%)")
                
                pruning_results[sparsity] = {
                    'size_mb': pruned_size,
                    'reduction_pct': reduction,
                    'path': str(pruned_path)
                }
                
            except Exception as e:
                print(f"    ✗ Failed: {e}")
    else:
        from torch.nn.utils import prune
        
        pytorch_model = model.model
        sparsity = 0.2
        
        print(f"\nApplying {sparsity*100:.0f}% magnitude pruning...")
        
        pruned_count = 0
        for name, module in pytorch_model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                prune.l1_unstructured(module, name='weight', amount=sparsity)
                pruned_count += 1
        
        print(f"Pruned {pruned_count} Conv2d layers")
        
        for name, module in pytorch_model.named_modules():
            if hasattr(module, 'weight_mask'):
                prune.remove(module, 'weight')
        
        output_dir = root / 'artifacts' / 'runs' / f'yolo11s_pruned_20pct_v2'
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_dir = output_dir / 'weights'
        weights_dir.mkdir(exist_ok=True)
        
        pruned_path = weights_dir / 'best.pt'
        
        pruned_ckpt = {
            'model': pytorch_model.state_dict(),
            'train_args': model.ckpt.get('train_args', model.ckpt.get('args', {})),
            'epoch': model.ckpt.get('epoch', 0),
            'updates': model.ckpt.get('updates', 0),
            'optimizer_state': model.ckpt.get('optimizer_state', None),
        }
        
        torch.save(pruned_ckpt, pruned_path)
        
        pruned_size = os.path.getsize(pruned_path) / (1024*1024)
        reduction = ((baseline_size - pruned_size) / baseline_size) * 100
        
        print(f"✓ Saved: {pruned_path}")
        print(f"  Size: {pruned_size:.2f} MB (reduction: {reduction:.1f}%)")
        try:
            test_load = YOLO(str(pruned_path))
            print(f"✓ Model loads successfully")
        except Exception as e:
            print(f"⚠️ Model load error: {e}")

except Exception as e:
    print(f"Pruning failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("="*70)