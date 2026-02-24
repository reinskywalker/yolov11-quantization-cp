"""
Optimized YOLOv11 Training Configuration for Fast Iteration
Designed for systems with all apps closed for maximum resource availability
"""

import os
import torch
from ultralytics import YOLO
from datetime import datetime

def get_optimal_batch_size():
    """
    Auto-detect optimal batch size based on available GPU memory
    """
    if not torch.cuda.is_available():
        return 8
    
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
    
    # Rule of thumb: 1GB per 8-16 batch size
    if total_memory >= 24:
        return 64  # H100, A100
    elif total_memory >= 16:
        return 48  # RTX 3090
    elif total_memory >= 12:
        return 32  # RTX 4090, RTX 3060 Ti
    elif total_memory >= 8:
        return 24  # RTX 3070, RTX 4070
    elif total_memory >= 6:
        return 16  # RTX 3060, RTX 4060
    else:
        return 8

def train_fast_iteration(
    data_yaml='configs/dataset.yaml',
    base_model='artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt',
    epochs=15,  # Reduced from 25
    project='artifacts/runs',
    name='yolo11s_fast_optimized',
    device=0
):
    """
    Fast training iteration with optimizations:
    - Larger batch size (using auto-detection)
    - Fewer epochs
    - Mixed precision training (AMP)
    - Optimized learning rate schedule
    - Better hardware utilization
    """
    
    print("\n" + "="*70)
    print("OPTIMIZED YOLOV11 TRAINING - FAST ITERATION MODE")
    print("="*70)
    
    # Check available GPU memory
    if torch.cuda.is_available():
        gpu_info = torch.cuda.get_device_properties(0)
        memory_gb = gpu_info.total_memory / (1024**3)
        print(f"\n🖥️  GPU: {gpu_info.name}")
        print(f"   Memory: {memory_gb:.2f}GB")
    else:
        print("\n⚠️  GPU not available, using CPU (will be slow!)")
    
    # Auto-detect batch size
    optimal_batch = get_optimal_batch_size()
    print(f"   Optimal Batch Size: {optimal_batch}")
    
    # Load model
    model = YOLO(base_model)
    
    # Optimized training config
    print(f"\n📋 Training Configuration:")
    print(f"   Model: {base_model}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch Size: {optimal_batch}")
    print(f"   Image Size: 640x640")
    print(f"   Optimizer: SGD with momentum")
    print(f"   Mixed Precision (AMP): Enabled")
    print(f"   Device: cuda:{device}")
    
    start_time = datetime.now()
    
    # Run training with optimizations
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=optimal_batch,
        imgsz=640,
        device=device,
        workers=0,
        
        # Optimizer settings
        optimizer='SGD',
        momentum=0.937,
        weight_decay=0.0005,
        
        # Learning rate schedule
        lr0=0.001,  # Initial LR
        lrf=0.01,   # Final LR ratio
        
        # Augmentation (balanced for speed)
        augment=True,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        translate=0.1,
        scale=0.5,
        
        # Early stopping
        patience=5,
        
        # Performance
        amp=True,  # Automatic Mixed Precision
        deterministic=True,
        seed=42,
        
        # Logging
        project=project,
        name=name,
        exist_ok=True,
        verbose=True,
        save_period=5,  # Save every 5 epochs
    )
    
    end_time = datetime.now()
    elapsed = (end_time - start_time).total_seconds() / 3600
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETED")
    print("="*70)
    print(f"Total Time: {elapsed:.2f} hours")
    print(f"Time per Epoch: {elapsed/epochs:.2f} hours")
    print(f"Results: {results}")
    
    return results

def compare_training_speeds():
    """
    Compare different batch sizes and image sizes for speed benchmark
    """
    print("\n" + "#"*70)
    print("# TRAINING SPEED BENCHMARK")
    print("#"*70)
    
    configs = [
        {'batch': 8, 'imgsz': 640, 'name': 'small_batch'},
        {'batch': 16, 'imgsz': 640, 'name': 'medium_batch'},
        {'batch': 32, 'imgsz': 640, 'name': 'large_batch'},
    ]
    
    data_yaml = 'configs/dataset.yaml'
    model_path = 'artifacts/runs/yolo11s_combined_final_retry_ok/weights/best.pt'
    
    results = []
    
    for config in configs:
        print(f"\n🏃 Testing: Batch={config['batch']}, ImgSize={config['imgsz']}")
        
        model = YOLO(model_path)
        
        start = datetime.now()
        
        # Train for 1 epoch to measure speed
        result = model.train(
            data=data_yaml,
            epochs=1,
            batch=config['batch'],
            imgsz=config['imgsz'],
            device=0,
            workers=0,
            amp=True,
            verbose=False,
            project='artifacts/speed_benchmark',
            name=config['name'],
            exist_ok=True
        )
        
        elapsed = (datetime.now() - start).total_seconds() / 60
        
        print(f"   ✅ Completed in {elapsed:.2f} minutes")
        results.append({
            'config': config,
            'time_minutes': elapsed
        })
    
    print("\n" + "#"*70)
    print("# SPEED BENCHMARK RESULTS")
    print("#"*70)
    for r in results:
        print(f"Batch={r['config']['batch']}: {r['time_minutes']:.2f} min/epoch")
    
    return results

if __name__ == '__main__':
    # Option 1: Fast optimized training
    print("Starting optimized training...")
    train_fast_iteration(
        epochs=15,  # Reduced from 25
        name='yolo11s_fast_optimized_v2'
    )
    
    # Option 2: Speed benchmark (uncomment to run)
    # compare_training_speeds()
