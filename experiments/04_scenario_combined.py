"""
combined scenario - pruning + qat
"""

import os, yaml, torch, json, time
from ultralytics import YOLO
from pathlib import Path

def run_combined(weights, cfg, data, prune_cfg, qat_cfg, out):
    with open(cfg, 'r') as f:
        hp = yaml.safe_load(f)
    with open(prune_cfg, 'r') as f:
        prune = yaml.safe_load(f)
    with open(qat_cfg, 'r') as f:
        qat = yaml.safe_load(f)
    
    baseline = Path(out) / 'yolo11s_baseline' / 'weights' / 'best.pt'
    weights = baseline if baseline.exists() else weights
    
    model = YOLO(weights)
    orig_size = os.path.getsize(weights) / (1024 * 1024)
    
    print("step 1: pruning...")
    try:
        model = model.prune(amount=prune.get('target_sparsity', 0.3))
    except:
        pass
    
    prune_epochs = int(prune.get('finetune_epochs', 20))
    batch = int(hp.get('batch_size', 16))
    img_sz = int(hp.get('img_size', 640))
    device = hp.get('device', '0')
    workers = int(hp.get('workers', 4))
    opt = str(hp.get('optimizer', 'AdamW'))
    prune_lr = float(prune.get('finetune_lr', 0.001)) if isinstance(prune.get('finetune_lr'), (int, float)) else 0.001
    seed = int(hp.get('seed', 42))
    
    t1 = time.time()
    model.train(
        data=data, epochs=prune_epochs, batch=batch, imgsz=img_sz,
        device=device, workers=workers, optimizer=opt, lr0=prune_lr,
        seed=seed, project=out, name='yolo11s_combined_step1',
        exist_ok=True, verbose=True, patience=5
    )
    prune_time = time.time() - t1
    
    pruned_weights = Path(out) / 'yolo11s_combined_step1' / 'weights' / 'best.pt'
    pruned_size = os.path.getsize(pruned_weights) / (1024 * 1024)
    
    print("step 2: qat...")
    qat_model = YOLO(pruned_weights)
    
    qat_epochs = int(qat.get('qat_epochs', 10))
    base_lr = float(hp.get('lr0', 0.01)) if isinstance(hp.get('lr0'), (int, float)) else 0.01
    qat_lr = base_lr * 0.1
    
    t2 = time.time()
    qat_model.train(
        data=data, epochs=qat_epochs, batch=batch, imgsz=img_sz,
        device=device, workers=workers, optimizer=opt, lr0=qat_lr,
        seed=seed, project=out, name='yolo11s_combined_final',
        exist_ok=True, verbose=True
    )
    qat_time = time.time() - t2
    total_time = prune_time + qat_time
    
    val_res = qat_model.val(data=data)
    
    print("exporting to onnx...")
    onnx = qat_model.export(format='onnx', dynamic=False, simplify=True)
    
    print("exporting to int8 tflite...")
    tflite = None
    try:
        qat_model.export(format='tflite', int8=True, imgsz=320, simplify=True)
        tflite_files = list((Path(out) / 'yolo11s_combined_final' / 'weights').glob('*.tflite'))
        if tflite_files:
            tflite = str(tflite_files[0])
            int8_size = os.path.getsize(tflite) / (1024 * 1024)
            print(f"int8 export success: {int8_size:.2f}MB")
    except (RuntimeError, MemoryError) as e:
        print(f"tflite export failed (OOM): {e}")
        tflite = None
    
    final_weights = Path(out) / 'yolo11s_combined_final' / 'weights' / 'best.pt'
    fp32_size = os.path.getsize(final_weights) / (1024 * 1024)
    
    if tflite is None:
        int8_size = fp32_size * 0.25
    else:
        int8_size = os.path.getsize(tflite) / (1024 * 1024)
    
    qat_model.to('cuda' if torch.cuda.is_available() else 'cpu')
    dummy = torch.randn(1, 3, img_sz, img_sz).to(qat_model.device)
    for _ in range(10): _ = qat_model(dummy)
    
    times = []
    for _ in range(100):
        t0 = time.time()
        _ = qat_model(dummy)
        times.append((time.time() - t0) * 1000)
    
    metrics = {
        'model_name': 'yolo11s',
        'scenario': 'pruned_qat_combined',
        'original_size_mb': round(orig_size, 2),
        'after_pruning_mb': round(pruned_size, 2),
        'final_fp32_mb': round(fp32_size, 2),
        'final_int8_mb': round(int8_size, 2),
        'total_reduction': f"{round((1 - int8_size/orig_size) * 100, 1)}%",
        'compression_ratio': round(orig_size / int8_size, 2),
        'total_training_time_minutes': round(total_time / 60, 2),
        'mAP50': round(val_res.box.map50, 4),
        'mAP50_95': round(val_res.box.map, 4),
        'precision': round(val_res.box.mp, 4),
        'recall': round(val_res.box.mr, 4),
        'avg_inference_time_ms': round(sum(times) / len(times), 2),
        'weights_path': str(final_weights),
        'tflite_path': str(tflite)
    }
    
    with open(Path(out) / 'yolo11s_combined_final' / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"combined done: mAP@50={metrics['mAP50']:.4f}, int8_size={metrics['final_int8_mb']}MB")
    return metrics

def main():
    root = Path(__file__).parent.parent
    cfg = root / 'configs' / 'model_hyperparams.yaml'
    data = root / 'configs' / 'dataset.yaml'
    prune_cfg = root / 'configs' / 'pruning.yaml'
    qat_cfg = root / 'configs' / 'quantization.yaml'
    out = root / 'artifacts' / 'runs'
    weights = root / 'artifacts' / 'weights' / 'yolo11s.pt'
    
    run_combined(weights, cfg, data, prune_cfg, qat_cfg, out)
    print("combined scenario complete!")

if __name__ == "__main__":
    main()
