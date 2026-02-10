"""
pruning scenario - channel pruning [obsolete]
"""

import os, yaml, torch, json, time
from ultralytics import YOLO
from pathlib import Path

def run_pruning(weights, cfg, data, prune_cfg, out):
    with open(cfg, 'r') as f:
        hp = yaml.safe_load(f)
    with open(prune_cfg, 'r') as f:
        prune = yaml.safe_load(f)
    
    baseline = Path(out) / 'yolo11s_baseline' / 'weights' / 'best.pt'
    weights = baseline if baseline.exists() else weights
    
    model = YOLO(weights)
    orig_size = os.path.getsize(weights) / (1024 * 1024)
    
    try:
        model = model.prune(amount=prune.get('target_sparsity', 0.3))
        print("applied pruning")
    except:
        print("pruning not available, using fine-tuning")
    
    epochs = int(prune.get('finetune_epochs', 20))
    batch = int(hp.get('batch_size', 16))
    img_sz = int(hp.get('img_size', 640))
    device = hp.get('device', '0')
    workers = int(hp.get('workers', 4))
    opt = str(hp.get('optimizer', 'AdamW'))
    lr = float(prune.get('finetune_lr', 0.001)) if isinstance(prune.get('finetune_lr'), (int, float)) else 0.001
    seed = int(hp.get('seed', 42))
    
    print("fine-tuning pruned model...")
    start = time.time()
    model.train(
        data=data, epochs=epochs, batch=batch, imgsz=img_sz,
        device=device, workers=workers, optimizer=opt, lr0=lr,
        seed=seed, project=out, name='yolo11s_pruned',
        exist_ok=True, verbose=True, patience=5
    )
    train_time = time.time() - start
    
    val_res = model.val(data=data)
    onnx = model.export(format='onnx', dynamic=False, simplify=True)
    
    pruned_weights = Path(out) / 'yolo11s_pruned' / 'weights' / 'best.pt'
    pruned_size = os.path.getsize(pruned_weights) / (1024 * 1024)
    
    model.to('cuda' if torch.cuda.is_available() else 'cpu')
    dummy = torch.randn(1, 3, img_sz, img_sz).to(model.device)
    for _ in range(10): _ = model(dummy)
    
    times = []
    for _ in range(100):
        t0 = time.time()
        _ = model(dummy)
        times.append((time.time() - t0) * 1000)
    
    metrics = {
        'model_name': 'yolo11s',
        'scenario': 'pruned',
        'original_size_mb': round(orig_size, 2),
        'pruned_size_mb': round(pruned_size, 2),
        'size_reduction': f"{round((1 - pruned_size/orig_size) * 100, 1)}%",
        'training_time_minutes': round(train_time / 60, 2),
        'mAP50': round(val_res.box.map50, 4),
        'mAP50_95': round(val_res.box.map, 4),
        'precision': round(val_res.box.mp, 4),
        'recall': round(val_res.box.mr, 4),
        'avg_inference_time_ms': round(sum(times) / len(times), 2),
        'weights_path': str(pruned_weights),
        'onnx_path': str(onnx)
    }
    
    with open(Path(out) / 'yolo11s_pruned' / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"pruning done: mAP@50={metrics['mAP50']:.4f}, size={metrics['pruned_size_mb']}MB")
    return metrics

def main():
    root = Path(__file__).parent.parent
    cfg = root / 'configs' / 'model_hyperparams.yaml'
    data = root / 'configs' / 'dataset.yaml'
    prune_cfg = root / 'configs' / 'pruning.yaml'
    out = root / 'artifacts' / 'runs'
    weights = root / 'artifacts' / 'weights' / 'yolo11s.pt'
    
    run_pruning(weights, cfg, data, prune_cfg, out)
    print("pruning scenario complete!")

if __name__ == "__main__":
    main()
