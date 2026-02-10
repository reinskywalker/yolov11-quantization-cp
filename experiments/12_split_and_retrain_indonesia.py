"""
split labeled indonesia images into train/val and retrain models
"""

import os
import shutil
import random
from pathlib import Path
from ultralytics import YOLO
import yaml

def split_data():
    """split labeled images into train (80%) and val (20%)"""
    root = Path(__file__).parent.parent
    labels_dir = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'labels'
    images_dir = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'images'
    
    train_images = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'train' / 'images'
    train_labels = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'train' / 'labels'
    val_images = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'val' / 'images'
    val_labels = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'val' / 'labels'
    
    train_images.mkdir(parents=True, exist_ok=True)
    train_labels.mkdir(parents=True, exist_ok=True)
    val_images.mkdir(parents=True, exist_ok=True)
    val_labels.mkdir(parents=True, exist_ok=True)
    
    txt_files = list(labels_dir.glob('Indonesia_*.txt'))
    
    print(f"found {len(txt_files)} labeled Indonesia images")
    
    if len(txt_files) == 0:
        print("[error] no Indonesia labels found")
        return 0
    
    random.seed(42)
    random.shuffle(txt_files)
    
    split_idx = int(len(txt_files) * 0.8)
    train_files = txt_files[:split_idx]
    val_files = txt_files[split_idx:]
    
    print(f"splitting: {len(train_files)} → train, {len(val_files)} → val")
    
    for txt_file in train_files:
        img_file = images_dir / f"{txt_file.stem}.jpg"
        if img_file.exists():
            shutil.copy2(img_file, train_images / img_file.name)
            shutil.copy2(txt_file, train_labels / txt_file.name)
    
    for txt_file in val_files:
        img_file = images_dir / f"{txt_file.stem}.jpg"
        if img_file.exists():
            shutil.copy2(img_file, val_images / img_file.name)
            shutil.copy2(txt_file, val_labels / txt_file.name)
    
    print(f"[ok] train: {len(list(train_images.glob('*')))} images")
    print(f"[ok] val: {len(list(val_images.glob('*')))} images")
    
    return len(train_files) + len(val_files)

def retrain_models():
    """retrain baseline and qat models with indonesia data"""
    root = Path(__file__).parent.parent
    data_yaml = root / 'configs' / 'dataset.yaml'
    
    print(f"\n{'='*60}")
    print("RETRAINING MODELS WITH INDONESIA DATA")
    print(f"{'='*60}\n")
    
    scenarios = [
        ('nano_indonesia', root / 'artifacts' / 'runs' / 'yolo11n_baseline' / 'weights' / 'best.pt', 50),
        ('small_indonesia', root / 'artifacts' / 'runs' / 'yolo11s_baseline' / 'weights' / 'best.pt', 50),
        ('small_qat_indonesia', root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt', 10),
    ]
    
    for scenario_name, base_model, epochs in scenarios:
        if not base_model.exists():
            print(f"[skip] {scenario_name}: base model not found")
            continue
        
        print(f"\ntraining {scenario_name}...")
        print(f"  base model: {base_model.name}")
        print(f"  epochs: {epochs}")
        print(f"  dataset: {data_yaml}")
        
        output_dir = root / 'artifacts' / 'runs' / f'{scenario_name}_retrained'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        model = YOLO(str(base_model))
        
        try:
            results = model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=640,
                batch=16,
                device=0,
                project=str(root / 'artifacts' / 'runs'),
                name=f'{scenario_name}_retrained',
                patience=10,
                save=True,
                verbose=True
            )
            
            print(f"[ok] {scenario_name} training complete")
            
        except Exception as e:
            print(f"[error] {scenario_name} training failed: {str(e)}")

def main():
    print("="*60)
    print("PREPARE DATA FOR RETRAINING")
    print("="*60)
    
    total = split_data()
    
    if total == 0:
        print("\n[error] no labeled data to train")
        return
    
    print(f"\n[ok] successfully split {total} labeled images")
    
    retrain_models()
    
    print(f"\n{'='*60}")
    print("RETRAINING COMPLETE")
    print(f"{'='*60}")
    print("\nnext:")
    print("  1. test models on your custom pothole image")
    print("  2. compare accuracy before/after indonesia training")
    print("  3. evaluate on full test set for mAP")

if __name__ == "__main__":
    main()
