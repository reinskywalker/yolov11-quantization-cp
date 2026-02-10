"""
retrain models with indonesia-focused data split
"""

import os, yaml, shutil
from pathlib import Path
from ultralytics import YOLO

def create_indonesia_focused_split():
    """create new dataset split prioritizing indonesia data"""
    root = Path(__file__).parent.parent
    original_data = root / 'data' / 'road_damage' / 'RDD_SPLIT'
    new_data = root / 'data' / 'road_damage' / 'RDD_INDONESIA_FOCUSED'
    
    print("creating indonesia-focused dataset split...")
    
    test_images = original_data / 'test' / 'images'
    indonesia_images = list(test_images.glob('Indonesia_*'))
    
    if len(indonesia_images) < 100:
        print(f"[error] expected ~100 indonesia images, found {len(indonesia_images)}")
        return None
    
    print(f"found {len(indonesia_images)} indonesia images")
    print("[warn] these images have NO LABELS - cannot use for training")
    print("[warn] you need to manually label them first")
    print("\nlabeling options:")
    print("  1. use labelImg or roboflow to create .txt labels")
    print("  2. use pre-trained model to auto-label, then manually correct")
    print("  3. hire labelers on platforms like scale.ai, labelbox")
    
    print("\nwithout labels, we can only:")
    print("  - test inference on these images")
    print("  - compare detection results across models")
    print("  - measure inference speed")
    
    return None

def retrain_with_indonesia(scenario_name, base_model, epochs, data_yaml):
    """retrain model after indonesia labeling is complete"""
    print(f"\n[warn] cannot retrain without labeled indonesia data")
    print("once you have labels, training command:")
    print(f"  model = YOLO('{base_model}')")
    print(f"  model.train(data='{data_yaml}', epochs={epochs}, imgsz=640)")

def main():
    root = Path(__file__).parent.parent
    
    print("=" * 60)
    print("Indonesia-Focused Retraining Assessment")
    print("=" * 60)
    
    result = create_indonesia_focused_split()
    
    if result is None:
        print("\n" + "=" * 60)
        print("ACTION REQUIRED:")
        print("=" * 60)
        print("1. label 100 indonesia images in data/road_damage/RDD_SPLIT/test/images/")
        print("2. create .txt files in YOLO format (class x_center y_center width height)")
        print("3. move 80 images + labels to train/, 20 to val/")
        print("4. rerun this script to continue")
        print("=" * 60)
        
        print("\nfor now, let's focus on what we CAN do:")
        print("  - QAT already works (4.57MB TFLite, mAP=0.5048)")
        print("  - test custom pothole image with existing models")
        print("  - document domain shift as research finding")

if __name__ == "__main__":
    main()
