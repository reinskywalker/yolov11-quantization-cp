"""
auto-generate labels for indonesia images using existing model
"""

import os
from pathlib import Path
from ultralytics import YOLO
import shutil

def auto_label_indonesia_images():
    """generate initial labels using best model, then manual review needed"""
    root = Path(__file__).parent.parent
    
    best_model = root / 'artifacts' / 'runs' / 'yolo11s_qat' / 'weights' / 'best.pt'
    
    if not best_model.exists():
        print(f"[error] model not found: {best_model}")
        return
    
    test_images = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'images'
    test_labels = root / 'data' / 'road_damage' / 'RDD_SPLIT' / 'test' / 'labels'
    test_labels.mkdir(exist_ok=True)
    
    indonesia_images = sorted(test_images.glob('Indonesia_*.jpg'))
    
    if not indonesia_images:
        print(f"[error] no indonesia images found in {test_images}")
        return
    
    print(f"found {len(indonesia_images)} indonesia images")
    print(f"auto-labeling with model: {best_model.name}")
    print(f"confidence threshold: 0.15 (lower to catch more)")
    
    model = YOLO(str(best_model))
    
    labeled_count = 0
    empty_count = 0
    
    for img_path in indonesia_images:
        results = model(str(img_path), verbose=False, conf=0.15)
        
        label_path = test_labels / f"{img_path.stem}.txt"
        
        if results[0].boxes and len(results[0].boxes) > 0:
            with open(label_path, 'w') as f:
                for box in results[0].boxes:
                    cls = int(box.cls[0])
                    x_center, y_center, width, height = box.xywhn[0].cpu().numpy()
                    
                    f.write(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            labeled_count += 1
        else:
            with open(label_path, 'w') as f:
                pass
            empty_count += 1
    
    print(f"\nauto-labeling complete:")
    print(f"  {labeled_count} images with detections")
    print(f"  {empty_count} images with no detections (empty .txt created)")
    print(f"  labels saved to: {test_labels}")
    
    print(f"\n{'='*60}")
    print("IMPORTANT: MANUAL REVIEW REQUIRED")
    print(f"{'='*60}")
    print("the auto-generated labels are NOT perfect. you must:")
    print("  1. install labelImg: pip install labelImg")
    print("  2. run: labelImg")
    print(f"  3. open folder: {test_images}")
    print("  4. review each Indonesia_*.jpg image")
    print("  5. fix missing/wrong boxes")
    print("  6. add missed potholes/cracks")
    print("  7. delete false positives")
    print("\nlabelImg shortcuts:")
    print("  w - create box")
    print("  d - next image")
    print("  a - previous image")
    print("  del - delete selected box")
    
    print(f"\nafter manual correction:")
    print("  - move 80 images+labels to train/")
    print("  - move 20 images+labels to val/")
    print("  - keep 1 for final test (your pothole_kemayoran.jpeg)")

if __name__ == "__main__":
    auto_label_indonesia_images()
