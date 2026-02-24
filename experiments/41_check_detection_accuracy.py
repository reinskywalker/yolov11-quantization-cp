"""
Compare ground truth labels vs model predictions
"""

import json, cv2, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import tensorflow as tf
    TFLITE_AVAILABLE = True
except ImportError:
    TFLITE_AVAILABLE = False

def load_ground_truth(label_path, img_w, img_h):
    """Load YOLO format ground truth labels"""
    gt_boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            class_id = int(parts[0])
            x_center = float(parts[1]) * img_w
            y_center = float(parts[2]) * img_h
            width = float(parts[3]) * img_w
            height = float(parts[4]) * img_h
            
            x1 = int(x_center - width/2)
            y1 = int(y_center - height/2)
            x2 = int(x_center + width/2)
            y2 = int(y_center + height/2)
            
            gt_boxes.append({
                'class': class_id,
                'bbox': (x1, y1, x2, y2),
                'center': (x_center/img_w, y_center/img_h),
                'area': (width*height)/(img_w*img_h)
            })
    return gt_boxes

def run_detection(tflite_path, image_path):
    """run detection on image"""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    h, w = input_details['shape'][1], input_details['shape'][2]
    img_resized = cv2.resize(img_rgb, (w, h))
    
    if input_details['dtype'] == np.float32:
        img_normalized = (img_resized.astype(np.float32) / 255.0)
    else:
        img_normalized = img_resized.astype(input_details['dtype'])
    
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    interpreter.set_tensor(input_details['index'], img_batch)
    interpreter.invoke()
    
    outputs = []
    for output_detail in output_details:
        output_data = interpreter.get_tensor(output_detail['index'])
        outputs.append(output_data)
    
    return img_rgb, outputs

def get_predictions(outputs, conf_threshold=0.20):
    """Parse predictions and return list"""
    if not outputs:
        return []
    
    output = outputs[0][0].T  # (8400, 6)
    
    predictions = []
    for pred in output:
        x_center, y_center, width, height = pred[:4]
        class_probs = pred[4:]
        class_id = np.argmax(class_probs)
        confidence = class_probs[class_id]
        
        if confidence < conf_threshold:
            continue
        
        predictions.append({
            'class': class_id,
            'confidence': float(confidence),
            'center': (float(x_center), float(y_center)),
            'size': (float(width), float(height)),
            'area': float(width * height)
        })
    
    return predictions

def draw_comparison(img, gt_boxes, predictions):
    """Draw GT (green) vs predictions (red/yellow)"""
    img_h, img_w = img.shape[:2]
    img_copy = img.copy()
    
    class_names = ['D00', 'D10', 'D20', 'D40']
    
    # Draw ground truth (GREEN - thick)
    for gt in gt_boxes:
        x1, y1, x2, y2 = gt['bbox']
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(img_copy, f"GT: {class_names[gt['class']]}", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw predictions (RED/YELLOW - thin)
    for pred in predictions:
        x_center, y_center = pred['center']
        width, height = pred['size']
        
        x1 = int((x_center - width/2) * img_w)
        y1 = int((y_center - height/2) * img_h)
        x2 = int((x_center + width/2) * img_w)
        y2 = int((y_center + height/2) * img_h)
        
        # Color based on position: RED if top area (likely false positive)
        if y_center < 0.25:
            color = (255, 0, 0)  # RED - background/vehicle
            label_prefix = "FP?"
        else:
            color = (255, 255, 0)  # YELLOW - potential road damage
            label_prefix = "PRED"
        
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
        label = f"{label_prefix}: {class_names[pred['class']]} {pred['confidence']:.2f}"
        cv2.putText(img_copy, label, (x1, y2+20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return img_copy

def main():
    root = Path(__file__).parent.parent
    
    # Paths
    tflite_path = root / 'runs' / 'detect' / 'pothole_finetune' / 'weights' / 'best_saved_model' / 'best_int8.tflite'
    image_path = root / 'data' / 'others' / 'pothole_kemayoran.jpeg'
    label_path = root / 'data' / 'pothole_mini' / 'labels' / 'train' / 'pothole_kemayoran.txt'
    
    if not tflite_path.exists():
        print(f"error: model not found")
        return
    
    print("checking detection accuracy...")
    print(f"image: {image_path.name}")
    
    # Load image first to get dimensions
    img_bgr = cv2.imread(str(image_path))
    img_h, img_w = img_bgr.shape[:2]
    
    # Load ground truth
    gt_boxes = load_ground_truth(label_path, img_w, img_h)
    print(f"\nground truth: {len(gt_boxes)} potholes")
    for i, gt in enumerate(gt_boxes, 1):
        print(f"  GT{i}: class={gt['class']}, center=({gt['center'][0]:.2f}, {gt['center'][1]:.2f}), area={gt['area']:.3f}")
    
    # Run detection
    img, outputs = run_detection(tflite_path, image_path)
    
    # Test different thresholds
    thresholds = [0.20, 0.25, 0.30]
    
    fig, axes = plt.subplots(1, 3, figsize=(22, 10))
    
    for idx, conf_thresh in enumerate(thresholds):
        predictions = get_predictions(outputs, conf_threshold=conf_thresh)
        
        # Filter predictions by area (road damage should be on road surface)
        road_predictions = [p for p in predictions if p['center'][1] > 0.20]  # lower 80%
        bg_predictions = [p for p in predictions if p['center'][1] <= 0.20]  # top 20%
        
        print(f"\nconf >= {conf_thresh}:")
        print(f"  total: {len(predictions)} detections")
        print(f"  road area: {len(road_predictions)} (y > 0.20)")
        print(f"  background: {len(bg_predictions)} (y <= 0.20, likely false positive)")
        
        # Draw comparison
        img_vis = draw_comparison(img.copy(), gt_boxes, predictions)
        
        axes[idx].imshow(img_vis)
        axes[idx].set_title(f'Conf >= {conf_thresh}\n'
                           f'GT: {len(gt_boxes)} | Pred: {len(predictions)} '
                           f'(Road: {len(road_predictions)}, BG: {len(bg_predictions)})',
                           fontsize=11, fontweight='bold')
        axes[idx].axis('off')
    
    plt.suptitle('Detection Accuracy Check\n'
                 'GREEN = Ground Truth (4 labeled potholes) | '
                 'YELLOW = Predictions (road area) | RED = False Positives (background)',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_dir = root / 'artifacts' / 'visualizations' / 'pothole_evidence'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'detection_accuracy_check.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    
    print(f"\n✓ saved: {output_path}")
    print(f"\n✓ check visual - green boxes are actual potholes from labels")

if __name__ == "__main__":
    main()
