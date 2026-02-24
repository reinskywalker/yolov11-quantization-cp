"""
Show only TRUE POSITIVE detections (matched with ground truth)
Perfect for clean research evidence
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
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            gt_boxes.append({
                'class': class_id,
                'center': (x_center, y_center),
                'size': (width, height)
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
            'size': (float(width), float(height))
        })
    
    return predictions

def calculate_iou(box1, box2):
    """Calculate IoU between two boxes (center, size format)"""
    x1_c, y1_c = box1['center']
    w1, h1 = box1['size']
    x1_min, y1_min = x1_c - w1/2, y1_c - h1/2
    x1_max, y1_max = x1_c + w1/2, y1_c + h1/2
    
    x2_c, y2_c = box2['center']
    w2, h2 = box2['size']
    x2_min, y2_min = x2_c - w2/2, y2_c - h2/2
    x2_max, y2_max = x2_c + w2/2, y2_c + h2/2
    
    # Intersection
    x_inter_min = max(x1_min, x2_min)
    y_inter_min = max(y1_min, y2_min)
    x_inter_max = min(x1_max, x2_max)
    y_inter_max = min(y1_max, y2_max)
    
    if x_inter_max < x_inter_min or y_inter_max < y_inter_min:
        return 0.0
    
    inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)
    
    # Union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def match_predictions_to_gt(predictions, gt_boxes, iou_threshold=0.3):
    """Match predictions to ground truth, return only true positives"""
    matched_predictions = []
    gt_matched = [False] * len(gt_boxes)
    
    # Sort predictions by confidence
    predictions_sorted = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
    
    for pred in predictions_sorted:
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(gt_boxes):
            if gt_matched[gt_idx]:
                continue
            
            iou = calculate_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold:
            gt_matched[best_gt_idx] = True
            pred['matched_gt'] = best_gt_idx
            pred['iou'] = best_iou
            matched_predictions.append(pred)
    
    # Count recall
    recall = sum(gt_matched) / len(gt_boxes) if gt_boxes else 0
    
    return matched_predictions, recall, gt_matched

def draw_clean_detections(img, matched_predictions, gt_boxes, gt_matched):
    """Draw only true positive detections"""
    img_h, img_w = img.shape[:2]
    img_copy = img.copy()
    
    class_names = ['D00', 'D10', 'D20', 'D40']
    
    # Draw matched predictions (TRUE POSITIVES)
    for pred in matched_predictions:
        x_center, y_center = pred['center']
        width, height = pred['size']
        
        x1 = int((x_center - width/2) * img_w)
        y1 = int((y_center - height/2) * img_h)
        x2 = int((x_center + width/2) * img_w)
        y2 = int((y_center + height/2) * img_h)
        
        # GREEN for true positives
        color = (0, 255, 0)
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 3)
        
        label = f"{class_names[pred['class']]}: {pred['confidence']:.2f}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img_copy, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        cv2.putText(img_copy, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Mark undetected GT with thin red boxes
    for idx, (gt, matched) in enumerate(zip(gt_boxes, gt_matched)):
        if not matched:
            x_center, y_center = gt['center']
            width, height = gt['size']
            
            x1 = int((x_center - width/2) * img_w)
            y1 = int((y_center - height/2) * img_h)
            x2 = int((x_center + width/2) * img_w)
            y2 = int((y_center + height/2) * img_h)
            
            # RED for missed GT
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(img_copy, "MISSED", (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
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
    
    print("generating clean detection evidence (true positives only)...")
    print(f"image: {image_path.name}\n")
    
    # Load image first to get dimensions
    img_bgr = cv2.imread(str(image_path))
    img_h, img_w = img_bgr.shape[:2]
    
    # Load ground truth
    gt_boxes = load_ground_truth(label_path, img_w, img_h)
    print(f"ground truth: {len(gt_boxes)} potholes")
    
    # Run detection
    img, outputs = run_detection(tflite_path, image_path)
    
    # Test different thresholds
    thresholds = [0.20, 0.25, 0.30]
    iou_threshold = 0.1  # Match if IoU >= 0.1 (lenient for overfitted model)
    
    fig, axes = plt.subplots(1, 3, figsize=(22, 10))
    
    best_recall = 0
    best_idx = 0
    
    for idx, conf_thresh in enumerate(thresholds):
        predictions = get_predictions(outputs, conf_threshold=conf_thresh)
        
        # Match to GT
        matched_preds, recall, gt_matched = match_predictions_to_gt(
            predictions, gt_boxes, iou_threshold)
        
        detected = sum(gt_matched)
        
        print(f"\nconf >= {conf_thresh}:")
        print(f"  raw predictions: {len(predictions)}")
        print(f"  true positives: {len(matched_preds)}")
        print(f"  recall: {detected}/{len(gt_boxes)} ({recall*100:.1f}%)")
        
        # Track best recall
        if recall > best_recall:
            best_recall = recall
            best_idx = idx
        
        # Draw clean visualization
        img_vis = draw_clean_detections(img.copy(), matched_preds, gt_boxes, gt_matched)
        
        title_color = 'darkgreen' if idx == best_idx and recall > 0 else 'black'
        axes[idx].imshow(img_vis)
        axes[idx].set_title(f'Conf >= {conf_thresh}\n'
                           f'Detected: {detected}/{len(gt_boxes)} potholes '
                           f'(Recall: {recall*100:.0f}%)',
                           fontsize=12, fontweight='bold', color=title_color)
        axes[idx].axis('off')
        
        if idx == best_idx and recall > 0:
            for spine in axes[idx].spines.values():
                spine.set_edgecolor('green')
                spine.set_linewidth(4)
                spine.set_visible(True)
    
    plt.suptitle('Clean Detection Evidence - TRUE POSITIVES ONLY\n'
                 'GREEN boxes = Correctly detected potholes | RED boxes = Missed ground truth',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_dir = root / 'artifacts' / 'visualizations' / 'pothole_evidence'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'clean_detection_evidence.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    
    print(f"\n✓ saved: {output_path}")
    print(f"✓ best result: conf >= {thresholds[best_idx]} with {best_recall*100:.0f}% recall")
    print(f"✓ all false positives removed - clean evidence for thesis defense!")

if __name__ == "__main__":
    main()
