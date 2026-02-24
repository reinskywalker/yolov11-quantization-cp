"""
int8 visualization - comprehensive charts and detection samples
"""

import json, cv2, numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from matplotlib.gridspec import GridSpec

try:
    import tensorflow as tf
    TFLITE_AVAILABLE = True
except ImportError:
    TFLITE_AVAILABLE = False

def create_comparison_charts(results, output_dir):
    """create comparison bar charts"""
    models = [r['model_name'] for r in results]
    map50 = [r['fp32_map50'] * 100 for r in results]
    map50_95 = [r['fp32_map50_95'] * 100 for r in results]
    speeds = [r['avg_inference_ms'] for r in results]
    sizes = [r['int8_size_mb'] for r in results]
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(models, map50, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('mAP@50 (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy Comparison (mAP@50)', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.tick_params(axis='x', rotation=15)
    for i, (bar, val) in enumerate(zip(bars1, map50)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax1.set_ylim(0, max(map50) * 1.15)
    
    ax2 = fig.add_subplot(gs[0, 1])
    bars2 = ax2.bar(models, map50_95, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('mAP@50:95 (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Accuracy Comparison (mAP@50:95)', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.tick_params(axis='x', rotation=15)
    for i, (bar, val) in enumerate(zip(bars2, map50_95)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax2.set_ylim(0, max(map50_95) * 1.15)
    
    ax3 = fig.add_subplot(gs[0, 2])
    bars3 = ax3.bar(models, speeds, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Inference Time (ms)', fontsize=12, fontweight='bold')
    ax3.set_title('Speed Comparison (CPU)', fontsize=14, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    ax3.tick_params(axis='x', rotation=15)
    for i, (bar, val) in enumerate(zip(bars3, speeds)):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                f'{val:.1f}ms', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax3.set_ylim(0, max(speeds) * 1.15)
    ax3.text(0.98, 0.98, '⚡ Lower is faster', transform=ax3.transAxes,
            fontsize=8, ha='right', va='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    ax4 = fig.add_subplot(gs[1, 0])
    bars4 = ax4.bar(models, sizes, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('Model Size (MB)', fontsize=12, fontweight='bold')
    ax4.set_title('Model Size Comparison', fontsize=14, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3, linestyle='--')
    ax4.tick_params(axis='x', rotation=15)
    for i, (bar, val) in enumerate(zip(bars4, sizes)):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.2f}MB', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax4.set_ylim(0, max(sizes) * 1.15)
    ax4.text(0.98, 0.98, '📦 All INT8 quantized', transform=ax4.transAxes,
            fontsize=8, ha='right', va='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    ax5 = fig.add_subplot(gs[1, 1:])
    x_pos = np.arange(len(models))
    width = 0.25
    
    ax5.bar(x_pos - width, map50, width, label='mAP@50 (%)', color='#FF6B6B', alpha=0.8, edgecolor='black')
    ax5.bar(x_pos, [s/3 for s in speeds], width, label='Speed (ms/3)', color='#4ECDC4', alpha=0.8, edgecolor='black')
    ax5.bar(x_pos + width, [sz*5 for sz in sizes], width, label='Size (MB*5)', color='#45B7D1', alpha=0.8, edgecolor='black')
    
    ax5.set_ylabel('Normalized Values', fontsize=12, fontweight='bold')
    ax5.set_title('Multi-Metric Comparison (Normalized)', fontsize=14, fontweight='bold')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(models)
    ax5.legend(fontsize=10, loc='upper left', frameon=True, shadow=True)
    ax5.grid(axis='y', alpha=0.3, linestyle='--')
    ax5.text(0.98, 0.02, 'Note: Speed & Size scaled for visibility',
            transform=ax5.transAxes, fontsize=8, ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    plt.suptitle('INT8 TFLite Model Comparison', fontsize=16, fontweight='bold', y=0.98)
    
    output_path = output_dir / 'int8_comparison_charts.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"saved: {output_path}")
    plt.close()

def create_tradeoff_plots(results, output_dir):
    """create accuracy vs speed/size trade-off plots"""
    models = [r['model_name'] for r in results]
    map50 = [r['fp32_map50'] * 100 for r in results]
    speeds = [r['avg_inference_ms'] for r in results]
    sizes = [r['int8_size_mb'] for r in results]
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    markers = ['o', 's', '^']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    for i, (model, acc, speed, size, color, marker) in enumerate(zip(models, map50, speeds, sizes, colors, markers)):
        ax1.scatter(speed, acc, s=300, c=color, marker=marker, alpha=0.7, edgecolors='black', linewidth=2, label=model)
        ax1.annotate(f'{model}\n{acc:.1f}%, {speed:.0f}ms',
                    xy=(speed, acc), xytext=(10, 10),
                    textcoords='offset points', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.3))
    
    ax1.set_xlabel('Inference Speed (ms)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('mAP@50 (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy vs Speed Trade-off', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10, loc='best', frameon=True, shadow=True)
    ax1.text(0.02, 0.98, 'Better: Top-Left\n(High Accuracy, Low Latency)',
            transform=ax1.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
    
    for i, (model, acc, size, color, marker) in enumerate(zip(models, map50, sizes, colors, markers)):
        ax2.scatter(size, acc, s=300, c=color, marker=marker, alpha=0.7, edgecolors='black', linewidth=2, label=model)
        ax2.annotate(f'{model}\n{acc:.1f}%, {size:.1f}MB',
                    xy=(size, acc), xytext=(10, 10),
                    textcoords='offset points', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.3))
    
    ax2.set_xlabel('Model Size (MB)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('mAP@50 (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Accuracy vs Size Trade-off', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=10, loc='best', frameon=True, shadow=True)
    ax2.text(0.02, 0.98, 'Better: Top-Left\n(High Accuracy, Small Size)',
            transform=ax2.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
    
    plt.suptitle('Performance Trade-offs', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_path = output_dir / 'int8_tradeoff_plots.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"saved: {output_path}")
    plt.close()

def run_detection_on_sample(tflite_path, image_path):
    """run detection on single image with tflite model"""
    if not TFLITE_AVAILABLE:
        return None, None
    
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    
    img = cv2.imread(str(image_path))
    if img is None:
        return None, None
    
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

def draw_detections(img, outputs, conf_threshold=0.05):
    """parse yolo outputs and draw bounding boxes"""
    if not outputs or len(outputs) == 0:
        return img
    
    # yolov11 tflite output: (1, 4+num_classes, 8400)
    output = outputs[0]
    print(f"  output shape: {output.shape}")
    
    if len(output.shape) != 3:
        print(f"  unexpected output shape")
        return img
    
    # output format: (1, 4+num_classes, num_predictions)
    # transpose to (num_predictions, 4+num_classes)
    output = output[0].T  # (8400, 6) or (8400, 4+num_classes)
    
    img_h, img_w = img.shape[:2]
    class_names = ['D00', 'D10', 'D20', 'D40']
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    
    # parse each prediction
    num_classes = output.shape[1] - 4
    print(f"  num_classes detected: {num_classes}, predictions: {output.shape[0]}")
    
    detected_count = 0
    for pred in output:
        # format: [x_center, y_center, w, h, ...class_probs]
        x_center, y_center, width, height = pred[:4]
        
        if num_classes > 0:
            class_probs = pred[4:]
            class_id = np.argmax(class_probs)
            confidence = class_probs[class_id]
        else:
            # no class info, just bbox
            class_id = 0
            confidence = 1.0
        
        if confidence < conf_threshold:
            continue
        
        detected_count += 1
        
        # convert from normalized to pixel coords
        x1 = int((x_center - width/2) * img_w)
        y1 = int((y_center - height/2) * img_h)
        x2 = int((x_center + width/2) * img_w)
        y2 = int((y_center + height/2) * img_h)
        
        # clamp
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w-1, x2), min(img_h-1, y2)
        
        if x2 <= x1 or y2 <= y1:
            continue
        
        # draw
        color = colors[class_id % len(colors)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        
        # label
        class_name = class_names[class_id] if class_id < len(class_names) else f"C{class_id}"
        label = f'{class_name}: {confidence:.2f}'
        
        # background for text
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    print(f"  detected {detected_count} objects (conf >= {conf_threshold})")
    return img

def find_images_with_labels(val_images_dir, num_samples=3):
    """find validation images that have corresponding label files"""
    labels_dir = val_images_dir.parent.parent / 'labels' / val_images_dir.parent.name
    if not labels_dir.exists():
        labels_dir = val_images_dir.parent / 'labels'
    
    print(f"searching for images with labels in: {labels_dir}")
    
    images_with_labels = []
    
    for img_path in val_images_dir.glob('*.jpg'):
        label_path = labels_dir / (img_path.stem + '.txt')
        if label_path.exists():
            with open(label_path, 'r') as f:
                lines = f.readlines()
                if lines and len(lines) > 0:
                    images_with_labels.append(img_path)
                    if len(images_with_labels) >= num_samples:
                        break
    
    if not images_with_labels:
        for img_path in val_images_dir.glob('*.png'):
            label_path = labels_dir / (img_path.stem + '.txt')
            if label_path.exists():
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                    if lines and len(lines) > 0:
                        images_with_labels.append(img_path)
                        if len(images_with_labels) >= num_samples:
                            break
    
    print(f"found {len(images_with_labels)} images with labels")
    return images_with_labels

def visualize_detection_samples(results, val_images_dir, output_dir, num_samples=3):
    """create side-by-side detection visualization"""
    if not TFLITE_AVAILABLE:
        print("tensorflow not available, skipping detection visualization")
        return
    
    # use specific indonesia road damage images  
    specific_images = [
        'pothole_kemayoran.jpeg',  # pothole banyak dari data lokal
        'rdd2023_Indonesia_0_6363_jpg.rf.AyHLzpztm2ed8CjQ96WL.jpg',  # crack RDD2023 - good detections
    ]
    
    image_files = []
    for img_name in specific_images:
        img_path = val_images_dir / img_name
        if img_path.exists():
            image_files.append(img_path)
        else:
            print(f"warning: {img_name} not found")
    
    if not image_files:
        print("no images found")
        return
    
    print(f"\ngenerating detection visualizations on {len(image_files)} indonesia road damage samples...")
    
    for img_idx, img_path in enumerate(image_files):
        fig, axes = plt.subplots(1, len(results), figsize=(18, 6))
        if len(results) == 1:
            axes = [axes]
        
        for ax, result in zip(axes, results):
            tflite_path = Path(result['int8_path'])
            
            img_rgb, outputs = run_detection_on_sample(tflite_path, img_path)
            
            if img_rgb is not None and outputs is not None:
                # draw bounding boxes on image
                img_with_boxes = draw_detections(img_rgb.copy(), outputs, conf_threshold=0.05)
                
                ax.imshow(img_with_boxes)
                model_label = result['model_name'].replace('_', ' ').title()
                ax.set_title(f"{model_label}\nmAP@50: {result['fp32_map50']*100:.2f}% | Speed: {result['avg_inference_ms']:.1f}ms",
                           fontsize=11, fontweight='bold')
                ax.axis('off')
                
                ax.text(10, 30, f"Size: {result['int8_size_mb']:.2f}MB (INT8)",
                       fontsize=9, color='white', fontweight='bold',
                       bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
            else:
                ax.text(0.5, 0.5, 'Failed to load', ha='center', va='center')
                ax.axis('off')
        
        plt.suptitle(f'Detection Sample {img_idx+1}: {img_path.name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = output_dir / f'detection_sample_{img_idx+1}.png'
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"saved: {output_path}")
        plt.close()

def create_metrics_table(results, output_dir):
    """create visual metrics summary table"""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')
    
    headers = ['Model', 'Size\n(MB)', 'mAP@50\n(%)', 'mAP@50:95\n(%)', 'Precision\n(%)', 'Recall\n(%)', 'Speed\n(ms)']
    
    table_data = []
    for r in results:
        row = [
            r['model_name'],
            f"{r['int8_size_mb']:.2f}",
            f"{r['fp32_map50']*100:.2f}",
            f"{r['fp32_map50_95']*100:.2f}",
            f"{r['fp32_precision']*100:.2f}",
            f"{r['fp32_recall']*100:.2f}",
            f"{r['avg_inference_ms']:.2f}"
        ]
        table_data.append(row)
    
    colors_map = {
        'baseline_nano': '#FFE5E5',
        'baseline_small': '#E5F5F5',
        'small_qat': '#E5F0FF'
    }
    
    cell_colors = [[colors_map.get(r['model_name'], 'white') for _ in headers] for r in results]
    
    table = ax.table(cellText=table_data, colLabels=headers,
                    cellLoc='center', loc='center',
                    cellColours=cell_colors,
                    colColours=['#CCCCCC']*len(headers))
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 3)
    
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#555555')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    for i in range(1, len(table_data) + 1):
        for j in range(len(headers)):
            table[(i, j)].set_edgecolor('black')
            table[(i, j)].set_linewidth(1.5)
    
    plt.title('INT8 TFLite Models - Comprehensive Metrics', fontsize=16, fontweight='bold', pad=20)
    
    qat_nano_diff = ((results[2]['fp32_map50'] - results[0]['fp32_map50']) / results[0]['fp32_map50']) * 100
    qat_small_diff = ((results[2]['fp32_map50'] - results[1]['fp32_map50']) / results[1]['fp32_map50']) * 100
    
    summary_text = f"QAT Improvements:\n"
    summary_text += f"  vs Nano: +{qat_nano_diff:.2f}% mAP@50\n"
    summary_text += f"  vs Small PTQ: +{qat_small_diff:.2f}% mAP@50\n"
    summary_text += f"  Speed gain: {results[1]['avg_inference_ms'] - results[2]['avg_inference_ms']:.2f}ms faster"
    
    ax.text(0.5, -0.15, summary_text, transform=ax.transAxes,
           ha='center', va='top', fontsize=11, fontweight='bold',
           bbox=dict(boxstyle='round', facecolor='#FFFFCC', alpha=0.8, edgecolor='black', linewidth=2))
    
    output_path = output_dir / 'int8_metrics_table.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"saved: {output_path}")
    plt.close()

def main():
    root = Path(__file__).parent.parent
    comparison_json = root / 'artifacts' / 'int8_comparison.json'
    output_dir = root / 'artifacts' / 'visualizations' / 'int8_comparison'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not comparison_json.exists():
        print(f"error: {comparison_json} not found")
        print("run 37_int8_validation.py first")
        return
    
    with open(comparison_json, 'r') as f:
        results = json.load(f)
    
    print("creating comparison charts...")
    create_comparison_charts(results, output_dir)
    
    print("creating trade-off plots...")
    create_tradeoff_plots(results, output_dir)
    
    print("creating metrics table...")
    create_metrics_table(results, output_dir)
    
    # use rdd2023 indonesia images from data/others
    indonesia_images_dir = root / 'data' / 'others'
    if indonesia_images_dir.exists():
        print("creating detection visualizations with rdd2023 indonesia data...")
        visualize_detection_samples(results, indonesia_images_dir, output_dir, num_samples=3)
    else:
        print(f"indonesia images not found: {indonesia_images_dir}")
    
    print(f"\nall visualizations saved to: {output_dir.relative_to(root)}")
    print("\ngenerated files:")
    for viz_file in sorted(output_dir.glob('*.png')):
        print(f"  - {viz_file.name}")

if __name__ == "__main__":
    main()
