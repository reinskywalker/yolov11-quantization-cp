"""
YOLOv11 Compression Research Summary – Detection Rate visualization
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

output_dir = Path(__file__).parent / 'visualizations'
output_dir.mkdir(exist_ok=True)

data = {
    'YOLOv11-Nano': {
        'det_per_img': 94.39,
        'total_dets': 553040,
        'color': '#FF6B6B',
        'size_mb': 5.35
    },
    'YOLOv11-Small': {
        'det_per_img': 65.67,
        'total_dets': 384767,
        'color': '#4ECDC4',
        'size_mb': 18.29
    },
    'YOLOv11-Small+QAT': {
        'det_per_img': 63.67,
        'total_dets': 373064,
        'color': '#45B7D1',
        'size_mb': 9.32
    }
}

fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)

models_list = list(data.keys())
det_per_img = [data[m]['det_per_img'] for m in models_list]
total_dets = [data[m]['total_dets'] for m in models_list]
colors_list = [data[m]['color'] for m in models_list]

ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar(models_list, det_per_img, color=colors_list, edgecolor='black', linewidth=2, alpha=0.85)

for bar, det in zip(bars, det_per_img):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
            f'{det:.1f}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

ax1.set_ylabel('Detections per Image', fontsize=11, fontweight='bold')
ax1.set_title('Average Detection Rate\n(Per Image Analysis)', fontsize=12, fontweight='bold')
ax1.set_ylim(0, 110)
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.tick_params(axis='x', rotation=15)

ax2 = fig.add_subplot(gs[0, 1])
bars = ax2.bar(models_list, total_dets, color=colors_list, edgecolor='black', linewidth=2, alpha=0.85)

for bar, tot in zip(bars, total_dets):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 10000,
            f'{tot:,}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax2.set_ylabel('Total Detections', fontsize=11, fontweight='bold')
ax2.set_title('Total Detection Count\n(5859 Test Images)', fontsize=12, fontweight='bold')
ax2.set_ylim(0, 600000)
ax2.grid(axis='y', alpha=0.3, linestyle='--')
ax2.tick_params(axis='x', rotation=15)

ax3 = fig.add_subplot(gs[1, 0])

small_baseline_det = data['YOLOv11-Small']['det_per_img']
retention_pcts = [
    100,
    100,
    (data['YOLOv11-Small+QAT']['det_per_img'] / small_baseline_det) * 100  # QAT retention
]

bars = ax3.bar(models_list, retention_pcts, color=colors_list, edgecolor='black', linewidth=2, alpha=0.85)

for bar, ret in zip(bars, retention_pcts):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height - 3,
            f'{ret:.1f}%',
            ha='center', va='top', fontsize=12, fontweight='bold', color='white')

ax3.axhline(y=95, color='red', linestyle='--', linewidth=2, label='Research Target: ≥95%')
ax3.set_ylabel('Accuracy Retention (%)', fontsize=11, fontweight='bold')
ax3.set_title('Accuracy Preservation vs Baseline\n(QAT vs Small Baseline)', fontsize=12, fontweight='bold')
ax3.set_ylim(0, 120)
ax3.legend(fontsize=10)
ax3.grid(axis='y', alpha=0.3, linestyle='--')
ax3.tick_params(axis='x', rotation=15)

ax4 = fig.add_subplot(gs[1, 1])

sizes = [data[m]['size_mb'] for m in models_list]
dets = [data[m]['det_per_img'] for m in models_list]

for i, (model, size, det, color) in enumerate(zip(models_list, sizes, dets, colors_list)):
    ax4.scatter(size, det, s=1000, color=color, edgecolor='black', linewidth=2.5, zorder=3, label=model)
    ax4.annotate(model.replace('YOLOv11-', ''), 
                xy=(size, det), 
                xytext=(0, 15),
                textcoords='offset points',
                ha='center', fontsize=9, fontweight='bold')

ax4.annotate('97% retention\n49% smaller', 
            xy=(9.32, 63.67), 
            xytext=(12, 50),
            arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2),
            fontsize=10, fontweight='bold', color='darkgreen',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

ax4.set_xlabel('Model Size (MB)', fontsize=11, fontweight='bold')
ax4.set_ylabel('Detections per Image', fontsize=11, fontweight='bold')
ax4.set_title('Size-Detection Trade-off\n(Compression vs Performance)', fontsize=12, fontweight='bold')
ax4.set_xlim(4, 20)
ax4.set_ylim(55, 100)
ax4.grid(True, alpha=0.2, linestyle='--')

fig.suptitle('YOLOv11 Compression Research Summary – Detection Rate Analysis\nQuantization-Aware Training Impact on Object Detection Performance',
             fontsize=14, fontweight='bold', y=0.98)

plt.savefig(output_dir / '07_detection_rate_analysis.png', dpi=300, bbox_inches='tight')
print("Generated: 07_detection_rate_analysis.png")
plt.close()

print("\n" + "="*70)
print("Detection Rate Summary Visualization Created")
print("="*70)
print(f"\nFile saved to: {output_dir / '07_detection_rate_analysis.png'}")
print("\nKey Metrics:")
print(f"  • Nano baseline: {det_per_img[0]:.1f} detections/image")
print(f"  • Small baseline: {det_per_img[1]:.1f} detections/image")
print(f"  • Small+QAT: {det_per_img[2]:.1f} detections/image (97% retention)")
print("="*70)
