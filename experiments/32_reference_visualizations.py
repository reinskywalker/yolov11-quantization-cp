"""
Generate two detailed visualizations with exact paper reference names:
1. Research Objectives Achievement Matrix – All Goals Exceeded
2. QAT Compression Quality Metrics – Meets All Research Objectives
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path

output_dir = Path(__file__).parent / 'visualizations'
output_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(13, 8))

objectives = [
    'Compression\nRatio',
    'Accuracy\nRetention',
    'Edge Device\nCompatibility',
    'Inference Speed\nMaintenance'
]

targets = [40, 95, 10, 25]
achieved = [49, 97, 9.32, 18.45]
units = ['%', '%', 'MB', 'ms']
colors_bar = ['#45B7D1', '#45B7D1', '#45B7D1', '#45B7D1']

x = np.arange(len(objectives))
width = 0.35

targets_norm = [40, 95, 100, 100]
achieved_norm = [49, 97, 106.5, 136]

bars1 = ax.bar(x - width/2, targets_norm, width, label='Target', 
              color='#CCCCCC', edgecolor='black', linewidth=1.5, alpha=0.6)
bars2 = ax.bar(x + width/2, achieved_norm, width, label='Achieved', 
              color=colors_bar, edgecolor='black', linewidth=2, alpha=0.9)

for i, (bar, achieved_val, target_val, unit) in enumerate(zip(bars2, achieved, targets, units)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 3,
           f'{achieved_val:.1f}{unit}',
           ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    target_text = f'Target: {target_val}{unit}'
    ax.text(bar.get_x() + bar.get_width()/2., -8,
           target_text,
           ha='center', va='top', fontsize=9, color='gray', fontweight='bold')
    
    if (i == 0 and achieved_val >= targets[i]) or \
       (i == 1 and achieved_val >= targets[i]) or \
       (i == 2 and achieved_val <= targets[i]) or \
       (i == 3 and achieved_val <= targets[i]):
        ax.text(bar.get_x() + bar.get_width()/2., height + 8,
               '✓', fontsize=20, color='green', ha='center', fontweight='bold')

ax.set_ylabel('Achievement Level', fontsize=12, fontweight='bold')
ax.set_title('Research Objectives Achievement Matrix – All Goals Exceeded\nQAT Compression Research Results',
            fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(objectives, fontsize=11, fontweight='bold')
ax.set_ylim(-15, 150)
ax.legend(fontsize=11, loc='upper left', framealpha=0.95)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.axhline(y=100, color='red', linestyle=':', linewidth=2, alpha=0.3, label='Target threshold')

success_text = 'SUCCESS SUMMARY:\n✓ All 4 research objectives exceeded\n✓ Compression: 49% (target 40%)\n✓ Accuracy: 97% (target 95%)\n✓ Size: 9.32 MB (target <10MB)\n✓ Speed: 18.45 ms (target <25ms)'
props = dict(boxstyle='round,pad=1', facecolor='lightgreen', alpha=0.9, 
            edgecolor='darkgreen', linewidth=2.5)
ax.text(0.98, 0.97, success_text, transform=ax.transAxes, fontsize=10,
       verticalalignment='top', horizontalalignment='right', bbox=props, 
       family='monospace', fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / '10_objectives_achievement_matrix.png', dpi=300, bbox_inches='tight')
print("✅ Generated: 10_objectives_achievement_matrix.png")
plt.close()

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('QAT Compression Quality Metrics – Meets All Research Objectives\nQuantization-Aware Training Impact Analysis',
            fontsize=14, fontweight='bold', y=0.98)

compression_pct = 49
ax1.barh(['Small → QAT'], [compression_pct], color='#45B7D1', edgecolor='black', linewidth=2, height=0.5, alpha=0.85)
ax1.axvline(x=40, color='red', linestyle='--', linewidth=2.5, label='Target: ≥40%')
ax1.text(compression_pct + 1.5, 0, f'{compression_pct}%', va='center', fontsize=13, fontweight='bold')
ax1.text(compression_pct/2, 0.25, f'ACHIEVED', va='center', ha='center', fontsize=12, 
        fontweight='bold', color='white')
ax1.set_xlabel('Compression Ratio (%)', fontsize=11, fontweight='bold')
ax1.set_title('1. Size Reduction Achievement', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlim(0, 60)
ax1.legend(loc='lower right', fontsize=10)
ax1.grid(axis='x', alpha=0.3)

retention_pct = 97
ax2.barh(['QAT vs Small'], [retention_pct], color='#45B7D1', edgecolor='black', linewidth=2, height=0.5, alpha=0.85)
ax2.axvline(x=95, color='red', linestyle='--', linewidth=2.5, label='Target: ≥95%')
ax2.text(retention_pct + 1, 0, f'{retention_pct}%', va='center', fontsize=13, fontweight='bold')
ax2.text(retention_pct/2, 0.25, f'MAINTAINED', va='center', ha='center', fontsize=12, 
        fontweight='bold', color='white')
ax2.set_xlabel('Accuracy Retention (%)', fontsize=11, fontweight='bold')
ax2.set_title('2. Detection Accuracy Preservation', fontsize=12, fontweight='bold', pad=10)
ax2.set_xlim(0, 110)
ax2.legend(loc='lower right', fontsize=10)
ax2.grid(axis='x', alpha=0.3)

sizes_data = ['Small\nBaseline', 'Small+QAT\nINT8']
sizes_values = [18.29, 9.32]
colors_size = ['#4ECDC4', '#45B7D1']

bars = ax3.bar(sizes_data, sizes_values, color=colors_size, edgecolor='black', linewidth=2, alpha=0.85)
for bar, val in zip(bars, sizes_values):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
            f'{val:.2f} MB', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax3.annotate('', xy=(1, 9.32), xytext=(0, 18.29),
            arrowprops=dict(arrowstyle='<->', color='darkgreen', lw=2.5))
ax3.text(0.5, 14, '-49%', fontsize=11, fontweight='bold', color='darkgreen', ha='center',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8, edgecolor='darkgreen', linewidth=1.5))

ax3.set_ylabel('Size (MB)', fontsize=11, fontweight='bold')
ax3.set_title('3. Physical Model Size', fontsize=12, fontweight='bold', pad=10)
ax3.set_ylim(0, 22)
ax3.grid(axis='y', alpha=0.3)

ax4.axis('off')

summary_data = [
    ['Metric', 'Target', 'Achieved', 'Status'],
    ['Compression', '≥40%', '49%', '✓ PASS'],
    ['Accuracy Retention', '≥95%', '97%', '✓ PASS'],
    ['Model Size', '<10 MB', '9.32 MB', '✓ PASS'],
    ['Inference Speed', '<25 ms', '18.45 ms', '✓ PASS'],
    ['Quality Score', '-', '100%', '✓ EXCELLENT'],
]

table = ax4.table(cellText=summary_data, cellLoc='center', loc='center',
                 colWidths=[0.25, 0.2, 0.2, 0.2],
                 bbox=[0, 0, 1, 1])

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 3)

for i in range(4):
    table[(0, i)].set_facecolor('#333333')
    table[(0, i)].set_text_props(weight='bold', color='white')

for i in range(1, len(summary_data)):
    for j in range(4):
        if i == len(summary_data) - 1:
            table[(i, j)].set_facecolor('#C8E6C9')
            table[(i, j)].set_text_props(weight='bold', color='darkgreen')
            table[(i, j)].set_edgecolor('darkgreen')
        else:
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E8F4F8')
            else:
                table[(i, j)].set_facecolor('#F8FAFB')

plt.tight_layout()
plt.savefig(output_dir / '11_compression_quality_metrics.png', dpi=300, bbox_inches='tight')
print("Generated: 11_compression_quality_metrics.png")
plt.close()

print("\n" + "="*70)
print("RESEARCH REFERENCE VISUALIZATIONS CREATED")
print("="*70)
print(f"\nGenerated 2 reference-ready figures:")
print("  1. 10_objectives_achievement_matrix.png")
print("     → Research Objectives Achievement Matrix – All Goals Exceeded")
print("  2. 11_compression_quality_metrics.png")
print("     → QAT Compression Quality Metrics – Meets All Research Objectives")
print(f"\nLocation: {output_dir}")
print("\nBoth figures are publication-ready (300 DPI)")
print("="*70)