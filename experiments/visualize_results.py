"""
visualize experiment results - mAP, speed, compression metrics
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

sns.set_style("whitegrid")
plt.rcParams['font.size'] = 11


def load_all_metrics(runs_dir):
    scenarios = {
        'nano_baseline': runs_dir / 'yolo11n_baseline' / 'metrics.json',
        'small_baseline': runs_dir / 'yolo11s_baseline' / 'metrics.json',
        'small_qat': runs_dir / 'yolo11s_qat' / 'metrics.json',
        'small_pruned': runs_dir / 'yolo11s_pruned' / 'metrics.json',
        'small_pruned_qat': runs_dir / 'yolo11s_pruned_qat_final' / 'metrics.json'
    }
    
    data = {}
    for name, path in scenarios.items():
        if path.exists():
            with open(path, 'r') as f:
                data[name] = json.load(f)
    
    return data


def make_comparison_df(metrics):
    rows = []
    for scenario, m in metrics.items():
        size = m.get('int8_size_mb') or m.get('final_int8_mb') or m.get('pruned_size_mb') or m.get('final_size_mb')
        
        rows.append({
            'scenario': scenario,
            'display_name': scenario.replace('_', ' ').title(),
            'size_mb': size,
            'map50': m['mAP50'],
            'map50_95': m['mAP50_95'],
            'precision': m['precision'],
            'recall': m['recall'],
            'inference_ms': m['avg_inference_time_ms']
        })
    
    return pd.DataFrame(rows)


def plot_map_comparison(df, output_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71', '#9b59b6']
    
    bars1 = ax1.barh(df['display_name'], df['map50'], color=colors[:len(df)], alpha=0.8)
    ax1.set_xlabel('mAP@50', fontweight='bold')
    ax1.set_title('Detection Accuracy (mAP@50)', fontweight='bold', pad=15)
    ax1.set_xlim(0, 1.0)
    
    for i, (idx, row) in enumerate(df.iterrows()):
        ax1.text(row['map50'] + 0.01, i, f"{row['map50']:.4f}", 
                va='center', fontweight='bold')
    
    bars2 = ax2.barh(df['display_name'], df['map50_95'], color=colors[:len(df)], alpha=0.8)
    ax2.set_xlabel('mAP@50-95', fontweight='bold')
    ax2.set_title('Detection Accuracy (mAP@50-95)', fontweight='bold', pad=15)
    ax2.set_xlim(0, 1.0)
    
    for i, (idx, row) in enumerate(df.iterrows()):
        ax2.text(row['map50_95'] + 0.01, i, f"{row['map50_95']:.4f}", 
                va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"saved: {output_path}")
    plt.close()


def plot_inference_speed(df, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71', '#9b59b6']
    bars = ax.barh(df['display_name'], df['inference_ms'], color=colors[:len(df)], alpha=0.8)
    
    ax.set_xlabel('Inference Time (ms) - Lower is Better', fontweight='bold')
    ax.set_title('Inference Speed Comparison', fontweight='bold', pad=15)
    
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.text(row['inference_ms'] + 0.5, i, f"{row['inference_ms']:.2f} ms", 
                va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"saved: {output_path}")
    plt.close()


def plot_size_comparison(df, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71', '#9b59b6']
    bars = ax.barh(df['display_name'], df['size_mb'], color=colors[:len(df)], alpha=0.8)
    
    ax.set_xlabel('Model Size (MB) - Lower is Better', fontweight='bold')
    ax.set_title('Model Size Comparison', fontweight='bold', pad=15)
    
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.text(row['size_mb'] + 0.5, i, f"{row['size_mb']:.2f} MB", 
                va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"saved: {output_path}")
    plt.close()


def plot_size_vs_accuracy(df, output_path):
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71', '#9b59b6']
    
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.scatter(row['size_mb'], row['map50'], s=400, c=colors[i], 
                  alpha=0.7, edgecolors='black', linewidths=2, zorder=3)
        
        label = row['scenario'].replace('_', '\n')
        ax.annotate(label, (row['size_mb'], row['map50']), 
                   xytext=(10, 5), textcoords='offset points',
                   fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor=colors[i], alpha=0.3))
    
    nano = df[df['scenario'] == 'nano_baseline'].iloc[0]
    ax.axvline(nano['size_mb'], color='red', linestyle='--', alpha=0.5, linewidth=2, label='nano size')
    ax.axhline(nano['map50'], color='red', linestyle='--', alpha=0.5, linewidth=2, label='nano accuracy')
    
    ax.axvspan(0, nano['size_mb'], ymin=(nano['map50'] - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0]),
               ymax=1, color='green', alpha=0.1, label='research goal region')
    
    ax.set_xlabel('Model Size (MB) → Smaller is Better', fontweight='bold', fontsize=13)
    ax.set_ylabel('mAP@50 → Higher is Better', fontweight='bold', fontsize=13)
    ax.set_title('Research Goal: Size vs Accuracy Trade-off', fontweight='bold', fontsize=15, pad=20)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"saved: {output_path}")
    plt.close()


def plot_compression_efficiency(df, output_path):
    nano = df[df['scenario'] == 'nano_baseline'].iloc[0]
    small = df[df['scenario'] == 'small_baseline'].iloc[0]
    
    data = []
    for idx, row in df.iterrows():
        if 'baseline' in row['scenario']:
            continue
        
        compression = (small['size_mb'] - row['size_mb']) / small['size_mb'] * 100
        accuracy_retention = (row['map50'] / small['map50']) * 100
        
        data.append({
            'name': row['display_name'],
            'compression': compression,
            'accuracy_retention': accuracy_retention
        })
    
    if not data:
        return
    
    comp_df = pd.DataFrame(data)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(comp_df))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, comp_df['compression'], width, label='Size Reduction %', 
                   color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, comp_df['accuracy_retention'], width, label='Accuracy Retention %',
                   color='#2ecc71', alpha=0.8)
    
    ax.set_ylabel('Percentage (%)', fontweight='bold')
    ax.set_title('Compression Efficiency vs Accuracy Retention', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df['name'], rotation=15, ha='right')
    ax.legend()
    ax.axhline(100, color='gray', linestyle='--', alpha=0.5)
    ax.grid(axis='y', alpha=0.3)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h,
                   f'{h:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"saved: {output_path}")
    plt.close()


def generate_summary_table(df, output_path):
    """create summary csv table"""
    df_export = df.copy()
    df_export = df_export[['scenario', 'size_mb', 'map50', 'map50_95', 
                           'precision', 'recall', 'inference_ms']]
    df_export.columns = ['Scenario', 'Size (MB)', 'mAP@50', 'mAP@50-95', 
                         'Precision', 'Recall', 'Inference (ms)']
    
    df_export.to_csv(output_path, index=False, float_format='%.4f')
    print(f"saved: {output_path}")


def main():
    root = Path(__file__).parent.parent
    runs = root / 'artifacts' / 'runs'
    output = root / 'artifacts' / 'visualizations'
    output.mkdir(parents=True, exist_ok=True)
    
    print("\nloading metrics...")
    metrics = load_all_metrics(runs)
    
    if len(metrics) < 2:
        print("not enough experiments completed yet")
        return
    
    print(f"found {len(metrics)} experiments")
    
    df = make_comparison_df(metrics)
    
    print("\ngenerating visualizations...")
    
    plot_map_comparison(df, output / 'yolov11_map_comparison.png')
    plot_inference_speed(df, output / 'yolov11_inference_speed.png')
    plot_size_comparison(df, output / 'yolov11_model_size.png')
    plot_size_vs_accuracy(df, output / 'yolov11_size_vs_accuracy_research_goal.png')
    plot_compression_efficiency(df, output / 'yolov11_compression_efficiency.png')
    
    generate_summary_table(df, output / 'yolov11_results_summary.csv')
    
    indonesia_results_path = runs / 'indonesia_eval_results.json'
    if indonesia_results_path.exists():
        with open(indonesia_results_path, 'r') as f:
            indonesia_data = json.load(f)
        
        print("\nindonesia test set performance:")
        for scenario, m in indonesia_data.items():
            print(f"  {scenario}: {m.get('avg_inference_time_ms', 'N/A')}ms, {m.get('detection_rate', 'N/A')}% detection")
    
    print("\n" + "="*60)
    print("visualization complete!")
    print(f"outputs saved to: {output}")
    print("="*60)


if __name__ == "__main__":
    main()
