"""
analyze dataset composition - show countries and indonesia percentage
"""

import yaml
from pathlib import Path
from collections import defaultdict

def analyze_dataset():
    root = Path(__file__).parent.parent
    data_yaml = root / 'configs' / 'dataset.yaml'
    
    with open(data_yaml, 'r') as f:
        cfg = yaml.safe_load(f)
    
    path_str = cfg['path']
    if Path(path_str).is_absolute():
        data_root = Path(path_str)
    else:
        if '..' in path_str:
            data_root = (root / 'configs' / path_str).resolve()
        else:
            data_root = (root / path_str).resolve()
    
    stats = defaultdict(lambda: {'train': 0, 'val': 0, 'test': 0})
    
    for split in ['train', 'val', 'test']:
        images_dir = data_root / split / 'images'
        if images_dir.exists():
            for img in images_dir.glob('*'):
                country = img.stem.split('_')[0]
                stats[country][split] += 1
    
    print("\n" + "="*60)
    print("DATASET COMPOSITION")
    print("="*60)
    
    total_all = 0
    total_indonesia = 0
    
    for country in sorted(stats.keys()):
        counts = stats[country]
        subtotal = sum(counts.values())
        total_all += subtotal
        
        if country == 'Indonesia':
            total_indonesia = subtotal
        
        print(f"{country:15} | train: {counts['train']:4d} | val: {counts['val']:4d} | test: {counts['test']:4d} | total: {subtotal:4d}")
    
    pct = (total_indonesia / total_all * 100) if total_all > 0 else 0
    
    print("="*60)
    print(f"TOTAL: {total_all} images")
    print(f"Indonesia: {total_indonesia} images ({pct:.1f}%)")
    print(f"Others: {total_all - total_indonesia} images ({100-pct:.1f}%)")
    print("="*60 + "\n")

if __name__ == '__main__':
    analyze_dataset()
