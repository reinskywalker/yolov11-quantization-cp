"""Simple 5-class to 2-class label converter."""
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "road_damage" / "RDD_SPLIT"

# Mapping: old_class -> new_class (None = skip)
CLASS_MAPPING = {
    0: 1,    # D00 longitudinal crack -> crack
    1: 1,    # D10 transverse crack -> crack  
    2: 1,    # D20 alligator crack -> crack
    3: 0,    # D40 pothole -> pothole
    4: None, # D43/D44 other -> skip
}

stats = Counter()

for split in ['train', 'val', 'test']:
    label_dir = DATASET_DIR / split / 'labels'
    if not label_dir.exists():
        print(f"Skipping {split} - not found")
        continue
    
    print(f'Converting {split}...')
    
    for label_file in label_dir.glob('*.txt'):
        stats['files'] += 1
        content = label_file.read_text().strip()
        if not content:
            continue
            
        lines = content.split('\n')
        new_lines = []
        
        for line in lines:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            
            old_class = int(parts[0])
            stats['original_boxes'] += 1
            stats[f'orig_class_{old_class}'] += 1
            
            new_class = CLASS_MAPPING.get(old_class)
            
            if new_class is None:
                stats['skipped'] += 1
                continue
            
            parts[0] = str(new_class)
            new_lines.append(' '.join(parts))
            stats['converted_boxes'] += 1
            stats[f'new_class_{new_class}'] += 1
        
        label_file.write_text('\n'.join(new_lines) + ('\n' if new_lines else ''))
    
    print(f'  Done {split}')

print()
print('='*50)
print('CONVERSION STATS:')
print('='*50)
print(f'  Files processed: {stats["files"]:,}')
print(f'  Original boxes: {stats["original_boxes"]:,}')
print(f'  Converted boxes: {stats["converted_boxes"]:,}')
print(f'  Skipped (class 4): {stats["skipped"]:,}')
print()
print('Original class distribution:')
for i in range(5):
    count = stats.get(f'orig_class_{i}', 0)
    print(f'  Class {i}: {count:,}')
print()
print('New class distribution:')
for i in range(2):
    name = 'pothole' if i == 0 else 'crack'
    count = stats.get(f'new_class_{i}', 0)
    print(f'  Class {i} ({name}): {count:,}')
print()
print('Done!')
