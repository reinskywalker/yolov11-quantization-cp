"""
Convert RDD2022 5-class labels to 2-class (pothole/crack) format.

Original RDD2022 mapping:
- 0 = D00 (longitudinal crack)
- 1 = D10 (transverse crack)
- 2 = D20 (alligator crack)
- 3 = D40 (pothole)
- 4 = D43/D44 (rutting/other) - SKIP

New 2-class mapping:
- 0 = pothole (from D40)
- 1 = crack (from D00, D10, D20)
"""
import shutil
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "road_damage" / "RDD_SPLIT"

# Mapping: old_class -> new_class (None = skip)
CLASS_MAPPING = {
    0: 1,    # D00 longitudinal crack -> crack
    1: 1,    # D10 transverse crack -> crack  
    2: 1,    # D20 alligator crack -> crack
    3: 0,    # D40 pothole -> pothole
    4: None, # D43/D44 other -> skip
}


def backup_labels():
    """Create backup of original labels."""
    backup_dir = DATASET_DIR / "labels_backup_5class"
    if backup_dir.exists():
        print(f"Backup already exists at {backup_dir}")
        return backup_dir
    
    print("Creating backup of original labels...")
    for split in ["train", "val", "test"]:
        src = DATASET_DIR / split / "labels"
        dst = backup_dir / split
        if src.exists():
            shutil.copytree(src, dst)
            print(f"  Backed up {split}/labels")
    
    print(f"Backup created at {backup_dir}")
    return backup_dir


def convert_labels():
    """Convert all label files to 2-class format."""
    stats = {
        "total_files": 0,
        "total_boxes_original": 0,
        "total_boxes_converted": 0,
        "skipped_boxes": 0,
        "class_conversion": Counter(),
    }
    
    for split in ["train", "val", "test"]:
        label_dir = DATASET_DIR / split / "labels"
        if not label_dir.exists():
            continue
        
        print(f"\nConverting {split}/labels...")
        
        for label_file in label_dir.glob("*.txt"):
            stats["total_files"] += 1
            
            lines = label_file.read_text().strip().split("\n")
            new_lines = []
            
            for line in lines:
                if not line.strip():
                    continue
                
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                old_class = int(parts[0])
                stats["total_boxes_original"] += 1
                
                new_class = CLASS_MAPPING.get(old_class)
                
                if new_class is None:
                    stats["skipped_boxes"] += 1
                    stats["class_conversion"][f"{old_class}->skip"] += 1
                    continue
                
                stats["class_conversion"][f"{old_class}->{new_class}"] += 1
                stats["total_boxes_converted"] += 1
                
                # Replace class id
                parts[0] = str(new_class)
                new_lines.append(" ".join(parts))
            
            # Write converted file (may be empty if all boxes were skipped)
            label_file.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
    
    return stats


def verify_conversion():
    """Verify all labels are now 2-class format."""
    print("\n" + "="*60)
    print("VERIFICATION")
    print("="*60)
    
    for split in ["train", "val", "test"]:
        label_dir = DATASET_DIR / split / "labels"
        if not label_dir.exists():
            continue
        
        class_counts = Counter()
        total_boxes = 0
        
        for label_file in label_dir.glob("*.txt"):
            lines = label_file.read_text().strip().split("\n")
            for line in lines:
                if not line.strip():
                    continue
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    class_counts[cls_id] += 1
                    total_boxes += 1
        
        print(f"\n{split.upper()} ({total_boxes} boxes):")
        for cls_id in sorted(class_counts.keys()):
            cls_name = "pothole" if cls_id == 0 else "crack" if cls_id == 1 else f"UNKNOWN({cls_id})"
            pct = class_counts[cls_id] / total_boxes * 100 if total_boxes > 0 else 0
            print(f"  Class {cls_id} ({cls_name}): {class_counts[cls_id]:,} ({pct:.1f}%)")
        
        # Check for unexpected classes
        unexpected = [c for c in class_counts.keys() if c not in [0, 1]]
        if unexpected:
            print(f"  WARNING: Unexpected classes found: {unexpected}")


def main():
    print("="*60)
    print("  RDD2022 LABEL CONVERSION: 5-class -> 2-class")
    print("="*60)
    
    print(f"\nDataset directory: {DATASET_DIR}")
    
    # Step 1: Backup
    print("\n" + "="*60)
    print("STEP 1: BACKUP ORIGINAL LABELS")
    print("="*60)
    backup_labels()
    
    # Step 2: Convert
    print("\n" + "="*60)
    print("STEP 2: CONVERT LABELS")
    print("="*60)
    print("\nMapping:")
    print("  0 (D00 longitudinal crack) -> 1 (crack)")
    print("  1 (D10 transverse crack) -> 1 (crack)")
    print("  2 (D20 alligator crack) -> 1 (crack)")
    print("  3 (D40 pothole) -> 0 (pothole)")
    print("  4 (D43/D44 other) -> SKIP")
    
    stats = convert_labels()
    
    print("\n" + "="*60)
    print("CONVERSION STATS")
    print("="*60)
    print(f"  Total files processed: {stats['total_files']:,}")
    print(f"  Total boxes original: {stats['total_boxes_original']:,}")
    print(f"  Total boxes converted: {stats['total_boxes_converted']:,}")
    print(f"  Skipped boxes (class 4): {stats['skipped_boxes']:,}")
    print("\n  Conversion breakdown:")
    for key, count in sorted(stats["class_conversion"].items()):
        print(f"    {key}: {count:,}")
    
    # Step 3: Verify
    verify_conversion()
    
    print("\n" + "="*60)
    print("CONVERSION COMPLETE!")
    print("="*60)
    print("\nBackup location: data/road_damage/RDD_SPLIT/labels_backup_5class/")
    print("\nNow you can train with the corrected labels.")
    print("dataset.yaml is already correct (0=pothole, 1=crack)")


if __name__ == "__main__":
    main()
