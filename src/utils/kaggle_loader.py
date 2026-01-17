import os
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm
from requests.auth import HTTPBasicAuth

def download_from_kaggle(dataset_slug: str):
    """
    get dataset using request + tqdm in Jupyter Notebooks.
    """
    username = os.environ.get('KAGGLE_USERNAME')
    key = os.environ.get('KAGGLE_KEY')
    
    if not username or not key:
        raise ValueError("KAGGLE_USERNAME or KAGGLE_KEY not found in environment")

    project_root = Path("..").resolve()
    target_dir = project_root / "data" / "road_damage"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    zip_name = dataset_slug.split('/')[-1] + ".zip"
    zip_path = target_dir / zip_name

    url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset_slug}"

    print(f"connecting to Kaggle API for: {dataset_slug}")
    print(f"saving to: {zip_path}")

    try:
        with requests.get(url, stream=True, auth=HTTPBasicAuth(username, key)) as r:
            r.raise_for_status()
            
            total_size = int(r.headers.get('content-length', 0))
            
            block_size = 1024 # 1024 byte a chunk
            
            print(f"starting download ({total_size / (1024**3):.2f} GB)...")
            
            with open(zip_path, 'wb') as f, tqdm(
                total=total_size, 
                unit='B', 
                unit_scale=True, 
                unit_divisor=1024,
                desc="Downloading",
                colour='green'
            ) as bar:
                for chunk in r.iter_content(block_size):
                    f.write(chunk)
                    bar.update(len(chunk))
                    
        print("\n✅ Download Complete!")

    except KeyboardInterrupt:
        print("\ndownload interrupted.")
        return
    except Exception as e:
        print(f"\ndownload failed: {e}")
        return

    print(f"file extraction")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            total_files = len(zf.infolist())
            uncompress_size = sum((file.file_size for file in zf.infolist()))
            
            with tqdm(total=uncompress_size, unit='B', unit_scale=True, desc="Unzipping", colour='blue') as pbar:
                for file in zf.infolist():
                    zf.extract(file, target_dir)
                    pbar.update(file.file_size)
                    
        print(f"success, dataset is ready at {target_dir}")
        
        # Opsional: Hapus zip
        # os.remove(zip_path)

    except Exception as e:
        print(f"error when extraction: {e}")