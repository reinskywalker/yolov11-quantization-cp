import os
import zipfile
from pathlib import Path

def download_from_kaggle(dataset_slug: str):
    """
    Downloads and extracts a Kaggle dataset to data/road_damage.
    Args:
        dataset_slug (str): ID dataset kaggle (e.g., 'https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022')
    """
    project_root = Path("..").resolve()
    os.environ['KAGGLE_CONFIG_DIR'] = str(project_root)

    if not (project_root / "kaggle.json").exists():
        raise FileNotFoundError("Kaggle Auth (kaggle.json) not found.")

    from kaggle.api.kaggle_api_extended import KaggleApi
    
    api = KaggleApi()
    api.authenticate()

    target_dir = project_root / "data" / "road_damage"
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {dataset_slug} from Kaggle")
    
    try:
        api.dataset_download_files(
            dataset_slug, 
            path=target_dir, 
            unzip=True
        )
        print(f"Download & Extraction Finished in {target_dir}")
        
    except Exception as e:
        print(f"Error: {e}")