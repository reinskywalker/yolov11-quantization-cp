import yaml
from pathlib import Path
from typing import Dict, Any

class ConfigLoader:
    """
    Singleton helper to load and merge YAML config.
    """
    
    @staticmethod
    def load_config(config_dir: str = "../configs") -> Dict[str, Any]:
        """
        load all YAML files from the config directory and merges them 
        into a single configuration dictionary.
        """
        config_path = Path(config_dir)
        if not config_path.exists():
            raise FileNotFoundError(f"config directory not found: {config_path.absolute()}")

        merged_config = {}
        
        # required config files
        config_files = [
            "dataset.yaml",
            "model_hyperparams.yaml",
            "pruning.yaml",
            "quantization.yaml"
        ]

        for filename in config_files:
            file_path = config_path / filename
            if file_path.exists():
                with open(file_path, "r") as f:
                    key = filename.replace(".yaml", "")
                    merged_config[key] = yaml.safe_load(f)
            else:
                print(f"config file {filename} not found.")

        return merged_config