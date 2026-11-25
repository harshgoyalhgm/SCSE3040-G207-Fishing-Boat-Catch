from pathlib import Path
import yaml

def load_config(path="params.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def ensure_dirs(cfg):
    for key in ("cleaned_train", "predictions"):
        Path(cfg["paths"][key]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["model_dir"]).mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
