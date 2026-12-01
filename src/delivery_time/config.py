"""
Reads configs/config.yaml so every script uses the same settings.
Usage in any file:
    from delivery_time.config import load_config
    cfg = load_config()
    cfg["paths"]["model"]   ->  "models/model.joblib"
"""
from pathlib import Path

import yaml

# This file lives at <project>/src/delivery_time/config.py
# parents[0] = delivery_time, parents[1] = src, parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the YAML file and return it as a normal Python dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)