"""Centralized configuration for paths, preprocessing, model, and training."""

from dataclasses import dataclass, asdict
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
GALLERY_DB_DIR = PROJECT_ROOT / "backend" / "gallery_db"


@dataclass
class ModelConfig:
    """Configuration for the Siamese embedding network and training."""

    image_size: int = 96
    embedding_dim: int = 128
    margin: float = 0.5
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 15
    mining_strategy: str = "semi-hard"  # "easy", "semi-hard", "hard"
    min_images_per_identity: int = 2
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    distance_threshold: float = 0.75
    mean: tuple = (0.5, 0.5, 0.5)
    std: tuple = (0.5, 0.5, 0.5)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Convert lists back to tuples where needed
        if "mean" in data:
            data["mean"] = tuple(data["mean"])
        if "std" in data:
            data["std"] = tuple(data["std"])
        return cls(**data)
