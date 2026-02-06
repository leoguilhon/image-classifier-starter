"""Project configuration and paths."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    """Resolved project paths."""

    root: Path
    data_raw: Path
    data_artifacts: Path
    models_dir: Path
    reports_dir: Path
    label_map: Path
    splits_csv: Path
    best_model: Path
    metrics_json: Path


def get_paths() -> Paths:
    """Build absolute paths relative to project root."""
    root = Path(__file__).resolve().parents[2]
    data_raw = root / "data" / "raw"
    data_artifacts = root / "data" / "artifacts"
    models_dir = root / "models"
    reports_dir = root / "reports"
    return Paths(
        root=root,
        data_raw=data_raw,
        data_artifacts=data_artifacts,
        models_dir=models_dir,
        reports_dir=reports_dir,
        label_map=data_artifacts / "label_map.json",
        splits_csv=data_artifacts / "splits.csv",
        best_model=models_dir / "best.pt",
        metrics_json=reports_dir / "metrics.json",
    )


@dataclass
class TrainConfig:
    """Training configuration defaults."""

    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    epochs: int = 10
    learning_rate: float = 1e-3
    seed: int = 42
