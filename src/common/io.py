"""IO helpers for JSON and CSV."""
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def save_json(path: Path, data: Dict[str, Any]) -> None:
    """Save JSON data to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    """Load JSON data from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Arquivo JSON nao encontrado: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_splits_csv(path: Path) -> pd.DataFrame:
    """Read splits CSV with basic validation."""
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de splits nao encontrado: {path}")
    df = pd.read_csv(path)
    required = {"path", "label", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em splits.csv: {sorted(missing)}")
    if df.empty:
        raise ValueError("splits.csv esta vazio.")
    return df
