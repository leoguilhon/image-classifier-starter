"""Prepare dataset splits and label mapping."""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.config import get_paths
from src.common.io import save_json


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in ALLOWED_EXTENSIONS


def _scan_raw_data(raw_dir: Path) -> Tuple[List[Path], List[str]]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Pasta raw nao encontrada: {raw_dir}")

    class_dirs = [p for p in raw_dir.iterdir() if p.is_dir()]
    if not class_dirs:
        raise ValueError("Nenhuma pasta de classe encontrada em data/raw.")

    image_paths: List[Path] = []
    labels: List[str] = []

    for class_dir in sorted(class_dirs):
        class_name = class_dir.name
        files = [p for p in class_dir.rglob("*") if p.is_file()]
        valid_images = [p for p in files if _is_image_file(p)]
        invalid_files = [p for p in files if not _is_image_file(p)]

        if not valid_images:
            raise ValueError(f"Classe sem imagens validas: {class_name}")
        if invalid_files:
            invalid_list = ", ".join(str(p) for p in invalid_files[:5])
            raise ValueError(
                f"Arquivos com extensao invalida em '{class_name}'. "
                f"Exemplos: {invalid_list}"
            )

        image_paths.extend(valid_images)
        labels.extend([class_name] * len(valid_images))

    if not image_paths:
        raise ValueError("Dataset vazio. Nenhuma imagem encontrada.")

    return image_paths, labels


def _build_label_map(class_names: List[str]) -> Dict[str, Dict[str, int]]:
    sorted_names = sorted(class_names)
    class_to_id = {name: idx for idx, name in enumerate(sorted_names)}
    id_to_class = {str(idx): name for name, idx in class_to_id.items()}
    return {"class_to_id": class_to_id, "id_to_class": id_to_class}


def _split_data(
    paths: List[Path],
    labels: List[str],
    seed: int,
) -> pd.DataFrame:
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.5,
        random_state=seed,
        stratify=temp_labels,
    )

    def _make_rows(p_list: List[Path], l_list: List[str], split: str) -> List[Dict[str, str]]:
        return [{"path": p.as_posix(), "label": l, "split": split} for p, l in zip(p_list, l_list)]

    rows = []
    rows.extend(_make_rows(train_paths, train_labels, "train"))
    rows.extend(_make_rows(val_paths, val_labels, "val"))
    rows.extend(_make_rows(test_paths, test_labels, "test"))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset splits and label map.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    args = parser.parse_args()

    paths = get_paths()
    image_paths, labels = _scan_raw_data(paths.data_raw)
    label_map = _build_label_map(list(set(labels)))

    df = _split_data(image_paths, labels, seed=args.seed)

    paths.data_artifacts.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.splits_csv, index=False)
    save_json(paths.label_map, label_map)

    print(f"Gerado: {paths.splits_csv}")
    print(f"Gerado: {paths.label_map}")
    print(f"Total imagens: {len(df)}")


if __name__ == "__main__":
    main()
