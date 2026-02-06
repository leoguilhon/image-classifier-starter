"""Inference script for single image or folder."""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image

from src.common.config import get_paths
from src.common.io import load_json
from src.data.transforms import get_eval_transforms
from src.torch_impl.model_factory import create_model


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Caminho nao encontrado: {input_path}")
    return [p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS]


def _safe_print(text: str) -> None:
    """Print text safely on terminals with limited encoding."""
    encoding = sys.stdout.encoding or "utf-8"
    safe = text.encode(encoding, errors="backslashreplace").decode(encoding, errors="ignore")
    print(safe)


def _load_model(device: torch.device):
    paths = get_paths()
    if not paths.best_model.exists():
        raise FileNotFoundError(
            f"Checkpoint nao encontrado em {paths.best_model}. Rode o treino primeiro."
        )
    label_map = load_json(paths.label_map)
    class_to_id = label_map.get("class_to_id", {})
    id_to_class = label_map.get("id_to_class", {})
    if not class_to_id:
        raise ValueError("label_map.json invalido.")

    checkpoint = torch.load(paths.best_model, map_location=device)
    num_classes = checkpoint.get("num_classes", len(class_to_id))
    img_size = checkpoint.get("img_size", 224)

    model = create_model(num_classes).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    class_names = [id_to_class[str(i)] for i in range(len(class_to_id))]
    return model, class_names, img_size


@torch.no_grad()
def _predict_one(
    model: torch.nn.Module,
    image_path: Path,
    class_names: List[str],
    img_size: int,
    device: torch.device,
    topk: int,
) -> List[Tuple[str, float]]:
    transform = get_eval_transforms(img_size=img_size)
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    values, indices = torch.topk(probs, k=min(topk, len(class_names)))
    results = []
    for v, i in zip(values.tolist(), indices.tolist()):
        results.append((class_names[i], float(v)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on images.")
    parser.add_argument("--input", required=True, help="Arquivo ou pasta com imagens.")
    parser.add_argument("--topk", type=int, default=3, help="Top-k por imagem.")
    parser.add_argument("--out", type=str, default=None, help="Salvar JSON com resultados.")
    args = parser.parse_args()

    input_path = Path(args.input)
    images = _collect_images(input_path)
    if not images:
        raise ValueError("Nenhuma imagem encontrada para inferencia.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, img_size = _load_model(device)

    results: Dict[str, List[Dict[str, float]]] = {}
    for img_path in images:
        preds = _predict_one(model, img_path, class_names, img_size, device, args.topk)
        results[img_path.as_posix()] = [
            {"class": name, "prob": prob} for name, prob in preds
        ]
        _safe_print(f"Imagem: {img_path}")
        for name, prob in preds:
            _safe_print(f"  {name}: {prob:.4f}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        _safe_print(f"Resultados salvos em: {out_path}")


if __name__ == "__main__":
    main()
