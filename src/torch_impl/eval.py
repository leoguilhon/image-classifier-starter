"""Evaluation script."""
import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.config import get_paths
from src.common.io import load_json, read_splits_csv, save_json
from src.common.metrics import compute_metrics, format_metrics_for_console
from src.data.dataset import ImageSplitDataset
from src.data.transforms import get_eval_transforms
from src.torch_impl.model_factory import create_model


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []
    for images, labels in tqdm(loader, desc="test", leave=False):
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        y_true.extend(labels.tolist())
        y_pred.extend(preds.cpu().tolist())
    return y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the best model on test split.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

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
    class_names = [id_to_class[str(i)] for i in range(len(class_to_id))]

    df = read_splits_csv(paths.splits_csv)
    df["label"] = df["label"].map(class_to_id)
    test_ds = ImageSplitDataset(df, "test", transform=get_eval_transforms(img_size=224))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(paths.best_model, map_location=device)
    num_classes = checkpoint.get("num_classes", len(class_to_id))
    img_size = checkpoint.get("img_size", 224)

    model = create_model(num_classes).to(device)
    model.load_state_dict(checkpoint["model_state"])

    test_ds.transform = get_eval_transforms(img_size=img_size)
    y_true, y_pred = _predict(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)

    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    save_json(paths.metrics_json, metrics)

    print("Resumo:")
    print(format_metrics_for_console(metrics))
    print(f"Relatorio salvo em: {paths.metrics_json}")


if __name__ == "__main__":
    main()
