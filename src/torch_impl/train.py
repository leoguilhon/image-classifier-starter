"""Training script."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.config import TrainConfig, get_paths
from src.common.io import load_json, read_splits_csv
from src.common.seed import set_seed
from src.data.dataset import ImageSplitDataset
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.torch_impl.model_factory import create_model


def _resolve_label_map(label_map_path: Path):
    data = load_json(label_map_path)
    class_to_id = data.get("class_to_id", {})
    id_to_class = data.get("id_to_class", {})
    if not class_to_id or not id_to_class:
        raise ValueError("label_map.json invalido.")
    return class_to_id, id_to_class


def _train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def _evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="val", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a ResNet18 classifier.")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--img-size", type=int, default=TrainConfig.img_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()

    set_seed(args.seed)
    paths = get_paths()
    paths.models_dir.mkdir(parents=True, exist_ok=True)

    class_to_id, _ = _resolve_label_map(paths.label_map)
    num_classes = len(class_to_id)

    df = read_splits_csv(paths.splits_csv)
    df["label"] = df["label"].map(class_to_id)

    train_ds = ImageSplitDataset(df, "train", transform=get_train_transforms(args.img_size))
    val_ds = ImageSplitDataset(df, "val", transform=get_eval_transforms(args.img_size))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = _evaluate(model, val_loader, device)

        print(f"Epoch {epoch}/{args.epochs} - loss={train_loss:.4f} - val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "num_classes": num_classes,
                    "img_size": args.img_size,
                },
                paths.best_model,
            )

    print(f"Melhor val_acc: {best_acc:.4f}")
    print(f"Checkpoint salvo em: {paths.best_model}")


if __name__ == "__main__":
    main()
