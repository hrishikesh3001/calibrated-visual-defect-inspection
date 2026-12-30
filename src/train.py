import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from src.config import BATCH_SIZE, CKPT_DIR, CLASSES, EPOCHS, LR, ROOT_DIR, SEED, SPLITS_DIR
from src.dataset import SteelDefectDataset, build_splits


def build_model(arch: str, num_classes: int = len(CLASSES)) -> nn.Module:
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["resnet18", "efficientnet_b0"], required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits_path = SPLITS_DIR / "neu_cls_splits.csv"
    df = pd.read_csv(splits_path) if splits_path.exists() else build_splits()

    train_ds = SteelDefectDataset(df, "train", ROOT_DIR)
    val_ds = SteelDefectDataset(df, "val", ROOT_DIR)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = build_model(args.arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            x = batch["pixel_values"].to(device)
            y = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["pixel_values"].to(device)
                y = batch["label"].to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        val_acc = correct / max(total, 1)
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), CKPT_DIR / f"{args.arch}_best.pt")

        print(f"[{args.arch}] Epoch {epoch:02d}/{args.epochs:02d} | val_acc={val_acc:.4f} | best={best_acc:.4f}")


if __name__ == "__main__":
    main()