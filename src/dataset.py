from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import CLASSES, DATA_DIR, IMG_SIZE, SEED, SPLITS_DIR


def build_splits(
    data_dir: Path = DATA_DIR,
    out_dir: Path = SPLITS_DIR,
    seed: int = SEED,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for cls in CLASSES:
        cls_dir = data_dir / cls
        for img_path in sorted(cls_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            rows.append({
                "image_id": img_path.stem,
                "path": str(img_path.relative_to(data_dir.parent.parent)),
                "label": cls,
                "brightness": float(np.mean(gray)),
                "contrast": float(np.std(gray)),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No valid images found under {data_dir}. Check your data/raw/<class>/ folders.")

    df["brightness_bin"] = pd.qcut(df["brightness"], q=3, labels=["low", "mid", "high"]).astype(str)
    df["contrast_bin"] = pd.qcut(df["contrast"], q=3, labels=["low", "mid", "high"]).astype(str)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )

    full_df = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    full_df.to_csv(out_dir / "neu_cls_splits.csv", index=False)
    return full_df


def get_transforms(split: str):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        norm,
    ])


class SteelDefectDataset(Dataset):
    def __init__(self, df: pd.DataFrame, split: str, root_dir: Path):
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = get_transforms(split)
        self.label_to_idx = {c: i for i, c in enumerate(CLASSES)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = cv2.imread(str(self.root_dir / row["path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Unable to read image: {self.root_dir / row['path']}")
        rgb = np.stack([img, img, img], axis=-1)
        tensor = self.transform(transforms.ToPILImage()(rgb))
        return {
            "pixel_values": tensor,
            "label": torch.tensor(self.label_to_idx[row["label"]], dtype=torch.long),
            "image_id": row["image_id"],
            "brightness_bin": row["brightness_bin"],
            "contrast_bin": row["contrast_bin"],
        }