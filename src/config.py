from pathlib import Path

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
SPLITS_DIR = ROOT_DIR / "data" / "splits"
CKPT_DIR = ROOT_DIR / "checkpoints"
OUT_DIR = ROOT_DIR / "outputs"

SEED = 42
BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
IMG_SIZE = 224