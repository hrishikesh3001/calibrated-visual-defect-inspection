import argparse
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.calibration import TemperatureScaler, compute_brier, compute_ece
from src.config import BATCH_SIZE, CKPT_DIR, CLASSES, OUT_DIR, ROOT_DIR, SPLITS_DIR
from src.dataset import SteelDefectDataset
from src.mysql_logger import log_predictions
from src.train import build_model


def collect_logits(model, loader, device):
    model.eval()
    all_logits, all_labels, all_meta, latencies = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["pixel_values"].to(device)
            start = time.perf_counter()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000.0 / x.size(0)

            all_logits.append(logits.cpu())
            all_labels.append(batch["label"])
            latencies.extend([elapsed_ms] * x.size(0))
            for i in range(x.size(0)):
                all_meta.append((
                    batch["image_id"][i],
                    batch["brightness_bin"][i],
                    batch["contrast_bin"][i],
                ))
    return torch.cat(all_logits), torch.cat(all_labels), all_meta, float(np.mean(latencies))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["resnet18", "efficientnet_b0"], required=True)
    parser.add_argument("--log-mysql", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(SPLITS_DIR / "neu_cls_splits.csv")

    val_loader = DataLoader(SteelDefectDataset(df, "val", ROOT_DIR), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(SteelDefectDataset(df, "test", ROOT_DIR), batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(args.arch).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / f"{args.arch}_best.pt", map_location=device))

    val_logits, val_labels, _, _ = collect_logits(model, val_loader, device)
    scaler = TemperatureScaler().to(device)
    fitted_t = scaler.fit(val_logits.to(device), val_labels.to(device))

    test_logits, test_labels, test_meta, avg_latency_ms = collect_logits(model, test_loader, device)
    y_true = test_labels.numpy()

    probs_raw = F.softmax(test_logits, dim=1).numpy()
    with torch.no_grad():
        probs_cal = F.softmax(scaler(test_logits.to(device)).cpu(), dim=1).numpy()
    y_pred = np.argmax(probs_cal, axis=1)

    metrics = {
        "arch": args.arch,
        "temperature": round(fitted_t, 4),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "ece_before": compute_ece(probs_raw, y_true),
        "ece_after": compute_ece(probs_cal, y_true),
        "brier_before": compute_brier(probs_raw, y_true, len(CLASSES)),
        "brier_after": compute_brier(probs_cal, y_true, len(CLASSES)),
        "avg_latency_ms_per_image": round(avg_latency_ms, 3),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.arch}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    if args.log_mysql:
        rows = []
        for idx, (img_id, b_bin, c_bin) in enumerate(test_meta):
            pred_cls = CLASSES[int(y_pred[idx])]
            gt_cls = CLASSES[int(y_true[idx])]
            rows.append((
                img_id, "test", args.arch, "v1.0", fitted_t,
                pred_cls, float(probs_cal[idx, y_pred[idx]]), avg_latency_ms,
                b_bin, c_bin, gt_cls, int(pred_cls == gt_cls),
            ))
        log_predictions(rows)


if __name__ == "__main__":
    main()