# Calibrated Deep Learning Pipeline for Automated Visual Defect Inspection

End-to-end Convolutional Neural Network (CNN) pipeline for steel surface defect classification on the NEU-CLS dataset (1,800 grayscale 200×200 images across 6 defect classes), featuring post-hoc temperature scaling, Grad-CAM diagnostic overlays, and a MySQL schema for subgroup error analytics.

## Dataset & Split

- **Source:** NEU-CLS steel surface defect dataset (300 images per class; 1,800 total).
- **Classes:**
  - Crazing
  - Inclusion
  - Patches
  - Pitted Surface
  - Rolled-in Scale
  - Scratches
- **Local layout (ignored by Git):** `data/raw/<class>/`
- **Stratified split:** `data/splits/neu_cls_splits.csv`
  - Train: 1,260 images (70%)
  - Validation: 270 images (15%)
  - Test: 270 images (15%, 45 per class)
- **Subgroup metadata:** Tertile `brightness_bin` and `contrast_bin` computed from grayscale pixel statistics (low, mid, high).

## Repository Structure

```text
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   └── README.md
├── docs/
│   └── <your-presentation>.pptx
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── calibration.py
│   ├── gradcam.py
│   ├── mysql_logger.py
│   ├── train.py
│   └── evaluate.py
└── sql/
    └── schema_and_queries.sql
```

## Setup & Reproduction

Create a virtual environment, activate it, install dependencies, and generate the stratified dataset splits.

**PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "from src.dataset import build_splits; df = build_splits(); print(df['split'].value_counts())"
```

## Training

Both CNN architectures were trained for 10 epochs on CPU using the following configuration:

- **Optimizer:** AdamW
- **Learning Rate Scheduler:** CosineAnnealingLR
- **Epochs:** 10
- **Architectures:** ResNet-18 and EfficientNet-B0

**PowerShell:**

```powershell
python -m src.train --arch resnet18 --epochs 10
python -m src.train --arch efficientnet_b0 --epochs 10
```

### Validation Performance

Both architectures achieved a peak validation accuracy of **100% (1.0000)**.

- **ResNet-18:** Reached 1.0000 validation accuracy from Epoch 7.
- **EfficientNet-B0:** Reached 1.0000 validation accuracy from Epoch 5.

## Evaluation

Both trained models were evaluated on the held-out test set containing 270 images (45 images per class).

**PowerShell:**

```powershell
python -m src.evaluate --arch resnet18
python -m src.evaluate --arch efficientnet_b0
```

Evaluation metrics are stored in:

`outputs/*_metrics.json`

## Held-Out Test Results

| Metric                       | ResNet-18         | EfficientNet-B0      |
| ---------------------------- | ----------------- | -------------------- |
| **Test Accuracy**            | 99.26% (268/270)  | **99.63% (269/270)** |
| Macro Precision              | 0.9929            | **0.9964**           |
| Macro Recall                 | 0.9926            | **0.9963**           |
| Macro F1                     | 0.9926            | **0.9963**           |
| Weighted F1                  | 0.9926            | **0.9963**           |
| Temperature ($T$)            | 0.9975            | 0.9990               |
| ECE (Before → After)         | 0.00417 → 0.00419 | 0.00427 → 0.00427    |
| Brier Score (Before → After) | 0.00953 → 0.00953 | 0.00770 → 0.00769    |
| Avg. CPU Latency / Image     | 30.61 ms          | **28.64 ms**         |

![Model Comparison](docs/figures/model_comparison.png)
![Confusion Matrices](docs/figures/confusion_matrices.png)
![Calibration Summary](docs/figures/calibration_summary.png)

### Key Observations

- **ResNet-18** achieved 99.26% test accuracy, correctly classifying 268 out of 270 test images.
- **EfficientNet-B0** achieved 99.63% test accuracy, correctly classifying 269 out of 270 test images.
- EfficientNet-B0 demonstrated slightly better classification performance across macro precision, recall, F1-score, and weighted F1-score.
- EfficientNet-B0 also recorded lower average CPU inference latency (28.64 ms/image) compared to ResNet-18 (30.61 ms/image).
- Both models demonstrated strong calibration, with Expected Calibration Error (ECE) values near 0.0042.

## Error Breakdown (Confusion Matrix Notes)

### ResNet-18

- **Total errors:** 2 out of 270 test images.
- Both misclassified samples belonged to the `scratches` class.
- Both samples were incorrectly predicted as `inclusion`.

### EfficientNet-B0

- **Total errors:** 1 out of 270 test images.
- The misclassified sample belonged to the `scratches` class.
- The sample was incorrectly predicted as `inclusion`.

### Calibration Takeaway

Validation logits were already tightly calibrated, with:

- Temperature values close to 1.0 ($T \approx 1.0$).
- Expected Calibration Error (ECE) approximately 0.0042.
- Minimal changes in ECE and Brier Score after temperature scaling.

As a result, post-hoc temperature scaling produced only minor adjustments to the models' predicted confidence values.

The remaining classification challenge is primarily associated with the decision boundary between the `scratches` and `inclusion` defect classes.

## Conclusion

This project demonstrates an end-to-end deep learning pipeline for automated steel surface defect classification using ResNet-18 and EfficientNet-B0.

Both architectures achieved high classification accuracy on the held-out NEU-CLS test set, with EfficientNet-B0 obtaining the highest accuracy of **99.63%**.

The pipeline combines:

- CNN-based defect classification.
- Stratified dataset splitting.
- Post-hoc temperature scaling for confidence calibration.
- Grad-CAM diagnostic overlays for model interpretability.
- MySQL schema support for subgroup error analytics.
- Evaluation using accuracy, precision, recall, F1-score, calibration metrics, and CPU inference latency.

The results indicate that both models perform strongly on the NEU-CLS dataset, while the remaining errors highlight the importance of examining visually similar defect categories, particularly `scratches` and `inclusion`.
