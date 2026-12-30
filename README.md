# Calibrated Deep Learning Pipeline for Automated Visual Defect Inspection and Subgroup Drift Analytics

End-to-end computer-vision workflow on **NEU-CLS** (1,800 grayscale 200×200 steel-surface images across 6 defect classes) comparing **ResNet-18** and **EfficientNet-B0** with post-hoc temperature scaling, Grad-CAM visual diagnostics, and MySQL subgroup analytics.

## Repository Structure

- `src/` — Dataset splitting, training, calibration, Grad-CAM, MySQL logging, and evaluation scripts
- `sql/` — MySQL schema and subgroup error queries
- `docs/` — Presentation deck (5–6 slides for Imarticus evaluation)
- `data/README.md` — Dataset notes and expected local directory layout

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
