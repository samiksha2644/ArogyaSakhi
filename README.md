# Multimodal PCOS / PCOD Detection

> **End-to-end PyTorch project** that fuses *Ovarian Ultrasound Images* and
> *Tabular Clinical / Biochemical Parameters* for binary PCOS screening,
> with **Modality-Dropout** (works even without ultrasound), **Dual XAI**
> (Grad-CAM + SHAP), **Baseline Comparisons**, and **ONNX Edge Export**.

---

## 📁 Project Structure

```
pcos-multimodal-detection/
├── data/                                   # Kaggle PCOS datasets
│   ├── PCOS_data_without_infertility.xlsx  # Tabular clinical data (.xlsx or .csv auto-detected)
│   └── ultrasound/                         # (or utlrasound/ / images/)
│       ├── train/
│       │   ├── infected/                   # PCOS-positive ultrasound scans
│       │   └── notinfected/                # PCOS-negative (notinfected/ or uninfected/)
│       └── test/
│           ├── infected/
│           └── notinfected/
├── src/
│   ├── dataset.py              # Auto-discovery, MD5 image deduplication, CLAHE preprocessing, pairing
│   ├── models.py               # EfficientNet-B0/MobileNetV2 encoder, Residual MLP, Gated Fusion
│   ├── baselines.py            # XGBoost, Random Forest, Logistic Regression, CNN-only
│   ├── train.py                # Zero-leakage 5-fold CV, Focal Loss, early stopping
│   ├── evaluate.py             # Metrics, ROC curves, confusion matrices, results CSV
│   ├── explainability.py       # Grad-CAM heatmaps + SHAP summary / force plots
│   └── export_onnx.py          # ONNX FP32 / INT8 export + CPU latency benchmark
├── app.py                      # Streamlit clinical demo UI (Risk score, Grad-CAM, live SHAP)
├── outputs/                    # Generated during training
│   ├── checkpoints/            # Fold weights, tabular_preprocessor_fold*.pkl, feature_names.json
│   ├── baselines/              # Pickled XGBoost models per fold
│   ├── plots/                  # ROC comparison & confusion matrices (300 DPI)
│   ├── gradcam/                # Grad-CAM overlay PNGs
│   ├── shap/                   # SHAP summary + force plots
│   ├── onnx/                   # FP32 and INT8 ONNX models
│   ├── results_summary.csv     # Full 5-fold comparison table
│   └── experiment_summary.txt  # Dataset counts, deduplication stats & ONNX benchmarks
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
cd pcos-multimodal-detection
pip install -r requirements.txt
```

### 2. Verify the pipeline (synthetic dry-run)

```bash
python src/train.py --synthetic-dry-run
```

This generates **120 synthetic samples**, trains all models for **2 folds × 3
epochs**, produces evaluation plots, Grad-CAM heatmaps, SHAP explanations, and
exports ONNX models — all in one command.

### 3. Train on real Kaggle data

Download the datasets:

| Dataset | Link |
|---------|------|
| **PCOS Tabular** (541 patients, 41 clinical features) | [Kaggle – PCOS Data](https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos) |
| **PCOS Ultrasound** (`infected` / `notinfected`) | [Kaggle – PCOS Detection](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images) |

Place files in `data/`:
- `data/<tabular_file.xlsx or .csv>` (e.g., `data/PCOS_data_without_infertility.xlsx`)
- `data/ultrasound/train/` and `data/ultrasound/test/` containing `infected/` and `notinfected/` (or `uninfected/`) folders

> **Zero-Leakage Pipeline**: `src/dataset.py` recursively scans `train/` and `test/`, deduplicates identical image MD5 hashes, and `src/train.py` fits `TabularPreprocessor` and runs `class_stratified_pairing` strictly inside each fold.

Then run:

```bash
python src/train.py --epochs 10 --patience 4 --folds 5 --batch-size 32 --lr 1e-4
```

### 4. Launch the clinical demo

```bash
streamlit run app.py
```

Displays the predicted PCOS risk score, Grad-CAM ultrasound overlay (when an image is uploaded), and live SHAP top-10 clinical feature contributions.

---

## 🏗️ Architecture

```
 Ultrasound Image ──► EfficientNet-B0 ──► 128-d L2-norm ──┐
                                                           ├─► Modality Dropout
 Clinical Features ──► Residual MLP   ──► 128-d L2-norm ──┘
                                                           │
                                               Gated Attention Fusion (256-d)
                                                           │
                                               Dense → Dense → σ
                                                           │
                                                     PCOS Probability
```

**Modality Dropout** randomly zeroes the image embedding ($p = 0.3$) or
tabular embedding ($p = 0.1$) during training, so the model learns to predict
accurately even when only clinical parameters are available (simulating
low-resource clinics without ultrasound).

---

## 📊 Baseline Comparison & Results

All models are evaluated on the **same zero-leakage stratified 5-fold splits** (`541` tabular records, `1,922` deduplicated ultrasound scans):

### 5-Fold Cross-Validation Results (`outputs/results_summary.csv`)

| Model | Modality | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Brier Score |
|-------|----------|----------|-----------|--------|-------------|----|---------|-------------|
| **Multimodal (Full)** | Image + Clinical | 0.7338 | 0.5514 | **1.0000** | 0.6044 | 0.7108 | **0.9758** | 0.2100 |
| **Multimodal (No Image)** | Clinical only (masked image) | 0.5601 | 0.4116 | 0.8023 | 0.4423 | 0.5441 | 0.6267 | 0.2563 |
| **CNN-Only (Image)** | Image-only (EfficientNet-B0) | 0.7560 | 0.6552 | 0.5367 | 0.8626 | 0.5901 | 0.8262 | 0.2336 |
| **XGBoost (Tabular)** | Tabular-only | **0.9057** | 0.8706 | 0.8362 | 0.9396 | **0.8530** | 0.9536 | **0.0759** |
| **Random Forest (Tabular)** | Tabular-only | 0.8928 | **0.8889** | 0.7684 | **0.9533** | 0.8242 | 0.9548 | 0.0876 |
| **Logistic Regression (Tabular)** | Tabular-only | 0.8928 | 0.8480 | 0.8192 | 0.9286 | 0.8333 | 0.9439 | 0.0784 |

### ROC Curve Comparison

![ROC Curve Comparison](outputs/plots/roc_comparison.png)

Results are saved to `outputs/results_summary.csv` and 300 DPI plots to `outputs/plots/`.

---

## 🔬 Explainability

- **Grad-CAM**: Highlights salient ultrasound regions driving the PCOS
  prediction (saved to `outputs/gradcam/`).
- **SHAP**: Quantifies each clinical feature's contribution (saved to `outputs/shap/` and rendered live in `app.py`).

---

## 📦 ONNX Edge Deployment

```bash
python src/export_onnx.py --checkpoint outputs/checkpoints/multimodal_fold0.pt --tabular-dim 41
```

Exports FP32 and INT8-quantised ONNX models with logged file size (MB) and
single-patient CPU latency (ms) for resource-constrained edge devices.

---

## 🔧 Key Flags

| Flag | Description |
|------|-------------|
| `--synthetic-dry-run` | Generate dummy data, run full pipeline |
| `--data-dir DIR` | Root data directory (default `data`) |
| `--csv-path PATH` | Explicit path to `.xlsx` or `.csv` tabular file (optional) |
| `--image-dir DIR` | Explicit path to ultrasound image root (optional) |
| `--backbone mobilenet_v2` | Use MobileNetV2 instead of EfficientNet-B0 |
| `--epochs N` | Training epochs per fold (default 50) |
| `--folds K` | Number of CV folds (default 5) |
| `--batch-size B` | Batch size (default 16) |
| `--patience P` | Early-stopping patience (default 10) |
| `--seed S` | Global random seed (default 42) |

---

## 📄 License

MIT

---

## 📚 Citation

If you use this codebase in your research, please cite:

```bibtex
@software{pcos_multimodal_2024,
  title   = {Multimodal PCOS Detection with Modality Dropout and Dual XAI},
  year    = {2024},
  url     = {https://github.com/your-username/pcos-multimodal-detection}
}
```
