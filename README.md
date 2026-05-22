# 🏠 SemantIQ — Multimodal Housing Price Prediction

> A production-quality ML system that predicts house prices by fusing **house images** and **structured tabular features** using a deep multimodal neural network.

---

## 📐 Architecture

```
House Image (224×224×3)
    └─► ResNet-18 Backbone → ImageEncoder (256-d)
                                                    ┐
                                        Concat (384-d) → Fusion MLP → Price ($)
                                                    ┘
Tabular Features (10)
    └─► MLP TabularEncoder (128-d)
```

**Fusion strategy:** Late fusion — each modality is encoded independently, then concatenated and passed through a regression head.

---

## 📂 Project Structure

```
project/
├── data/
│   ├── housing_data.csv       ← synthetic dataset (generated)
│   └── images/                ← house images (generated)
├── src/
│   ├── __init__.py
│   ├── data_loader.py         ← PyTorch Dataset & DataLoader factory
│   ├── preprocessing.py       ← cleaning, encoding, scaling pipeline
│   ├── image_model.py         ← ResNet-18 image encoder
│   ├── tabular_model.py       ← MLP tabular encoder
│   ├── multimodal_model.py    ← fusion model
│   ├── train.py               ← training loop + early stopping
│   ├── evaluate.py            ← metrics + diagnostic plots
│   └── utils.py               ← logger, metrics, checkpoints, plots
├── app/
│   └── streamlit_app.py       ← professional Streamlit UI
├── models/                    ← saved checkpoints & artifacts (auto-created)
├── generate_data.py           ← synthetic dataset generator
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate synthetic dataset

```bash
python generate_data.py
```

This creates:
- `data/housing_data.csv` — 1,000 rows with 10 features + price
- `data/images/` — 1,000 synthetic house images (224×224 JPEGs)

### 3. Train the model

```bash
python -m src.train
```

Outputs saved to `models/`:
- `best_model.pth` — best validation checkpoint
- `scaler.pkl`, `label_encoders.pkl`, `target_scaler.pkl` — preprocessing artifacts
- `loss_curves.png` — train/val loss plot
- `training_history.json` — epoch-level metrics

### 4. Evaluate

```bash
python -m src.evaluate
```

Prints MAE, RMSE, R² in both scaled and original price space.
Saves `models/pred_vs_actual.png`.

### 5. Launch the UI

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

---

## 🧠 Model Details

| Component         | Architecture                              |
|-------------------|-------------------------------------------|
| Image Encoder     | ResNet-18 + Projection MLP → 256-d        |
| Tabular Encoder   | 3-layer MLP (256→256→128)                 |
| Fusion Head       | 2-layer MLP (384→256→128→1)               |
| Loss Function     | MSE (scaled target)                       |
| Optimizer         | AdamW (lr=1e-4, wd=1e-4)                  |
| LR Schedule       | CosineAnnealingLR                         |
| Regularization    | BatchNorm + Dropout (0.3) + Grad Clip     |
| Early Stopping    | Patience = 8 epochs                       |

---

## 📊 Tabular Features

| Feature          | Type        | Description                    |
|------------------|-------------|--------------------------------|
| area_sqm         | Numerical   | Total floor area (sqm)         |
| rooms            | Numerical   | Number of bedrooms             |
| bathrooms        | Numerical   | Number of bathrooms            |
| kitchens         | Numerical   | Number of kitchens             |
| garage_capacity  | Numerical   | Cars in garage                 |
| floors           | Numerical   | Number of stories              |
| length_m         | Numerical   | House length (m)               |
| width_m          | Numerical   | House width (m)                |
| age_years        | Numerical   | Age of property                |
| location         | Categorical | Downtown/Suburb/Rural/etc.     |

---

## 🖥 Streamlit UI Features

- Sidebar sliders for all 10 property features
- Image upload (optional — falls back to neutral placeholder)
- Real-time price prediction with confidence range
- Feature value driver breakdown
- Dark professional theme

---

## 📋 Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0
- torchvision ≥ 0.15
- CUDA (optional — runs on CPU too)

---

## 🔧 Configuration

Edit `CONFIG` dict in `src/train.py` to adjust:
- `num_epochs`, `batch_size`, `learning_rate`
- `img_embedding_dim`, `tab_embedding_dim`
- `freeze_backbone` (True = faster training, lower accuracy)
- `patience` (early stopping)

---

## 📁 Author

Built as a portfolio-level multimodal ML project demonstrating:
- Clean modular PyTorch architecture
- Transfer learning (ResNet-18)
- Multimodal late fusion
- Production-ready Streamlit UI
- Reproducible preprocessing pipeline
# Pahse-2-Task-3-Multimodal-ML-Housing-Price-Prediction-Usin-Images-Tabular-Data
