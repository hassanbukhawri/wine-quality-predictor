# Wine Quality Predictor

A modular machine learning application that predicts wine quality score (3-9) and classifies wines as **Standard** or **Premium** using an ensemble of 5 models trained on the UCI Wine Quality dataset (red + white combined).

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-orange?logo=gradio)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

This project tackles wine quality prediction as two simultaneous tasks:

- **Multiclass classification**: Predict the exact quality score from 3 to 9
- **Binary classification**: Classify as Standard (score <= 5) or Premium (score >= 6)

Both tasks are run across 5 models, with results compared side by side in a wine-specific Gradio interface featuring a quality meter and premium probability gauge.

| Model | Notes |
|---|---|
| Random Forest | Balanced class weights, 300 estimators |
| XGBoost | Gradient boosted trees, learning rate 0.05 |
| Gradient Boosting | sklearn native implementation |
| Extra Trees | Low-variance ensemble, fast inference |
| Neural Network | MLP with early stopping, 3 hidden layers |

---

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/wine-quality-predictor.git
cd wine-quality-predictor
```

### 2. Create a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run
```bash
python main.py
```

Opens at `http://127.0.0.1:7860`

---

## Project Structure

```
wine-quality-predictor/
│
├── main.py            # Entry point
├── data_loader.py     # Download, merge, engineer features, scale
├── models.py          # Model definitions and training (both tasks)
├── evaluation.py      # Metrics, confusion matrix, ROC, heatmap, boxplots
├── ui.py              # All Gradio layout and callbacks
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Dataset

| Property | Detail |
|---|---|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/dataset/186/wine+quality) |
| Red samples | 1,599 |
| White samples | 4,898 |
| Total | 6,497 |
| Features | 11 physicochemical properties + wine type |
| Target | Quality score 3-9 and binary Standard/Premium |
| Train/Test split | 80/20 stratified |

---

## App Features

- **Wine Analyzer** — Input 11 physicochemical properties, get quality score and Premium probability from all 5 models with a visual quality meter and consensus indicator
- **Data Explorer** — Score distribution by wine type, feature correlation heatmap, interactive boxplot per feature across quality scores
- **Model Performance** — Full metrics table, confusion matrices, ROC curves
- **Feature Importance** — Ranked importance from all tree-based models
- **Dataset Info** — Feature descriptions and data source

---

## Requirements

```
gradio>=4.0.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
requests>=2.28.0
```

---

## Extending the Project

- [ ] Add SHAP values for per-prediction explainability
- [ ] Save trained models with `joblib` to avoid retraining on launch
- [ ] Add a threshold slider for the Standard/Premium boundary
- [ ] Deploy to Hugging Face Spaces
- [ ] Experiment with regression (predict exact score as continuous value)

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

- Dataset: [UCI ML Repository — Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)
- P. Cortez et al., 2009 — "Modeling wine preferences by data mining from physicochemical properties"
