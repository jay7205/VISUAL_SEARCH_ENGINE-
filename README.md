# 🔍 Visionary — Visual Search Engine

> A high-performance, enterprise-grade visual search system for fashion e-commerce, built with PyTorch (ResNet50), FAISS, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF?style=flat-square)](https://github.com/facebookresearch/faiss)
[![Precision@5](https://img.shields.io/badge/Precision%405-98.15%25-22c55e?style=flat-square)](#evaluation)

---

## 🚀 Overview

Visionary replaces traditional text-based product discovery with **image-similarity search**. Users upload any fashion item photo and the engine instantly retrieves the most visually similar items from a 44,000+ product catalogue.

**Core Deep Learning Concepts Implemented:**
- ✅ **Transfer Learning** — Pre-trained ResNet50 backbone from ImageNet
- ✅ **Fine-tuning with Backpropagation** — Domain-adapted on Fashion Product Images dataset (Kaggle)
- ✅ **Feature Embedding** — 2048-dimensional visual feature vectors
- ✅ **Vector Similarity Search** — Facebook AI Similarity Search (FAISS)

---

## 📁 Project Structure

```
VISUAL SEARCH ENGINE (DL)/
│
├── data/
│   ├── raw/
│   │   ├── images/          # 44k+ fashion product images
│   │   └── styles.csv       # Metadata (category, colour, season)
│   └── processed/
│       ├── index.bin        # FAISS vector index (auto-generated)
│       └── image_metadata.pkl
│
├── notebooks/               # 🧠 Full Deep Learning Workflow
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb   ← Backpropagation here
│   ├── 04_evaluation.ipynb
│   └── 05_inference.ipynb
│
├── src/                     # ⚙️ Reusable Business Logic
│   ├── data_utils.py        # Image loading & transforms
│   ├── model.py             # ResNet50 FeatureExtractor class
│   ├── features.py          # Batched embedding generation (GPU)
│   └── inference.py         # VisualSearchEngine (FAISS search)
│
├── app/
│   └── main_app.py          # 🎨 Production Streamlit UI
│
├── models/
│   └── resnet50_finetuned.pth  # Saved model weights (after training)
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/visual-search-engine.git
cd visual-search-engine
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Get the **Fashion Product Images (Small)** dataset from Kaggle:

```bash
kaggle datasets download -d paramaggarwal/fashion-product-images-small -p data/raw --unzip
```

Or manually download from: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

Place the `images/` folder and `styles.csv` inside `data/raw/`.

### 4. Run the deep learning pipeline (Notebooks)

Run each notebook in order:

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | EDA — class distribution, image samples |
| `02_feature_engineering.ipynb` | GPU-accelerated FAISS index generation |
| `03_model_training.ipynb` | Fine-tune ResNet50 with backpropagation |
| `04_evaluation.ipynb` | Precision@K evaluation |
| `05_inference.ipynb` | End-to-end inference examples |

### 5. Launch the UI

```bash
streamlit run app/main_app.py
```

Open **http://localhost:8501** 🎉

---

## 🧠 Deep Learning Architecture

```
Input Image (224×224×3)
        ↓
  ResNet50 Backbone
  (pretrained ImageNet)
        ↓
  Fine-tuned FC Layer
  (→ 7 classes: Apparel, Footwear, etc.)
        ↓
  [Remove FC] → 2048-d Feature Vector
        ↓
  FAISS IndexFlatL2
  (44,419 vectors, ~364MB)
        ↓
  Top-K Nearest Neighbours
```

**Training Details:**
- Optimizer: Adam (lr=0.0001)
- Loss: Cross Entropy
- Epochs: 2 (demo) — extendable for higher accuracy
- Hardware: CUDA GPU (auto-detected)

---

## 📊 Evaluation

Evaluated using **Precision@5** — proportion of retrieved items matching the query's category.

| Metric | Score |
|---|---|
| Precision@5 | **98.15%** |
| Index Size | 44,419 items |
| Feature Dimensions | 2048 |
| Search Backend | FAISS IndexFlatL2 |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch 2.x, torchvision |
| Model | ResNet50 (ImageNet pre-trained) |
| Vector Search | FAISS (Facebook AI) |
| UI | Streamlit |
| Data Processing | Pandas, PIL, NumPy |
| Notebooks | Jupyter |

---

## 📝 Notes

- `data/raw/images/` and `data/processed/index.bin` are **excluded from Git** (see `.gitignore`) due to file size. Run the notebooks to regenerate them.
- Training can be extended beyond 2 epochs in `03_model_training.ipynb` for improved accuracy.
- The system automatically detects and uses CUDA GPU if available.

---

## 📄 License

MIT License — free to use for academic and personal projects.
