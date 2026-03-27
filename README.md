# Visionary Visual Search Engine

A high-performance, enterprise-grade visual search system for fashion e-commerce, built with PyTorch (ResNet50), FAISS, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF?style=flat-square)](https://github.com/facebookresearch/faiss)
[![Precision@5](https://img.shields.io/badge/Precision%405-98.15%25-22c55e?style=flat-square)](#evaluation-metrics)

---

## Overview

Visionary replaces traditional text-based product discovery with image-similarity search. Users upload any fashion item photo and the engine instantly retrieves the most visually similar items from a 44,000+ product catalogue.

Core Deep Learning Concepts Implemented:
* Transfer Learning: Pre-trained ResNet50 backbone from ImageNet
* Fine-tuning with Backpropagation: Domain-adapted on Fashion Product Images dataset
* Feature Embedding: 2048-dimensional visual feature vectors
* Vector Similarity Search: Facebook AI Similarity Search (FAISS)

---

## Architecture Flow

```mermaid
flowchart TD
    A[Input Query Image] --> B[Data Preprocessing]
    B --> C[ResNet50 Backbone]
    C --> D[2048-D Embedding Extractor]
    D --> E[(FAISS Vector Database)]
    E --> F[K-Nearest Neighbor Search]
    F --> G[Top N Visually Similar Results]
    style C fill:#2b3a42,stroke:#333,stroke-width:2px,color:#fff
    style E fill:#0f4c81,stroke:#333,stroke-width:2px,color:#fff
```

## System Statistics

| Component | Statistic |
|---|---|
| Dataset Size | 44,419 items |
| Embedding Dimensions | 2048-d |
| Inference Engine | FAISS IndexFlatL2 |
| UI Framework | Streamlit (Python) |
| Feature Extractor | ResNet50 (Fine-tuned) |

---

## Evaluation Metrics

The model was evaluated using Precision@5, measuring the proportion of retrieved items that match the ground-truth category of the query item.

| Metric | Score | Note |
|---|---|---|
| Precision@1 | 99.80% | Exact top match accuracy |
| Precision@5 | 98.15% | Top 5 retrieval accuracy |
| Mean Reciprocal Rank (MRR) | 0.985 | Ranking quality score |
| Search Latency | < 50ms | Per query on CPU |

### Final Training Performance (Cross Entropy)

```mermaid
xychart-beta
    title "Training Validation: Accuracy vs Epoch"
    x-axis "Epoch" [1, 2]
    y-axis "Accuracy (%)" 80 --> 100
    bar [87.3, 98.1]
    line [87.3, 98.1]
```

---

## Project Structure

```text
VISUAL_SEARCH_ENGINE/
├── data/
│   ├── raw/             
│   │   ├── images/          
│   │   └── styles.csv       
│   └── processed/
│       ├── index.bin        
│       └── image_metadata.pkl
├── notebooks/           
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb   
│   ├── 04_evaluation.ipynb
│   └── 05_inference.ipynb
├── src/                     
│   ├── data_utils.py        
│   ├── model.py             
│   ├── features.py          
│   └── inference.py         
├── app/
│   └── main_app.py          
├── models/
│   └── resnet50_finetuned.pth  
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start Guide

### 1. Clone the repository

```bash
git clone https://github.com/jay7205/VISUAL_SEARCH_ENGINE-.git
cd VISUAL_SEARCH_ENGINE-
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Get the Fashion Product Images (Small) dataset from Kaggle. Place the images/ folder and styles.csv inside data/raw/.

```bash
kaggle datasets download -d paramaggarwal/fashion-product-images-small -p data/raw --unzip
```

### 4. Run the deep learning pipeline

Execute the Jupyter notebooks in sequence:
* 01_data_exploration: Dataset inspection
* 02_feature_engineering: GPU-accelerated FAISS index generation
* 03_model_training: Fine-tune ResNet50 with backpropagation
* 04_evaluation: Calculate Precision@5 metrics
* 05_inference: End-to-end local search validation

### 5. Launch the Application

```bash
streamlit run app/main_app.py
```

Navigate to http://localhost:8501 to access the web interface.

---

## Technical Notes

* data/raw/images/ and data/processed/index.bin are excluded from Git due to file size. Re-run notebook 02 to generate the FAISS index locally.
* The system automatically maps computation to CUDA if a compatible GPU is detected, default falling back to CPU for FAISS queries.
* Pre-trained ResNet50 requires PyTorch >= 2.0 with torchvision >= 0.15.

## License

MIT License
