import os
import pickle
import faiss
import numpy as np
from src.model import FeatureExtractor
from src.data_utils import get_transform
from PIL import Image


class VisualSearchEngine:
    def __init__(self, index_path='data/processed/index.bin', metadata_path='data/processed/image_metadata.pkl'):
        self.fe = FeatureExtractor()
        self.index = None
        self.metadata = None

        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)

        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)

    def search(self, image, top_k=5, k=None):
        if k is not None:
            top_k = k
        if self.index is None or self.metadata is None:
            return []

        if isinstance(image, str):
            image = Image.open(image).convert('RGB')

        transform = get_transform()
        img_tensor = transform(image).unsqueeze(0)

        features = self.fe.extract(img_tensor).astype('float32').reshape(1, -1)
        distances, indices = self.index.search(features, top_k)

        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx != -1:
                img_name = os.path.basename(self.metadata[idx])
                results.append({
                    "image": img_name,
                    "image_path": self.metadata[idx],
                    "distance": float(distances[0][i])
                })
        return results
