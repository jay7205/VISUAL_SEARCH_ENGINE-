import os
import pickle
import numpy as np
import faiss
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from src.model import FeatureExtractor
from src.data_utils import list_images


class ImageDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            img = Image.open(path).convert('RGB')
            tensor = self.transform(img)
            return tensor, path
        except Exception:
            return torch.zeros((3, 224, 224)), ""


def generate_embeddings(image_dir='data/raw/images', output_dir='data/processed', index_dir='data/processed'):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)

    image_paths = list_images(image_dir)
    if not image_paths:
        print(f"No images found in {image_dir}")
        return

    dataset = ImageDataset(image_paths)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)

    fe = FeatureExtractor()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fe.model = fe.model.to(device)

    embeddings = []
    metadata = []

    print(f"Generating embeddings for {len(image_paths)} images on {device}...")

    with torch.no_grad():
        for batch_tensors, batch_paths in tqdm(dataloader, desc="Extracting Features"):
            batch_tensors = batch_tensors.to(device)
            features = fe.model(batch_tensors)
            features = torch.flatten(features, 1).cpu().numpy()

            for i in range(len(batch_paths)):
                if batch_paths[i] != "":
                    embeddings.append(features[i])
                    metadata.append(os.path.basename(batch_paths[i]))

    if not embeddings:
        print("Failed to generate any embeddings.")
        return

    embeddings = np.array(embeddings).astype('float32')

    metadata_path = os.path.join(output_dir, 'image_metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    index_path = os.path.join(index_dir, 'index.bin')
    faiss.write_index(index, index_path)

    print(f"Successfully generated FAISS index for {len(embeddings)} vectors.")
