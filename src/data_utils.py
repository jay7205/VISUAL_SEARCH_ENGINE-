import torch
from torchvision import transforms
from PIL import Image
import os


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def load_image(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        transform = get_transform()
        img_tensor = transform(img)
        return img_tensor.unsqueeze(0)
    except Exception:
        return None


def list_images(directory):
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    image_paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(valid_extensions):
                image_paths.append(os.path.join(root, file))
    return image_paths


def download_dataset(dataset_name, target_dir):
    import subprocess
    os.makedirs(target_dir, exist_ok=True)
    print(f"Downloading {dataset_name} to {target_dir}...")
    try:
        subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', dataset_name, '-p', target_dir, '--unzip'],
            check=True
        )
        print("Download complete.")
    except Exception as e:
        print(f"Failed to download dataset: {e}")
