import os
import torchvision
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

def download_and_extract_fashion_mnist(target_dir='data/raw/images', num_images=5000):
    """
    Downloads FashionMNIST and saves a subset of images to disk
    so the visual search engine pipeline can be tested without Kaggle auth.
    """
    os.makedirs(target_dir, exist_ok=True)
    
    print("Downloading FashionMNIST dataset...")
    # Download FashionMNIST
    dataset = torchvision.datasets.FashionMNIST(
        root='./data/fashion_mnist_temp', 
        train=True, 
        download=True, 
        transform=transforms.ToTensor()
    )
    
    class_names = dataset.classes
    print(f"Extracting {num_images} images to {target_dir}...")
    
    for i in tqdm(range(min(num_images, len(dataset)))):
        image_tensor, label_idx = dataset[i]
        class_name = class_names[label_idx].replace(' ', '_').lower()
        
        # Convert tensor to PIL Image
        img_pil = transforms.ToPILImage()(image_tensor).convert("RGB")
        
        # Save image
        img_path = os.path.join(target_dir, f"{class_name}_{i}.jpg")
        img_pil.save(img_path)
        
    print(f"Successfully saved {num_images} images to {target_dir}")

if __name__ == "__main__":
    download_and_extract_fashion_mnist()
