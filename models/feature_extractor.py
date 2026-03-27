import torch
import torch.nn as nn
from torchvision import models

class FeatureExtractor:
    def __init__(self, model_name='resnet50'):
        """Initializes the pretrained model for feature extraction."""
        print(f"Loading {model_name}...")
        if model_name == 'resnet50':
            # Load pretrained ResNet50
            self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            # Remove the classification layer (fc layer)
            self.model = nn.Sequential(*list(self.model.children())[:-1])
        else:
            raise ValueError(f"Model {model_name} not supported.")
        
        self.model.eval()
        # Ensure no gradients are computed for inference
        for param in self.model.parameters():
            param.requires_grad = False
            
    def extract(self, img_tensor):
        """Extracts features from an image tensor."""
        with torch.no_grad():
            features = self.model(img_tensor)
        # Flatten the features: (1, 2048, 1, 1) -> (2048,)
        return features.flatten().numpy()

if __name__ == "__main__":
    # Quick test
    fe = FeatureExtractor()
    print("Model loaded successfully.")
    dummy_input = torch.randn(1, 3, 224, 224)
    features = fe.extract(dummy_input)
    print(f"Extracted features shape: {features.shape}")
