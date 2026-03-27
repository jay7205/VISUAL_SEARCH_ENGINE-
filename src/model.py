import torch
import torch.nn as nn
from torchvision import models


class FeatureExtractor:
    def __init__(self, model_name='resnet50', weights_path=None):
        if model_name == 'resnet50':
            self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.model = nn.Sequential(*list(self.model.children())[:-1])

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def extract(self, img_tensor):
        with torch.no_grad():
            features = self.model(img_tensor)
        return features.flatten().numpy()
