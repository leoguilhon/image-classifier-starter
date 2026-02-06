"""Model factory for torchvision models."""
import torch
from torchvision.models import ResNet18_Weights, resnet18


def create_model(num_classes: int) -> torch.nn.Module:
    """Create a ResNet18 model with replaced final layer."""
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, num_classes)
    return model
