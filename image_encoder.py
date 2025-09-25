import numpy as np
import joblib
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Initialize ResNet-18 without final classification layer
model = models.resnet18(pretrained=True)
model = nn.Sequential(*list(model.children())[:-1])  # Remove final FC layer
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_image_embedding(image_path: str) -> np.array:
    """Extract 512-d embedding from image using ResNet-18."""
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        embedding = model(input_tensor).squeeze().numpy()
    
    return embedding

def save_training_embeddings(image_paths, filepath='image_embeddings.pkl'):
    """Save embeddings for all training images."""
    embeddings = [get_image_embedding(path) for path in image_paths]
    joblib.dump(embeddings, filepath)
    return embeddings