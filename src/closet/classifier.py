"""
Part 1: Virtual Closet Engine - Clothing Attribute Classifier

Uses transfer learning on a pre-trained MobileNetV3-Small backbone in PyTorch.
Designed to be trained quickly on a free Google Colab T4 GPU and run
fast inference locally on a standard CPU.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Standard classes matching a starter Fashion-MNIST / custom closet setup
DEFAULT_CLASSES: List[str] = [
    "t-shirt/top",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle boot",
]

# ImageNet normalization stats (required because MobileNetV3 was pre-trained on ImageNet)
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def build_classifier(num_classes: int = len(DEFAULT_CLASSES), pretrained: bool = True) -> nn.Module:
    """
    Loads MobileNetV3-Small and replaces its final classification head
    to match the number of clothing categories in our virtual closet.
    """
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)

    # Freeze early feature extraction layers so we only train the new head initially
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace the final Linear layer inside model.classifier
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    return model


def predict_garment(
    image_path: str,
    model_weights_path: str = "models/closet_mobilenetv3.pth",
    classes: List[str] = DEFAULT_CLASSES,
    device: str = "cpu",
) -> Tuple[str, float, Dict[str, float]]:
    """
    Runs local CPU inference on a single cleaned garment image from preprocess.py.
    Returns (predicted_label, confidence_score, top_3_probabilities).
    """
    try:
        model = build_classifier(num_classes=len(classes), pretrained=False)
        state_dict = torch.load(model_weights_path, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        # Load image and apply transforms + add batch dimension (1, 3, 224, 224)
        img = Image.open(image_path).convert("RGB")
        input_tensor = INFERENCE_TRANSFORM(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)

        top_probs, top_indices = torch.topk(probabilities, k=min(3, len(classes)))
        top_3 = {classes[idx.item()]: round(prob.item(), 4) for prob, idx in zip(top_probs, top_indices)}

        best_label = classes[top_indices[0].item()]
        best_conf = round(top_probs[0].item(), 4)
        return best_label, best_conf, top_3

    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Missing file during prediction ({e}). "
            "Make sure you have trained the model in Colab and placed the .pth file in models/."
        )


if __name__ == "__main__":
    sample_img = Path("data/processed/sample_shirt_clean.jpg")
    weights_file = Path("models/closet_mobilenetv3.pth")

    if sample_img.exists() and weights_file.exists():
        label, conf, top3 = predict_garment(str(sample_img), str(weights_file))
        print(f"Prediction: {label} ({conf * 100:.1f}% confidence)")
        print(f"Top 3: {top3}")
    else:
        print("Ready for inference! Place your trained weights at models/closet_mobilenetv3.pth")