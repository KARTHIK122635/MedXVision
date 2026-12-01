import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

def test_classifier():
    print("Testing ImageNet pre-trained classifier for OOD detection...")
    # Load lightweight mobilenet_v3_small
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights).eval()
    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    test_files = [
        ("assets/test_samples/sample_cxr_1.png", "Real CXR 1"),
        (r"C:\Users\karth\Downloads\chest-xray-scan-26453663.webp", "Real CXR Webp"),
        ("assets/test_samples/user_football_test.png", "User Football Image"),
        ("assets/architecture_diagram.jpg", "Diagram / Non-CXR")
    ]

    for fpath, label in test_files:
        pil_img = Image.open(fpath).convert("RGB")
        tensor = preprocess(pil_img).unsqueeze(0)
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)[0]
            top5_probs, top5_ids = torch.topk(probs, 5)
        
        print(f"\n--- {label} ({fpath}) ---")
        for p, idx in zip(top5_probs, top5_ids):
            print(f"  {categories[idx]:30s}: {p.item():.4f}")

test_classifier()

