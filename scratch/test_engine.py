import os
import sys
sys.path.insert(0, os.path.abspath("."))

import torch
import torchvision.models as models
import torch.nn as nn
from pipeline.model_registry import MULTICLASS_DIR, EFFICIENTNET_LABEL_ORDER, DISEASE_DISPLAY_NAMES
from pipeline.preprocessor import preprocess_multiclass_efficientnet
import numpy as np

# Test loading
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = models.efficientnet_b3(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3, inplace=True),
    nn.Linear(in_features=1536, out_features=14, bias=True)
)

ckpt_path = os.path.join(MULTICLASS_DIR, "efficientnet_b3_best_val_loss.pth")
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device)
model.eval()

# Dummy test image
dummy_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
dummy_tensor = preprocess_multiclass_efficientnet(dummy_rgb).to(device)

with torch.no_grad():
    logits = model(dummy_tensor)
    probs = torch.sigmoid(logits)[0].cpu().numpy()

print("Inference completed successfully!")
for label, prob in zip(EFFICIENTNET_LABEL_ORDER, probs):
    disp = DISEASE_DISPLAY_NAMES.get(label, label)
    print(f"  {disp:20s}: {prob:.4f}")

