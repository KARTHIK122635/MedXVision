import os
import torch
import torchvision.models as models
import torch.nn as nn

chk_path = os.path.join("Multiclass_checkpoints", "efficientnet_b3_best_val_loss.pth")
last_path = os.path.join("Multiclass_checkpoints", "efficientnet_b3_last_checkpoint.pth")

last_ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
print("image_size:", last_ckpt.get("image_size"))
print("batch_size:", last_ckpt.get("batch_size"))
print("labels:", last_ckpt.get("labels"))

# Load model
model = models.efficientnet_b3(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3, inplace=True),
    nn.Linear(in_features=1536, out_features=14, bias=True)
)

best_ckpt = torch.load(chk_path, map_location="cpu", weights_only=False)
model.load_state_dict(best_ckpt["model_state_dict"])
model.eval()
print("Model loaded successfully!")

# Test forward pass with dummy tensor
img_size = last_ckpt.get("image_size", 224)
dummy_input = torch.randn(1, 3, img_size, img_size)
with torch.no_grad():
    logits = model(dummy_input)
    probs = torch.sigmoid(logits)
print("Forward pass successful!")
print("Logits shape:", logits.shape)
print("Probabilities shape:", probs.shape)
print("Sample probs:", probs[0].numpy())

