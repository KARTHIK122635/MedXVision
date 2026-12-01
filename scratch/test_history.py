import os
import torch
import pandas as pd

chk_path = os.path.join("Multiclass_checkpoints", "efficientnet_b3_last_checkpoint.pth")
if not os.path.exists(chk_path):
    chk_path = os.path.join("Multiclass_checkpoints", "efficientnet_b3_best_val_loss.pth")

ckpt = torch.load(chk_path, map_location="cpu", weights_only=False)
history = ckpt.get("history", {})

epochs = list(range(1, len(history.get("train_loss", [])) + 1))
df = pd.DataFrame({
    "Epoch": epochs,
    "Train Loss": [round(x, 4) for x in history.get("train_loss", [])],
    "Val Loss": [round(x, 4) for x in history.get("val_loss", [])],
    "Train Acc (%)": [round(x * 100, 2) for x in history.get("train_acc", [])],
    "Val Acc (%)": [round(x * 100, 2) for x in history.get("val_acc", [])],
    "Learning Rate": [f"{x:.2e}" for x in history.get("lr", [])]
})
print(df.to_string())

