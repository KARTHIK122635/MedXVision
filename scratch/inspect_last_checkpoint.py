import os
import torch

chk_path = os.path.join("Multiclass_checkpoints", "efficientnet_b3_last_checkpoint.pth")
ckpt = torch.load(chk_path, map_location="cpu", weights_only=False)
print("Top-level keys in last_checkpoint:", list(ckpt.keys()), flush=True)
for k in ckpt.keys():
    if k in ["epoch", "val_loss", "best_val_loss", "classes", "labels", "metrics", "history", "config"]:
        print(f"  {k}:", ckpt[k], flush=True)

