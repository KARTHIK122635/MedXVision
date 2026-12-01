import os
import sys

print("Python executable:", sys.executable, flush=True)

import torch
print("PyTorch version:", torch.__version__, flush=True)

import torchvision
print("torchvision version:", torchvision.__version__, flush=True)

chk_path = os.path.join("Multiclass_checkpoints", "efficientnet_b3_best_val_loss.pth")
print(f"Loading {chk_path}...", flush=True)

ckpt = torch.load(chk_path, map_location="cpu", weights_only=False)
print("Type of ckpt:", type(ckpt), flush=True)

if isinstance(ckpt, dict):
    print("Top-level keys:", list(ckpt.keys()), flush=True)
    for k in ckpt.keys():
        if k in ["epoch", "val_loss", "best_val_loss", "classes", "class_names", "labels", "metrics", "history", "config", "arch", "model_name"]:
            print(f"  {k}:", ckpt[k], flush=True)
        elif "state_dict" in k or k == "model":
            val = ckpt[k]
            if isinstance(val, dict):
                print(f"  {k} has {len(val)} tensor keys.", flush=True)
                keys = list(val.keys())
                print("  First 5 keys:", keys[:5], flush=True)
                print("  Last 5 keys:", keys[-5:], flush=True)
                for last_k in keys[-5:]:
                    print(f"    {last_k}: {val[last_k].shape}", flush=True)
else:
    print("Checkpoint is direct model object or tensor dict", flush=True)
    if hasattr(ckpt, "keys"):
        keys = list(ckpt.keys())
        print(f"Total keys: {len(keys)}", flush=True)
        print("First 5:", keys[:5], flush=True)
        print("Last 5:", keys[-5:], flush=True)
        for last_k in keys[-5:]:
            print(f"  {last_k}: {ckpt[last_k].shape}", flush=True)

print("Inspection completed successfully!", flush=True)

