import sys, os
sys.path.insert(0, os.path.abspath("."))
import torch
import cv2
import numpy as np
from pipeline.inference_engine import load_efficientnet_model, predict_multiclass_efficientnet

bundle = load_efficientnet_model("best")
model = bundle["model"]
device = bundle["device"]

images = [
    ("Real CXR 1", "assets/test_samples/sample_cxr_1.png"),
    ("Real Tinted CXR", r"C:\Users\karth\Downloads\chest-xray-scan-26453663.webp"),
    ("User Football", "assets/test_samples/user_football_test.png"),
    ("Diagram", "assets/architecture_diagram.jpg")
]

for name, path in images:
    res = predict_multiclass_efficientnet(path)
    probs = [r["probability"] for r in res["results"]]
    max_p = max(probs)
    mean_p = np.mean(probs)
    std_p = np.std(probs)
    pos_count = res["positive_count"]
    print(f"\n=== {name} ===")
    print(f"  Max prob: {max_p:.4f}, Mean prob: {mean_p:.4f}, Std prob: {std_p:.4f}")
    print(f"  Positives: {pos_count}, Primary: {res['primary_finding']}")

