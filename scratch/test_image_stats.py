import os
import sys
import cv2
import numpy as np

def analyze_image_properties(img_path):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"Could not load: {img_path}")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, c = img_rgb.shape
    aspect_ratio = w / h
    
    # 1. Color saturation
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1] / 255.0
    mean_sat = np.mean(sat)
    high_sat_ratio = np.mean(sat > 0.15)
    
    # Channel divergence
    r, g, b = img_rgb[:,:,0].astype(float), img_rgb[:,:,1].astype(float), img_rgb[:,:,2].astype(float)
    color_diff = (np.abs(r - g) + np.abs(g - b) + np.abs(b - r)) / 3.0
    mean_color_diff = np.mean(color_diff)
    
    print(f"File: {os.path.basename(img_path)}")
    print(f"  Dimensions: {w}x{h} (Aspect Ratio: {aspect_ratio:.2f})")
    print(f"  Mean Saturation: {mean_sat:.3f}")
    print(f"  High Saturation Pixel Ratio (>0.15): {high_sat_ratio:.3f}")
    print(f"  Mean Channel Divergence: {mean_color_diff:.2f}")

# Test on assets/architecture_diagram.jpg
if os.path.exists("assets/architecture_diagram.jpg"):
    analyze_image_properties("assets/architecture_diagram.jpg")

