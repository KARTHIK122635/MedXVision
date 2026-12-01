import cv2
import numpy as np

img_path = r"C:\Users\karth\Downloads\chest-xray-scan-26453663.webp"
img = cv2.imread(img_path)
if img is not None:
    h, w, c = img.shape
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1] / 255.0
    r, g, b = img[:,:,2].astype(float), img[:,:,1].astype(float), img[:,:,0].astype(float)
    color_diff = (np.abs(r - g) + np.abs(g - b) + np.abs(b - r)) / 3.0
    print(f"Genuine CXR {w}x{h}:")
    print(f"  Mean saturation: {np.mean(sat):.4f}")
    print(f"  High sat ratio (>0.15): {np.mean(sat > 0.15):.4f}")
    print(f"  Color diff: {np.mean(color_diff):.4f}")
else:
    print("Could not load webp directly via opencv")

