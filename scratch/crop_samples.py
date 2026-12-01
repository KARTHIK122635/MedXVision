import cv2
import os

path = r"C:\Users\karth\Downloads\ChestXray14_EfficientNetB3_All_Results_Final\curves\sample_chest_xray_images.png"
grid = cv2.imread(path)
os.makedirs("assets/test_samples", exist_ok=True)

# Save a cropped real CXR
h, w, _ = grid.shape
print(f"Grid shape: {w}x{h}")

# The image contains a grid of subplots with titles. Let's crop one chest x-ray
# Roughly top-left sub-image
crop1 = grid[200:1000, 200:1000]
cv2.imwrite("assets/test_samples/sample_cxr_1.png", crop1)
print("Saved sample_cxr_1.png")

