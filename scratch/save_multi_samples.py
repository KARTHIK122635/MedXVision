import cv2
import numpy as np

path = r"C:\Users\karth\Downloads\ChestXray14_EfficientNetB3_All_Results_Final\curves\sample_chest_xray_images.png"
grid = cv2.imread(path)
h, w, _ = grid.shape

# Let's crop 4 different CXRs from different parts of the grid
crops = [
    grid[200:900, 200:900],
    grid[200:900, 1200:1900],
    grid[1100:1800, 200:900],
    grid[1100:1800, 1200:1900],
    grid[2000:2700, 2000:2700]
]

for i, crop in enumerate(crops):
    cv2.imwrite(f"assets/test_samples/sample_cxr_{i+1}.png", crop)
print("Saved 5 sample CXRs.")

