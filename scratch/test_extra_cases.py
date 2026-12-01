import sys, os
sys.path.insert(0, os.path.abspath("."))
import cv2
import numpy as np
from scratch.test_validator_complete import validate_chest_xray

# 1. Color photo test: generate vibrant colored image
color_photo = np.zeros((400, 400, 3), dtype=np.uint8)
color_photo[:, :, 0] = 200 # Blue sky
color_photo[250:, :, 1] = 180 # Green grass
color_photo[100:250, 100:300, 2] = 220 # Red car/object
res_color = validate_chest_xray(color_photo)
print("Color photo result:", res_color["is_valid"], res_color["reasons"])

# 2. Text document: white paper with black text lines
doc = np.full((500, 400, 3), 255, dtype=np.uint8)
for y in range(50, 450, 30):
    doc[y:y+5, 50:350] = 0
res_doc = validate_chest_xray(doc)
print("Document result:", res_doc["is_valid"], res_doc["reasons"])

# 3. Pure noise
noise = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
res_noise = validate_chest_xray(noise)
print("Noise result:", res_noise["is_valid"], res_noise["reasons"])

