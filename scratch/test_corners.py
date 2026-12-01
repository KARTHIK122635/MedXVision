import sys, os
sys.path.insert(0, os.path.abspath("."))
import cv2
import numpy as np

# In a standard chest X-ray, the top corners are dark background air
# Let's check corner intensity
doc = np.full((500, 400, 3), 255, dtype=np.uint8)
for y in range(50, 450, 30):
    doc[y:y+5, 50:350] = 0

gray_doc = cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY)
g_224 = cv2.resize(gray_doc, (224, 224))
corners = [g_224[:20, :20], g_224[:20, -20:]]
mean_corners = np.mean([np.mean(c) for c in corners]) / 255.0
print("Document corner intensity:", mean_corners)

cxr = cv2.imread("assets/test_samples/sample_cxr_1.png", cv2.IMREAD_GRAYSCALE)
cxr_224 = cv2.resize(cxr, (224, 224))
cxr_corners = [cxr_224[:20, :20], cxr_224[:20, -20:]]
cxr_mean_corners = np.mean([np.mean(c) for c in cxr_corners]) / 255.0
print("CXR 1 corner intensity:", cxr_mean_corners)

