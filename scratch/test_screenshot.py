import cv2
import numpy as np

screenshot_path = r"C:/Users/karth/.gemini/antigravity/brain/2a67e506-cd40-4cc9-8256-60208f4f5bce/.user_uploaded/media_1791959196584_ce0f0e87.png"
img = cv2.imread(screenshot_path)
print("Screenshot shape:", img.shape)

# Let's inspect the raw viewport region (around x=270..430, y=410..680)
# Or let's test general non-xray detection

