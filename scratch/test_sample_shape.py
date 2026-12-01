import cv2
import numpy as np

path = r"C:\Users\karth\Downloads\ChestXray14_EfficientNetB3_All_Results_Final\curves\sample_chest_xray_images.png"
img = cv2.imread(path)
print("sample_chest_xray_images shape:", img.shape)

