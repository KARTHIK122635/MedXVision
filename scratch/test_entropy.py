import cv2
import numpy as np

def compute_entropy(img_gray):
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / np.sum(hist)
    non_zero = hist_norm[hist_norm > 0]
    return -np.sum(non_zero * np.log2(non_zero))

doc = np.full((500, 400), 255, dtype=np.uint8)
for y in range(50, 450, 30):
    doc[y:y+5, 50:350] = 0

cxr1 = cv2.imread("assets/test_samples/sample_cxr_1.png", cv2.IMREAD_GRAYSCALE)
cxr_tinted = cv2.imread(r"C:\Users\karth\Downloads\chest-xray-scan-26453663.webp", cv2.IMREAD_GRAYSCALE)
football = cv2.imread("assets/test_samples/user_football_test.png", cv2.IMREAD_GRAYSCALE)
diag = cv2.imread("assets/architecture_diagram.jpg", cv2.IMREAD_GRAYSCALE)

print("Document entropy:", compute_entropy(doc), "pure white ratio:", np.mean(doc > 245))
print("CXR 1 entropy:", compute_entropy(cxr1), "pure white ratio:", np.mean(cxr1 > 245))
print("CXR Tinted entropy:", compute_entropy(cxr_tinted), "pure white ratio:", np.mean(cxr_tinted > 245))
print("Football entropy:", compute_entropy(football), "pure white ratio:", np.mean(football > 245))
print("Diagram entropy:", compute_entropy(diag), "pure white ratio:", np.mean(diag > 245))

