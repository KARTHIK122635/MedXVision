import sys, os
sys.path.insert(0, os.path.abspath("."))
import cv2
import numpy as np
import glob
from scratch.test_cxr_validator import compute_cxr_metrics

print("--- Real Chest X-rays ---")
for f in sorted(glob.glob("assets/test_samples/sample_cxr_*.png")):
    m = compute_cxr_metrics(f)
    print(f"{os.path.basename(f)}: hue_var={m['circular_hue_var']}, sym={m['bilateral_sym']}, lung={m['avg_lung']}, med={m['mediastinum_mean']}, edge={m['edge_density']}")

m_tinted = compute_cxr_metrics(r"C:\Users\karth\Downloads\chest-xray-scan-26453663.webp")
print(f"Tinted CXR: hue_var={m_tinted['circular_hue_var']}, sym={m_tinted['bilateral_sym']}, lung={m_tinted['avg_lung']}, med={m_tinted['mediastinum_mean']}, edge={m_tinted['edge_density']}")

print("\n--- Non-Chest Images ---")
m_fb = compute_cxr_metrics("assets/test_samples/user_football_test.png")
print(f"Football: hue_var={m_fb['circular_hue_var']}, sym={m_fb['bilateral_sym']}, lung={m_fb['avg_lung']}, med={m_fb['mediastinum_mean']}, edge={m_fb['edge_density']}")

m_diag = compute_cxr_metrics("assets/architecture_diagram.jpg")
print(f"Diagram: hue_var={m_diag['circular_hue_var']}, sym={m_diag['bilateral_sym']}, lung={m_diag['avg_lung']}, med={m_diag['mediastinum_mean']}, edge={m_diag['edge_density']}")

