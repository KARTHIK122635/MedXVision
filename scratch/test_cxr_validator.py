import cv2
import numpy as np

def compute_cxr_metrics(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    aspect_ratio = w / float(h)
    
    # 1. Color and Tint Analysis
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    
    # Non-dark pixels for hue analysis
    non_dark = val > 0.15
    if np.sum(non_dark) > 100:
        hues = hsv[:, :, 0][non_dark]
        # Circular std for hue (0..179 in opencv)
        hue_rad = hues * (2.0 * np.pi / 180.0)
        mean_cos = np.mean(np.cos(hue_rad))
        mean_sin = np.mean(np.sin(hue_rad))
        R = np.sqrt(mean_cos**2 + mean_sin**2)
        circular_hue_variance = 1.0 - R  # 0 = completely monochromatic/single hue, 1 = uniform across rainbow
    else:
        circular_hue_variance = 0.0

    mean_sat = np.mean(sat)
    high_sat_ratio = np.mean(sat > 0.20)
    
    # Channel divergence
    r, g, b = img_rgb[:,:,0].astype(float), img_rgb[:,:,1].astype(float), img_rgb[:,:,2].astype(float)
    color_diff = np.mean((np.abs(r - g) + np.abs(g - b) + np.abs(b - r)) / 3.0)
    
    # 2. Standardize grayscale to 224x224 for anatomical layout test
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_224 = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    
    # Normalize 0..1
    g_norm = (gray_224 - np.min(gray_224)) / max(float(np.max(gray_224) - np.min(gray_224)), 1e-5)
    
    # 3. Bilateral Symmetry (Left hemithorax vs flipped Right hemithorax)
    left_half = g_norm[:, :112]
    right_half = g_norm[:, 112:]
    right_flipped = np.fliplr(right_half)
    
    # Pearson correlation
    l_flat = left_half.flatten() - np.mean(left_half)
    r_flat = right_flipped.flatten() - np.mean(right_flipped)
    denom = np.sqrt(np.sum(l_flat**2) * np.sum(r_flat**2))
    bilateral_sym = float(np.sum(l_flat * r_flat) / max(denom, 1e-5))
    
    # 4. Thoracic Profile: Central Mediastinum vs Lateral Lungs
    # Lung zones: Left lung (x=30..80, y=50..160), Right lung (x=144..194, y=50..160)
    # Mediastinum zone: (x=90..134, y=50..160)
    left_lung_mean = np.mean(g_norm[50:160, 30:80])
    right_lung_mean = np.mean(g_norm[50:160, 144:194])
    mediastinum_mean = np.mean(g_norm[50:160, 90:134])
    
    # Lower abdominal/diaphragm zone: (y=170..220)
    lower_mean = np.mean(g_norm[170:220, :])
    
    # Mediastinal contrast ratio (mediastinum should differ from lung fields)
    avg_lung = (left_lung_mean + right_lung_mean) / 2.0
    mediastinal_contrast = abs(mediastinum_mean - avg_lung)
    
    # 5. Edge distribution (Natural radiograph vs. synthetic sharp text/diagram)
    edges = cv2.Canny(gray_224, 50, 150)
    edge_density = np.mean(edges > 0)

    return {
        "aspect_ratio": round(aspect_ratio, 2),
        "mean_sat": round(mean_sat, 3),
        "high_sat_ratio": round(high_sat_ratio, 3),
        "circular_hue_var": round(circular_hue_variance, 3),
        "color_diff": round(color_diff, 2),
        "bilateral_sym": round(bilateral_sym, 3),
        "mediastinal_contrast": round(mediastinal_contrast, 3),
        "avg_lung": round(avg_lung, 3),
        "mediastinum_mean": round(mediastinum_mean, 3),
        "edge_density": round(edge_density, 3)
    }

test_images = [
    ("Real CXR 1", "assets/test_samples/sample_cxr_1.png"),
    ("Real Tinted CXR", r"C:\Users\karth\Downloads\chest-xray-scan-26453663.webp"),
    ("User Football Image", "assets/test_samples/user_football_test.png"),
    ("Diagram / Non-CXR", "assets/architecture_diagram.jpg")
]

for name, path in test_images:
    m = compute_cxr_metrics(path)
    print(f"\n=== {name} ===")
    if m:
        for k, v in m.items():
            print(f"  {k:22s}: {v}")

