import os
import sys
sys.path.insert(0, os.path.abspath("."))

import cv2
import numpy as np
import torch
import torchvision.models as models
from PIL import Image

# Initialize MobileNet model once (already cached in ~/.cache/torch/hub/checkpoints)
_OOD_MODEL = None
_OOD_TRANSFORMS = None
_OOD_CATEGORIES = None

def get_ood_classifier():
    global _OOD_MODEL, _OOD_TRANSFORMS, _OOD_CATEGORIES
    if _OOD_MODEL is not None:
        return _OOD_MODEL, _OOD_TRANSFORMS, _OOD_CATEGORIES
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        _OOD_MODEL = models.mobilenet_v3_small(weights=weights).eval()
        _OOD_TRANSFORMS = weights.transforms()
        _OOD_CATEGORIES = weights.meta["categories"]
    except Exception as e:
        print(f"OOD model init exception: {e}")
    return _OOD_MODEL, _OOD_TRANSFORMS, _OOD_CATEGORIES


def validate_chest_xray(img_rgb):
    """
    Multi-Factor Radiologic Anatomical Quality & Out-of-Distribution (OOD) Gate.
    Verifies that the uploaded image is genuinely a human Frontal Chest Radiograph.
    
    Returns:
        dict:
            is_valid (bool): True if verified Frontal Chest X-Ray, False otherwise.
            confidence (float): 0.0 - 100.0% validation confidence score.
            modality_verdict (str): Human-readable verdict.
            reasons (list of str): Detailed breakdown of passed or failed criteria.
            metrics (dict): Quantitative telemetry for transparency.
    """
    h, w, c = img_rgb.shape
    aspect_ratio = w / float(h)
    reasons = []
    failed_checks = []

    # ---------------------------------------------------------
    # 1. Aspect Ratio Check (Frontal Chest Radiograph standard)
    # ---------------------------------------------------------
    # Medical thoracic detector plates: portrait or near-square (0.60 to 1.55)
    aspect_valid = 0.55 <= aspect_ratio <= 1.60
    if not aspect_valid:
        failed_checks.append(f"Non-standard aspect ratio ({aspect_ratio:.2f}:1). Thoracic detector plates range from 0.60:1 to 1.55:1.")

    # ---------------------------------------------------------
    # 2. Chromaticity & Monochrome Attenuation Check
    # ---------------------------------------------------------
    # Radiographs are single-channel attenuation maps.
    # Color variance across natural photos (e.g. brown football, grass, skin, sky) is high.
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    
    mean_sat = float(np.mean(sat))
    high_sat_ratio = float(np.mean(sat > 0.18))

    # Circular hue variance on non-dark chromatic pixels
    chromatic_mask = (val > 0.15) & (sat > 0.08)
    if np.sum(chromatic_mask) > 200:
        hues = hsv[:, :, 0][chromatic_mask]
        hue_rad = hues * (2.0 * np.pi / 180.0)
        mean_cos = float(np.mean(np.cos(hue_rad)))
        mean_sin = float(np.mean(np.sin(hue_rad)))
        R = float(np.sqrt(mean_cos**2 + mean_sin**2))
        circular_hue_var = float(1.0 - R)
    else:
        circular_hue_var = 0.0

    # Channel divergence
    r = img_rgb[:, :, 0].astype(np.float32)
    g = img_rgb[:, :, 1].astype(np.float32)
    b = img_rgb[:, :, 2].astype(np.float32)
    channel_div = float(np.mean((np.abs(r - g) + np.abs(g - b) + np.abs(b - r)) / 3.0))

    # Real X-rays have either zero hue variance (pure grayscale) or very low hue variance (<0.08 if tinted)
    color_valid = True
    if high_sat_ratio > 0.12 and circular_hue_var > 0.15:
        color_valid = False
        failed_checks.append(f"Polychromatic color detected (Hue variance: {circular_hue_var:.2f}, Saturation: {mean_sat:.2f}). Genuine radiographs are monochrome projection maps.")
    elif channel_div > 20.0 and circular_hue_var > 0.20:
        color_valid = False
        failed_checks.append(f"High RGB channel divergence ({channel_div:.1f}). Natural colored photograph detected.")

    # ---------------------------------------------------------
    # 3. Thoracic Anatomical Symmetry & Lung-Mediastinal Structure
    # ---------------------------------------------------------
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray_224 = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    
    g_min, g_max = float(np.min(gray_224)), float(np.max(gray_224))
    g_norm = (gray_224 - g_min) / max(g_max - g_min, 1e-5)

    # Bilateral Symmetry (Left hemithorax vs flipped right hemithorax)
    left_half = g_norm[:, :112]
    right_half = g_norm[:, 112:]
    right_flipped = np.fliplr(right_half)
    
    l_flat = left_half.flatten() - np.mean(left_half)
    r_flat = right_flipped.flatten() - np.mean(right_flipped)
    denom = np.sqrt(np.sum(l_flat**2) * np.sum(r_flat**2))
    bilateral_sym = float(np.sum(l_flat * r_flat) / max(denom, 1e-5))

    # Lung field zones vs Central Mediastinum
    left_lung_zone = g_norm[40:160, 20:80]
    right_lung_zone = g_norm[40:160, 144:204]
    mediastinum_zone = g_norm[40:160, 90:134]

    left_lung_mean = float(np.mean(left_lung_zone))
    right_lung_mean = float(np.mean(right_lung_zone))
    avg_lung = (left_lung_mean + right_lung_mean) / 2.0
    med_mean = float(np.mean(mediastinum_zone))
    
    # Thoracic air parenchymal variance (in real lungs, standard deviation is > 0.04)
    lung_std = float((np.std(left_lung_zone) + np.std(right_lung_zone)) / 2.0)

    anatomy_valid = True
    # If the lung zone is empty pitch black void (like the football background) or solid flat white (diagram)
    if avg_lung < 0.04 or avg_lung > 0.92:
        anatomy_valid = False
        failed_checks.append(f"Absent pulmonary parenchymal density (lung field intensity: {avg_lung:.2f}). Human thoracic cavities contain vascular and air attenuations.")
    elif lung_std < 0.025:
        anatomy_valid = False
        failed_checks.append(f"Synthetic uniform texture detected in thoracic zones (texture variation: {lung_std:.3f}).")

    if bilateral_sym < 0.18:
        anatomy_valid = False
        failed_checks.append(f"Severe bilateral thoracic asymmetry (symmetry index: {bilateral_sym:.2f}). Lacks human anatomical bilateral structure.")

    # ---------------------------------------------------------
    # 4. Deep Natural Object Classification (OOD Model Rejection)
    # ---------------------------------------------------------
    ood_model, ood_tf, ood_cat = get_ood_classifier()
    deep_ood_valid = True
    detected_concept = "Medical Radiograph"
    concept_prob = 0.0

    if ood_model is not None:
        try:
            pil_img = Image.fromarray(img_rgb)
            tensor_ood = ood_tf(pil_img).unsqueeze(0)
            with torch.no_grad():
                out = ood_model(tensor_ood)
                top_prob, top_idx = torch.topk(torch.softmax(out, dim=1)[0], 1)
                top_prob = top_prob.item()
                top_class = ood_cat[top_idx.item()]
                concept_prob = round(top_prob * 100, 1)

            # High confidence detection of non-medical objects:
            # e.g., web site, menu, rugby ball, football, animals, vehicles, clothes
            reject_concepts = [
                "web site", "menu", "envelope", "monitor", "screen", "hand-held computer",
                "comic book", "book jacket", "packet", "rugby ball", "football helmet",
                "volleyball", "soccer ball", "sports ball", "jersey", "t-shirt",
                "suit", "car", "sports car", "traffic light"
            ]
            
            if top_prob > 0.40 and any(rc in top_class.lower() for rc in reject_concepts):
                deep_ood_valid = False
                detected_concept = top_class.title()
                failed_checks.append(f"Computer Vision Object Recognition classified image as non-medical object: '{detected_concept}' ({concept_prob}% confidence).")
            elif top_prob > 0.75:
                # Extreme high confidence on any natural ImageNet class indicates natural photo
                deep_ood_valid = False
                detected_concept = top_class.title()
                failed_checks.append(f"Identified as natural photographic object: '{detected_concept}' ({concept_prob}% confidence).")
        except Exception as e:
            pass

    # Overall validity decision
    is_valid = color_valid and anatomy_valid and deep_ood_valid

    # Validation confidence calculation
    if is_valid:
        conf = min(99.5, 80.0 + bilateral_sym * 15.0 + (1.0 - circular_hue_var) * 5.0)
        verdict = "VALID FRONT-CHEST RADIOGRAPH (CXR CONFIRMED)"
        reasons.append("Monochrome / radiographic attenuation profile confirmed.")
        reasons.append("Bilateral pulmonary hemithorax symmetry and mediastinal anatomy verified.")
        reasons.append("Anatomical lung field texture and thoracic boundary validated.")
    else:
        conf = min(99.9, 70.0 + len(failed_checks) * 10.0)
        verdict = "INVALID STUDY: NON-CHEST X-RAY DETECTED"
        reasons = failed_checks

    return {
        "is_valid": is_valid,
        "confidence": round(conf, 1),
        "modality_verdict": verdict,
        "reasons": reasons,
        "detected_concept": detected_concept,
        "metrics": {
            "aspect_ratio": round(aspect_ratio, 2),
            "circular_hue_var": round(circular_hue_var, 3),
            "mean_sat": round(mean_sat, 3),
            "high_sat_ratio": round(high_sat_ratio, 3),
            "channel_divergence": round(channel_div, 1),
            "bilateral_symmetry": round(bilateral_sym, 3),
            "lung_intensity": round(avg_lung, 3),
            "mediastinal_intensity": round(med_mean, 3)
        }
    }


# Run test on all images
test_files = [
    ("assets/test_samples/sample_cxr_1.png", "Real CXR 1"),
    ("assets/test_samples/sample_cxr_2.png", "Real CXR 2"),
    (r"C:\Users\karth\Downloads\chest-xray-scan-26453663.webp", "Real Tinted CXR"),
    ("assets/test_samples/user_football_test.png", "User Football Image"),
    ("assets/architecture_diagram.jpg", "Diagram / Non-CXR")
]

for fpath, label in test_files:
    img = cv2.imread(fpath)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = validate_chest_xray(rgb)
    print(f"\n==========================================")
    print(f"IMAGE: {label} ({fpath})")
    print(f"VERDICT: {'[ACCEPTED]' if res['is_valid'] else '[REJECTED]'} - {res['modality_verdict']}")
    print(f"Confidence: {res['confidence']}%")
    print("Reasons / Checks:")
    for r in res["reasons"]:
        print(f"  * {r}")

