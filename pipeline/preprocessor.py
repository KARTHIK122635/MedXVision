"""
Image Preprocessing & Radiological Adjustment Pipeline for MedX:
- Binary U-Net Classifiers (224x224 RGB, CLAHE)
- Multiclass EfficientNet-B3 Classifier (300x300 RGB PyTorch Tensor)
- Manual PACS Controls: Brightness, Contrast, Black-Level Cutoff, Gamma, Invert
- High-Resolution Zoom & Anatomical Region of Interest (ROI) extraction
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image
import io

# Guarantee pipeline is always importable
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def load_image(image_input):
    """
    Load an image from various input types:
    - filepath (str)
    - bytes / UploadedFile
    - PIL.Image.Image
    - numpy.ndarray
    Returns: RGB numpy array (H, W, 3) uint8
    """
    if isinstance(image_input, str):
        img_bgr = cv2.imread(image_input)
        if img_bgr is None:
            raise ValueError(f"Could not load image from path: {image_input}")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    elif isinstance(image_input, (bytes, bytearray)):
        nparr = np.frombuffer(image_input, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            pil_img = Image.open(io.BytesIO(image_input))
            return np.array(pil_img.convert("RGB"))
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    elif hasattr(image_input, "read"):
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        data = image_input.read()
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        nparr = np.frombuffer(data, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            pil_img = Image.open(io.BytesIO(data))
            return np.array(pil_img.convert("RGB"))
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
    elif isinstance(image_input, Image.Image):
        return np.array(image_input.convert("RGB"))
        
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.ndim == 3:
            if image_input.shape[2] == 4:
                return cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
            elif image_input.shape[2] == 3:
                return image_input.copy()
            elif image_input.shape[2] == 1:
                return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        raise ValueError(f"Unexpected image array shape: {image_input.shape}")
    
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")


def apply_radiological_adjustments(img_rgb, brightness=0, contrast=1.0, black_level=0, gamma=1.0, invert=False):
    """
    Apply manual PACS radiologic controls:
    - Brightness (Window Level): -100 to +100
    - Contrast (Window Width): 0.5 to 2.5 (symmetrically centered around 128.0 to prevent washout)
    - Black Level Cutoff Floor: 0 to 80 (intensifies deep thoracic air spaces)
    - Gamma Density Curve: 0.5 to 2.0 (non-linear density transfer curve)
    - Polarity Inversion: Invert polarity (Black Bone vs White Bone toggle)
    """
    img = img_rgb.astype(np.float32)

    # 1. Black Level Cutoff / Window Level floor
    b_lvl = float(black_level)
    if b_lvl > 0:
        img = np.maximum(img - b_lvl, 0.0)
        span = 255.0 - b_lvl
        if span > 0:
            img = (img / span) * 255.0

    # 2. Symmetrical Midpoint-Centered Contrast & Window Level Brightness
    # Preserves thoracic landmarks without blowing out mediastinal/parenchymal highlights
    c_val = float(contrast)
    b_val = float(brightness)
    img = (img - 128.0) * c_val + 128.0 + b_val
    img = np.clip(img, 0.0, 255.0)

    # 3. Non-linear Gamma Density Curve
    g_val = float(gamma)
    if abs(g_val - 1.0) > 0.01:
        inv_gamma = 1.0 / max(g_val, 0.05)
        table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in np.arange(0, 256)]).astype("uint8")
        img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.LUT(img_uint8, table).astype(np.float32)

    # 4. Polarity Inversion (PACS Black Bone mode)
    if invert:
        img = 255.0 - img

    return np.clip(img, 0, 255).astype(np.uint8)


def apply_clahe(img_rgb, clip_limit=2.0, tile_grid=(8, 8)):
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Standard radiologic enhancement used during U-Net training.
    """
    if img_rgb.ndim == 3 and img_rgb.shape[2] == 3:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_rgb.copy()
        
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid))
    enhanced_gray = clahe.apply(gray)
    enhanced_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
    return enhanced_rgb


def get_zoomed_viewport(
    img_rgb, 
    zoom_factor=1.0, 
    region="Full Thorax", 
    center_x=0.50, 
    center_y=0.50,
    output_size=(800, 800)
):
    """
    Extracts an anatomical Region of Interest (ROI) with high-fidelity optical zoom.
    Crops from full-resolution source pixels with Lanczos4 interpolation to preserve
    fine lung parenchymal markings, trabecular bone, and subtle nodules without pixelation.
    
    Args:
        img_rgb: numpy uint8 array (H, W, 3) - ideally native full-resolution original
        zoom_factor: float magnification >= 1.0
        region: anatomical preset string or "Custom Pan / Manual Coordinates"
        center_x: normalized horizontal center [0.0 = Far Left, 1.0 = Far Right]
        center_y: normalized vertical center [0.0 = Apex / Top, 1.0 = Base / Bottom]
        output_size: tuple (W, H) for display normalization
    """
    h, w = img_rgb.shape[:2]
    
    if zoom_factor <= 1.02 and region == "Full Thorax":
        if output_size is not None and (w, h) != output_size:
            return cv2.resize(img_rgb, output_size, interpolation=cv2.INTER_AREA)
        return img_rgb

    # Map presets to normalized anatomical coordinates
    roi_presets = {
        "Full Thorax": (0.50, 0.50),
        "Apices (Upper Lungs / Clavicular)": (0.50, 0.22),
        "Right Mid-Lung & Hilum": (0.28, 0.48),
        "Left Mid-Lung & Hilum": (0.72, 0.48),
        "Cardiac Silhouette & Mediastinum": (0.52, 0.58),
        "Left Costophrenic Sulcus (Pleural Base)": (0.76, 0.82),
        "Right Costophrenic Sulcus (Pleural Base)": (0.24, 0.82),
        "Bilateral Basilar Zones": (0.50, 0.80),
    }

    if region in roi_presets:
        cx, cy = roi_presets[region]
    else:
        # Custom coordinates
        cx = float(np.clip(center_x, 0.05, 0.95))
        cy = float(np.clip(center_y, 0.05, 0.95))

    # Calculate crop dimensions based on magnification factor
    zf = max(float(zoom_factor), 1.0)
    crop_w = max(int(w / zf), 10)
    crop_h = max(int(h / zf), 10)

    # Compute bounding coordinates clamped within image boundaries
    half_w = crop_w // 2
    half_h = crop_h // 2
    
    center_px = int(cx * w)
    center_py = int(cy * h)

    x1 = max(0, min(center_px - half_w, w - crop_w))
    y1 = max(0, min(center_py - half_h, h - crop_h))
    x2 = min(w, x1 + crop_w)
    y2 = min(h, y1 + crop_h)

    cropped = img_rgb[y1:y2, x1:x2]
    
    # Maintain aspect ratio in output or scale to target
    target_out = output_size if output_size is not None else (w, h)
    zoomed = cv2.resize(cropped, target_out, interpolation=cv2.INTER_LANCZOS4)
    return zoomed


def preprocess_xray(
    image_input,
    target_size=(224, 224),
    clip_limit=2.0,
    tile_grid=(8, 8),
    brightness=0,
    contrast=1.0,
    black_level=0,
    gamma=1.0,
    invert=False
):
    """
    Standardized Preprocessing Pipeline for Binary U-Net Models:
    1. Load pure original radiograph
    2. Standardize raw input to target matrix (224x224)
    3. Generate CLAHE Enhanced image (baseline for model)
    4. Normalize CLAHE image to [0.0, 1.0] for U-Net tensor (1, 224, 224, 3)
    5. Generate separate duplicate adjusted image applying doctor's manual radiologic controls
    """
    raw_original = load_image(image_input)
    
    # Pure untouched raw radiograph standardized to 224x224
    raw_rgb = cv2.resize(raw_original, target_size, interpolation=cv2.INTER_AREA)
    
    # Pure standardized CLAHE image (baseline for neural network pattern recognition)
    clahe_rgb = apply_clahe(raw_rgb, clip_limit=clip_limit, tile_grid=tile_grid)
    
    # Normalization for U-Net ingestion
    normalized = clahe_rgb.astype(np.float32) / 255.0
    tensor = np.expand_dims(normalized, axis=0)
    
    # Separate duplicate image with doctor's manual radiological adjustments applied
    duplicate_adjusted = apply_radiological_adjustments(
        raw_rgb,
        brightness=brightness,
        contrast=contrast,
        black_level=black_level,
        gamma=gamma,
        invert=invert
    )
    
    stats = {
        "raw_mean": float(np.mean(raw_rgb)),
        "raw_std": float(np.std(raw_rgb)),
        "clahe_mean": float(np.mean(clahe_rgb)),
        "clahe_std": float(np.std(clahe_rgb)),
        "min_pixel": int(np.min(clahe_rgb)),
        "max_pixel": int(np.max(clahe_rgb)),
        "adjusted_mean": float(np.mean(duplicate_adjusted)),
        "adjusted_std": float(np.std(duplicate_adjusted))
    }
    
    # Full-resolution baseline versions for crisp optical zoom
    clahe_original = apply_clahe(raw_original, clip_limit=clip_limit, tile_grid=tile_grid)
    adjusted_original = apply_radiological_adjustments(
        raw_original,
        brightness=brightness,
        contrast=contrast,
        black_level=black_level,
        gamma=gamma,
        invert=invert
    )

    display_dict = {
        "raw_original": raw_original,
        "clahe_original": clahe_original,
        "adjusted_original": adjusted_original,
        "raw_rgb": raw_rgb,
        "clahe_rgb": clahe_rgb,
        "adjusted_rgb": duplicate_adjusted,
        "stats": stats
    }
    
    return tensor, display_dict


def preprocess_multiclass_efficientnet(raw_rgb_or_input, target_size=(300, 300)):
    """
    Preprocess radiograph specifically for PyTorch EfficientNet-B3:
    1. Accepts either RGB uint8 numpy array or raw image input
    2. Resizes to standard EfficientNet-B3 resolution (300 x 300)
    3. Converts to (3, 300, 300) channels-first FloatTensor
    4. Normalizes with standard ImageNet statistics
    Returns:
        torch.Tensor of shape (1, 3, 300, 300)
    """
    import torch
    
    if isinstance(raw_rgb_or_input, np.ndarray) and raw_rgb_or_input.ndim == 3:
        img_rgb = raw_rgb_or_input
    else:
        img_rgb = load_image(raw_rgb_or_input)

    # Resize to target 300x300
    resized = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)
    
    # Convert uint8 [0, 255] to float32 [0.0, 1.0]
    tensor = resized.astype(np.float32) / 255.0
    
    # Standard PyTorch normalization: (x - mean) / std
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = (tensor - mean) / std
    
    # Transpose from (H, W, C) to (C, H, W)
    tensor = np.transpose(tensor, (2, 0, 1))
    
    # Add batch dimension -> (1, 3, H, W)
    torch_tensor = torch.from_numpy(tensor).unsqueeze(0).float()
    return torch_tensor
