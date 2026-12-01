"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Engine for MedX:
- Generates 2D visual localization heatmaps for PyTorch EfficientNet-B3
- Computes gradients of target pathology logit with respect to final convolutional feature maps
- Multi-colormap support (JET, TURBO, INFERNO, VIRIDIS)
- Alpha-blended radiograph overlay with noise suppression thresholding
- Anatomical zone localization (Apices, Mediastinum, Hemithoraces, Costophrenic angles)
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline.model_registry import (
    DISEASE_KEYS,
    DISEASE_DISPLAY_NAMES,
    EFFICIENTNET_LABEL_ORDER
)


class GradCAM:
    """
    Grad-CAM implementation for PyTorch CNNs (EfficientNet-B3).
    Hooks into the final convolutional feature extraction block.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()
        
        # If target layer is not specified, default to the last layer of model.features
        if target_layer is None:
            if hasattr(model, "features"):
                self.target_layer = model.features[-1]
            else:
                # Fallback to last child module
                self.target_layer = list(model.children())[-2]
        else:
            self.target_layer = target_layer

        self.activations = []
        self.gradients = []
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations.append(output)

        def backward_hook(module, grad_in, grad_out):
            self.gradients.append(grad_out[0])

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __del__(self):
        self.remove_hooks()

    def generate(self, input_tensor, class_idx):
        """
        Compute Grad-CAM heatmap for a specific target class index.
        
        Args:
            input_tensor: torch.Tensor of shape (1, 3, H, W)
            class_idx: int (0 to 13)
            
        Returns:
            heatmap: 2D numpy array [0.0, 1.0] of shape (H, W)
        """
        self.activations = []
        self.gradients = []
        
        # Enable gradient computation for this pass
        was_grad_enabled = torch.is_grad_enabled()
        torch.set_grad_enabled(True)
        
        try:
            # Clone and require grad on input
            x = input_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad()
            
            logits = self.model(x)
            
            if class_idx is None or class_idx < 0 or class_idx >= logits.shape[1]:
                class_idx = int(torch.argmax(logits, dim=1).item())
                
            score = logits[0, class_idx]
            score.backward(retain_graph=False)
            
            if not self.activations or not self.gradients:
                raise RuntimeError("Failed to capture feature activations or gradients.")
                
            # Activation: shape (1, C, H', W')
            act = self.activations[0]
            # Gradient: shape (1, C, H', W')
            grad = self.gradients[0]
            
            # Global Average Pooling of gradients: shape (1, C, 1, 1)
            weights = grad.mean(dim=[2, 3], keepdim=True)
            
            # Weighted combination of forward activation maps
            cam = (weights * act).sum(dim=1, keepdim=True)
            
            # Apply ReLU (only positive contributions to class activation)
            cam = F.relu(cam)
            
            # Bilinear upsample to input tensor size
            cam = F.interpolate(
                cam, 
                size=(input_tensor.shape[2], input_tensor.shape[3]), 
                mode="bilinear", 
                align_corners=False
            )
            
            cam_np = cam.squeeze().detach().cpu().numpy()
            
            # Min-Max Normalization to [0.0, 1.0]
            c_min = float(cam_np.min())
            c_max = float(cam_np.max())
            if c_max - c_min > 1e-8:
                heatmap = (cam_np - c_min) / (c_max - c_min)
            else:
                heatmap = np.zeros_like(cam_np)
                
            return heatmap
            
        finally:
            torch.set_grad_enabled(was_grad_enabled)
            self.activations = []
            self.gradients = []


COLORMAP_PRESETS = {
    "Thermal JET (Standard PACS)": cv2.COLORMAP_JET,
    "TURBO (High-Dynamic Range)": cv2.COLORMAP_TURBO,
    "INFERNO (Radiological Hot-Spot)": cv2.COLORMAP_INFERNO,
    "VIRIDIS (Perceptually Uniform)": cv2.COLORMAP_VIRIDIS
}


def overlay_gradcam(
    base_image_rgb,
    heatmap,
    alpha=0.45,
    colormap=cv2.COLORMAP_JET,
    noise_threshold=0.10
):
    """
    Overlay Grad-CAM heatmap onto a base radiograph image.
    
    Args:
        base_image_rgb: numpy uint8 array (H, W, 3)
        heatmap: 2D numpy array [0.0, 1.0]
        alpha: float, blending factor for heatmap (0.0 = only X-ray, 1.0 = only heatmap)
        colormap: cv2 colormap enum
        noise_threshold: float, activations below this are masked out
        
    Returns:
        dict containing:
        - overlay_rgb: blended uint8 RGB image
        - colored_heatmap_rgb: standalone colored heatmap
        - peak_info: localized peak coordinates and zone
    """
    h, w = base_image_rgb.shape[:2]
    
    # Resize heatmap to match base image dimensions exactly
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LANCZOS4)
    
    # Suppress low-level background noise
    if noise_threshold > 0:
        heatmap_masked = np.where(heatmap_resized >= noise_threshold, heatmap_resized, 0.0)
        # Re-scale active regions to [0, 1]
        active_span = 1.0 - noise_threshold
        if active_span > 0:
            heatmap_masked = np.clip((heatmap_masked - noise_threshold) / active_span, 0.0, 1.0)
    else:
        heatmap_masked = heatmap_resized

    # Convert to uint8 [0, 255]
    heatmap_uint8 = np.uint8(255 * heatmap_masked)
    
    # Apply OpenCV Colormap (BGR output)
    heatmap_colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored_bgr, cv2.COLOR_BGR2RGB)
    
    # Zero out background regions where mask is zero for cleaner blend
    mask_3d = np.repeat((heatmap_masked > 0.01)[:, :, np.newaxis], 3, axis=2)
    
    # Blending
    base_float = base_image_rgb.astype(np.float32)
    heat_float = heatmap_colored_rgb.astype(np.float32)
    
    blended = np.where(
        mask_3d,
        (1.0 - alpha) * base_float + alpha * heat_float,
        base_float
    )
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    # Find anatomical zone of peak activation
    peak_info = localize_peak_activation(heatmap_resized)
    
    return {
        "overlay_rgb": blended,
        "heatmap_colored_rgb": heatmap_colored_rgb,
        "heatmap_raw": heatmap_resized,
        "peak_info": peak_info
    }


def localize_peak_activation(heatmap):
    """
    Map the coordinates of highest Grad-CAM intensity to radiological thoracic zones.
    """
    h, w = heatmap.shape
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(heatmap)
    
    max_x, max_y = max_loc
    rel_x = max_x / max(w, 1)
    rel_y = max_y / max(h, 1)
    
    # Vertical partition: Upper 35%, Middle 35%, Lower 30%
    if rel_y < 0.35:
        vert = "Apical / Upper Lung Zone"
    elif rel_y < 0.70:
        vert = "Mid-Lung / Perihilar Zone"
    else:
        vert = "Basilar / Lower Lung Zone"
        
    # Horizontal partition: Right lung (patient right = viewer left 0-42%), Mediastinum (42-58%), Left lung (58-100%)
    if rel_x < 0.42:
        horiz = "Right Hemithorax"
        if rel_y > 0.72:
            zone_desc = "Right Costophrenic Sulcus & Base"
        else:
            zone_desc = f"{vert} of Right Lung"
    elif rel_x > 0.58:
        horiz = "Left Hemithorax"
        if rel_y > 0.72:
            zone_desc = "Left Costophrenic Sulcus & Base"
        else:
            zone_desc = f"{vert} of Left Lung"
    else:
        horiz = "Cardiomediastinal Silhouette"
        if rel_y > 0.45 and rel_y < 0.85:
            zone_desc = "Cardiac Silhouette / Subcarinal Zone"
        else:
            zone_desc = f"Central Mediastinum ({vert})"

    return {
        "peak_x": max_x,
        "peak_y": max_y,
        "rel_x": round(rel_x, 3),
        "rel_y": round(rel_y, 3),
        "peak_intensity": round(float(max_val), 4),
        "anatomical_zone": zone_desc,
        "hemithorax": horiz
    }

