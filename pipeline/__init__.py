"""
MedX: NIH ChestX-ray14 AI Diagnostic Workstation
- 14 Independent Binary U-Net Classifiers
- Multiclass / Multi-Label EfficientNet-B3 Deep Neural Network
- Anatomical Chest X-Ray Quality & OOD Validation Gate
"""

__version__ = "2.1.0"

from pipeline.preprocessor import (
    preprocess_xray,
    preprocess_multiclass_efficientnet,
    load_image,
    get_zoomed_viewport,
    apply_radiological_adjustments,
    apply_clahe
)

from pipeline.model_registry import (
    get_all_models,
    get_model_info,
    get_metrics_summary_dataframe,
    get_multiclass_model_info,
    get_multiclass_history_dataframe,
    get_available_multiclass_checkpoints,
    DISEASE_KEYS,
    DISEASE_DISPLAY_NAMES,
    EFFICIENTNET_LABEL_ORDER
)

from pipeline.inference_engine import (
    predict_single_disease,
    predict_all_diseases,
    predict_multiclass_efficientnet,
    compute_efficientnet_gradcam,
    generate_clinical_text_report,
    generate_multiclass_clinical_report,
    compute_dual_model_consensus,
    get_device_name
)

from pipeline.validator import (
    validate_chest_xray,
    compute_grayscale_entropy
)

from pipeline.gradcam import (
    GradCAM,
    overlay_gradcam,
    COLORMAP_PRESETS,
    localize_peak_activation
)
