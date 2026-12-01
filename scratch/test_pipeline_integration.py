import os
import sys
sys.path.insert(0, os.path.abspath("."))

import numpy as np

print("Testing pipeline imports...", flush=True)
import pipeline
from pipeline import (
    preprocess_xray,
    preprocess_multiclass_efficientnet,
    load_image,
    get_zoomed_viewport,
    get_all_models,
    get_model_info,
    get_metrics_summary_dataframe,
    get_multiclass_model_info,
    get_multiclass_history_dataframe,
    predict_single_disease,
    predict_all_diseases,
    predict_multiclass_efficientnet,
    generate_clinical_text_report,
    generate_multiclass_clinical_report,
    compute_dual_model_consensus,
    get_device_name
)
print("Pipeline imported successfully!", flush=True)
print("Compute device:", get_device_name(), flush=True)

# 1. Test multiclass model info
mc_info = get_multiclass_model_info()
print("Multiclass info loaded:", mc_info["model_name"], "Best Val Loss:", mc_info["best_val_loss"], flush=True)

mc_df = get_multiclass_history_dataframe()
print("Multiclass history rows:", len(mc_df), flush=True)

# 2. Test binary U-Net registry
metrics_df = get_metrics_summary_dataframe()
print("U-Net binary summary rows:", len(metrics_df), flush=True)

# 3. Create dummy test radiograph
test_img = np.full((512, 512, 3), 128, dtype=np.uint8)

# 4. Test preprocessing
tensor_unet, display_dict = preprocess_xray(test_img)
print("U-Net preprocessed tensor shape:", tensor_unet.shape, flush=True)

tensor_eff = preprocess_multiclass_efficientnet(display_dict["raw_rgb"])
print("EfficientNet preprocessed tensor shape:", tensor_eff.shape, flush=True)

# 5. Test EfficientNet multiclass inference
print("\n--- Running Multiclass EfficientNet-B3 Inference ---", flush=True)
eff_result = predict_multiclass_efficientnet(display_dict["raw_rgb"], threshold=0.50)
print(f"EfficientNet Latency: {eff_result['latency_ms']} ms", flush=True)
print(f"EfficientNet Positives: {eff_result['positive_count']}", flush=True)
eff_report = generate_multiclass_clinical_report(eff_result)
print(f"Report headline: {eff_report['status_headline']}", flush=True)

# 6. Test Binary U-Net inference
print("\n--- Running Binary U-Net Inference ---", flush=True)
single_unet = predict_single_disease(tensor_unet, display_dict, "Pneumonia")
print("Single U-Net Pneumonia prob:", single_unet["probability"], flush=True)

panel_unet = predict_all_diseases(tensor_unet, display_dict)
print(f"U-Net panel evaluated: {len(panel_unet)} models", flush=True)
unet_report = generate_clinical_text_report(panel_unet)
print(f"U-Net report headline: {unet_report['status_headline']}", flush=True)

# 7. Test Dual-Model Consensus
print("\n--- Running Dual-Model Consensus ---", flush=True)
consensus = compute_dual_model_consensus(panel_unet, eff_result["results"])
print(f"Consensus Agreement: {consensus['consensus_rate_pct']}% ({consensus['agreement_count']}/{consensus['total_classes']})", flush=True)

print("\nALL INTEGRATION TESTS PASSED WITH 100% SUCCESS!", flush=True)

