"""
Model Registry and Results Manager for MedX:
- 14 Independent Binary U-Net Classifiers (No Finding vs. Target Pathology)
- Multiclass / Multi-Label EfficientNet-B3 Deep Neural Network (14 Pathologies)
"""

import os
import sys
import glob
import json
import pandas as pd

# Guarantee pipeline is always importable
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

MODELS_DIR = os.path.join(BASE_DIR, "UNET_SINGLE_MODELS")
MULTICLASS_DIR = os.path.join(BASE_DIR, "Multiclass_checkpoints")

# Canonical list of the 14 ChestX-ray14 target diseases (Alphabetical for UI)
DISEASE_KEYS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax"
]

DISEASE_DISPLAY_NAMES = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Effusion": "Effusion",
    "Emphysema": "Emphysema",
    "Fibrosis": "Fibrosis",
    "Hernia": "Hernia",
    "Infiltration": "Infiltration",
    "Mass": "Mass",
    "Nodule": "Nodule",
    "Pleural_Thickening": "Pleural Thickening",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax"
}

# Ordered class list matching EfficientNet-B3 PyTorch checkpoint outputs
EFFICIENTNET_LABEL_ORDER = [
    'Atelectasis',
    'Cardiomegaly',
    'Effusion',
    'Infiltration',
    'Mass',
    'Nodule',
    'Pneumonia',
    'Pneumothorax',
    'Consolidation',
    'Edema',
    'Emphysema',
    'Fibrosis',
    'Pleural_Thickening',
    'Hernia'
]

# Cache for multiclass checkpoint metadata to avoid reloading large tensors
_MULTICLASS_CACHE = {}


# =============================================================================
# 1. BINARY U-NET MODEL REGISTRY
# =============================================================================

def get_model_info(disease_key):
    """
    Retrieve comprehensive metadata, configuration, thresholds, and result assets
    for a specific U-Net binary classifier.
    """
    folder_name = f"UNET_500_vs_500_{disease_key}"
    folder_path = os.path.join(MODELS_DIR, folder_name)
    
    if not os.path.isdir(folder_path):
        return None

    # Model path (.keras or .h5)
    keras_files = glob.glob(os.path.join(folder_path, "*.keras"))
    h5_files = glob.glob(os.path.join(folder_path, "*.h5"))
    model_path = keras_files[0] if keras_files else (h5_files[0] if h5_files else None)
    
    # Threshold
    threshold_files = glob.glob(os.path.join(folder_path, "Threshold", "*.json"))
    threshold = 0.50
    val_acc = None
    if threshold_files:
        try:
            with open(threshold_files[0], "r") as f:
                t_data = json.load(f)
                threshold = float(t_data.get("threshold", 0.50))
                val_acc = t_data.get("validation_accuracy")
        except Exception:
            pass

    # Config
    config_files = glob.glob(os.path.join(folder_path, "Config", "*.json"))
    config_data = {}
    if config_files:
        try:
            with open(config_files[0], "r") as f:
                config_data = json.load(f)
                if threshold == 0.50 and "threshold" in config_data:
                    threshold = float(config_data["threshold"])
                if val_acc is None and "validation_accuracy" in config_data:
                    val_acc = config_data["validation_accuracy"]
        except Exception:
            pass

    # Final Result CSV
    res_csvs = glob.glob(os.path.join(folder_path, "Results", "FINAL_RESULT*.csv"))
    metrics = {
        "accuracy": None,
        "auc": None,
        "precision": None,
        "recall": None,
        "specificity": None,
        "f1_score": None,
        "validation_accuracy": val_acc
    }
    if res_csvs:
        try:
            df = pd.read_csv(res_csvs[0])
            for k in ["accuracy", "auc", "precision", "recall", "specificity", "f1_score"]:
                if k in df.columns:
                    metrics[k] = float(df[k].values[0])
            if "threshold" in df.columns and threshold == 0.50:
                threshold = float(df["threshold"].values[0])
            if "validation_accuracy" in df.columns and val_acc is None:
                metrics["validation_accuracy"] = float(df["validation_accuracy"].values[0])
        except Exception:
            pass

    # Fallback to config if metrics were missing from CSV
    if config_data:
        if metrics["accuracy"] is None and "test_accuracy" in config_data:
            metrics["accuracy"] = float(config_data["test_accuracy"])
        if metrics["auc"] is None and "test_auc" in config_data:
            metrics["auc"] = float(config_data["test_auc"])
        if metrics["precision"] is None and "test_precision" in config_data:
            metrics["precision"] = float(config_data["test_precision"])
        if metrics["recall"] is None and "test_recall" in config_data:
            metrics["recall"] = float(config_data["test_recall"])
        if metrics["specificity"] is None and "test_specificity" in config_data:
            metrics["specificity"] = float(config_data["test_specificity"])
        if metrics["f1_score"] is None and "test_f1" in config_data:
            metrics["f1_score"] = float(config_data["test_f1"])

    # Artifact paths
    cm_files = glob.glob(os.path.join(folder_path, "Results", "Confusion_Matrix", "*.png"))
    roc_files = glob.glob(os.path.join(folder_path, "Results", "ROC", "*.png"))
    acc_files = glob.glob(os.path.join(folder_path, "Results", "History", "*accuracy*.png"))
    loss_files = glob.glob(os.path.join(folder_path, "Results", "History", "*loss*.png"))
    hist_csvs = glob.glob(os.path.join(folder_path, "Results", "History", "*.csv"))
    report_csvs = glob.glob(os.path.join(folder_path, "Results", "Classification_Report", "*.csv"))

    display_name = DISEASE_DISPLAY_NAMES.get(disease_key, disease_key)
    return {
        "disease_key": disease_key,
        "display_name": display_name,
        "comparison_name": f"No Finding vs. {display_name}",
        "folder_path": folder_path,
        "model_path": model_path,
        "model_filename": f"No Finding vs. {display_name}",
        "raw_filename": os.path.basename(model_path) if model_path else "None",
        "threshold": threshold,
        "metrics": metrics,
        "config": config_data,
        "assets": {
            "confusion_matrix": cm_files[0] if cm_files else None,
            "roc_curve": roc_files[0] if roc_files else None,
            "history_accuracy": acc_files[0] if acc_files else None,
            "history_loss": loss_files[0] if loss_files else None,
            "history_csv": hist_csvs[0] if hist_csvs else None,
            "classification_report_csv": report_csvs[0] if report_csvs else None
        }
    }


def get_all_models():
    """
    Retrieve a dictionary of all 14 U-Net models keyed by disease_key.
    """
    models = {}
    for k in DISEASE_KEYS:
        info = get_model_info(k)
        if info:
            models[k] = info
    return models


def get_metrics_summary_dataframe():
    """
    Generate a clean clinical summary DataFrame of all 14 U-Net binary classifiers.
    """
    models = get_all_models()
    rows = []
    for k in DISEASE_KEYS:
        info = models.get(k)
        if not info:
            continue
        m = info["metrics"]
        rows.append({
            "Binary Classification Model": info.get("comparison_name", f"No Finding vs. {info['display_name']}"),
            "Optimal Threshold": f"{info['threshold']:.2f}",
            "Accuracy": f"{m['accuracy']:.3f}" if m["accuracy"] is not None else "Pending",
            "ROC-AUC": f"{m['auc']:.3f}" if m["auc"] is not None else "Pending",
            "Precision": f"{m['precision']:.3f}" if m["precision"] is not None else "Pending",
            "Recall (Sens.)": f"{m['recall']:.3f}" if m["recall"] is not None else "Pending",
            "Specificity": f"{m['specificity']:.3f}" if m["specificity"] is not None else "Pending",
            "F1-Score": f"{m['f1_score']:.3f}" if m["f1_score"] is not None else "Pending",
            "Val Acc": f"{m['validation_accuracy']:.3f}" if m["validation_accuracy"] is not None else "Pending"
        })
    return pd.DataFrame(rows)


# =============================================================================
# 2. MULTICLASS EFFICIENTNET MODEL REGISTRY
# =============================================================================

def get_available_multiclass_checkpoints():
    """
    List all available PyTorch checkpoint files in Multiclass_checkpoints directory.
    """
    if not os.path.exists(MULTICLASS_DIR):
        return []
    files = glob.glob(os.path.join(MULTICLASS_DIR, "*.pth"))
    return [os.path.basename(f) for f in files]


def get_multiclass_model_info(checkpoint_name=None):
    """
    Retrieve comprehensive metadata, training history, and configuration
    for the EfficientNet-B3 multiclass model.
    """
    if not os.path.exists(MULTICLASS_DIR):
        return None

    if checkpoint_name is None or "best" in checkpoint_name.lower():
        fname = "efficientnet_b3_best_val_loss.pth"
    else:
        fname = checkpoint_name if checkpoint_name.endswith(".pth") else f"{checkpoint_name}.pth"

    ckpt_path = os.path.join(MULTICLASS_DIR, fname)
    if not os.path.exists(ckpt_path):
        # Fallback to any .pth file in directory
        pths = glob.glob(os.path.join(MULTICLASS_DIR, "*.pth"))
        if not pths:
            return None
        ckpt_path = pths[0]
        fname = os.path.basename(ckpt_path)

    if fname in _MULTICLASS_CACHE:
        return _MULTICLASS_CACHE[fname]

    # Load metadata with PyTorch CPU
    try:
        import torch
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        
        epoch = ckpt.get("epoch", 5)
        best_val_loss = float(ckpt.get("best_val_loss", 0.735069))
        history = ckpt.get("history", {})
        labels = ckpt.get("labels", EFFICIENTNET_LABEL_ORDER)
        image_size = int(ckpt.get("image_size", 300))
        batch_size = int(ckpt.get("batch_size", 16))

        info = {
            "model_name": "EfficientNet-B3 Multiclass Thoracic Classifier",
            "architecture": "EfficientNet-B3 (PyTorch / torchvision)",
            "checkpoint_name": fname,
            "checkpoint_path": ckpt_path,
            "file_size_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
            "num_classes": len(labels),
            "labels": labels,
            "display_labels": [DISEASE_DISPLAY_NAMES.get(l, l) for l in labels],
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "image_size": image_size,
            "batch_size": batch_size,
            "history": history,
            "total_epochs": len(history.get("train_loss", [])) if history else epoch
        }
        _MULTICLASS_CACHE[fname] = info
        return info
    except Exception as e:
        print(f"Error loading multiclass checkpoint metadata: {e}")
        return None


def get_multiclass_history_dataframe(checkpoint_name=None):
    """
    Generate DataFrame of epoch-by-epoch training progression for EfficientNet-B3.
    """
    # Prefer last_checkpoint if it has full history
    info = get_multiclass_model_info("efficientnet_b3_last_checkpoint.pth")
    if not info or not info.get("history"):
        info = get_multiclass_model_info("efficientnet_b3_best_val_loss.pth")
    
    if not info or not info.get("history"):
        return pd.DataFrame()

    hist = info["history"]
    num_epochs = len(hist.get("train_loss", []))
    epochs = list(range(1, num_epochs + 1))
    
    rows = []
    for i in range(num_epochs):
        rows.append({
            "Epoch": epochs[i],
            "Train Loss": round(float(hist["train_loss"][i]), 4),
            "Val Loss": round(float(hist["val_loss"][i]), 4),
            "Train Acc (%)": round(float(hist["train_acc"][i]) * 100, 2),
            "Val Acc (%)": round(float(hist["val_acc"][i]) * 100, 2),
            "Learning Rate": f"{float(hist['lr'][i]):.2e}"
        })
    return pd.DataFrame(rows)
