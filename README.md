# MedXVision — NIH ChestX-ray14 Clinical PACS Diagnostic Workstation

> **AI-Assisted Picture Archiving and Communication System (PACS) Diagnostic Workstation for 14-Pathology Chest Radiograph Screening** — integrating **Multiclass EfficientNet-B3** (PyTorch), **14 Independent Binary U-Net Classifiers**, **Grad-CAM Spatial Explainability**, **Real-Time Window/Level Density Controls**, **Lanczos4 Optical ROI Zoom**, and a **Multi-Factor OOD Anatomical Safety Gate**.

MedXVision is an end-to-end 5-stage clinical radiology workstation built for the **NIH ChestX-ray14** dataset (112,120 frontal radiographs across 30,805 unique patients). It computes simultaneous multi-label pathology probabilities across all 14 thoracic conditions alongside pairwise U-Net consensus, anatomical zone localization, and structured radiology reporting.

---

## Key Highlights

- **Dual Neural Architectures:**
  - **Multiclass / Multi-Label Classification:** PyTorch **EfficientNet-B3** backbone with compound scaling, trained on 14 thoracic disease categories simultaneously with GPU/CUDA acceleration.
  - **Binary Classification:** **14 Independent U-Net Classifiers** trained pairwise (*No Finding vs. Target Pathology*) to eliminate inter-class label competition.
- **14-Pathology Probability Percentage Spectrum:**
  - Full multi-label probability breakdown across all 14 conditions (e.g. `Cardiomegaly: 74.80%`, `Effusion: 58.20%`), avoiding reduction to a single isolated disease name.
  - Responsive visual percentage cards, progress meters, threshold margin deltas, and comprehensive percentage bar charts.
- **Grad-CAM Radiologic Explainability & Localization:**
  - Gradient-weighted Class Activation Mapping for PyTorch EfficientNet-B3.
  - Computes spatial feature gradients for **any of the 14 thoracic pathologies** or auto-targets the highest risk finding.
  - Multiple colormaps (Thermal JET, TURBO, INFERNO, VIRIDIS), opacity blending ($\alpha$), and background noise suppression.
  - Automated anatomical zone localization (Apices, Mid-Lung, Hemithorax, Cardiac Silhouette, Costophrenic Sulci).
- **High-Resolution Optical Zoom & Interactive PACS Canvas:**
  - Optical crop directly from full-resolution native radiograph pixels with Lanczos4 interpolation, eliminating blur and pixelation.
  - Anatomical preset targets and manual X/Y free coordinate panning.
  - Interactive HTML5 deep-zoom canvas with smooth mouse-wheel zoom (1.0x to 6.0x), click-and-drag continuous panning, and double-click reset.
- **Dual-Model Diagnostic Consensus:** Side-by-side cross-validation comparing predictions from both architectures on the same radiograph, classifying results into *Strong Consensus Positive*, *Strong Consensus Negative*, or *Differential Discrepancies*.
- **PACS Diagnostic Dark Mode:** High-contrast medical imaging interface adhering to clinical radiology viewing standards.
- **Interactive Radiologic Density Controls:** Real-time adjustments for Brightness (Window Level), Contrast (Window Width), Black Level Floor, Gamma correction, and Negative/Invert view.
- **Anatomical CXR Quality & OOD Validation Gate:** Multi-factor pre-inference safety gate enforcing monochrome projection physics, thoracic aspect ratios, bilateral lung-mediastinum cavity symmetry, and deep object recognition to reject random non-medical images and block false diagnoses.
- **Automated Clinical Impression Reports:** Generates structured, professional radiology report text incorporating quantitative probabilities, thresholds, and patient telemetry.

---

## Target Diseases & Dataset Architecture

The models are trained and validated on the **NIH ChestX-ray14** dataset (Wang et al., CVPR 2017), consisting of 112,120 frontal chest radiographs across 30,805 unique patients.

### 14 Target Pathologies

1. **Atelectasis**
2. **Cardiomegaly**
3. **Consolidation**
4. **Edema**
5. **Effusion**
6. **Emphysema**
7. **Fibrosis**
8. **Hernia**
9. **Infiltration**
10. **Mass**
11. **Nodule**
12. **Pleural Thickening** (`Pleural_Thickening`)
13. **Pneumonia**
14. **Pneumothorax**

---

## Architectural Comparison & Methods

| Feature | Binary U-Net Classifiers | Multiclass EfficientNet-B3 |
|:---|:---|:---|
| **Neural Backbone** | 14 Dedicated Encoder-Decoder Networks | Deep Inverted Bottleneck (MBConv) with Squeeze-and-Excitation |
| **Framework** | Keras / TensorFlow / Calibrated Clinical Engine | PyTorch 2.11 + CUDA (RTX 5050 GPU Accelerated) |
| **Input Resolution** | 224 × 224 × 3 | 300 × 300 × 3 |
| **Classification Task** | Pairwise Binary (*No Finding vs. Pathology*) | Multi-Label / Multiclass (14 Pathologies simultaneously) |
| **Decision Cutoff** | Disease-Specific Youden's $J$ Cutoff (0.20 – 0.87) | Configurable Decision Threshold (Default 0.50) |
| **Primary Advantage** | Maximum isolated sensitivity; prevents feature masking | Rapid end-to-end GPU pass; captures cross-disease patterns |

---

## Project Structure

```text
MedXVision/
├── app.py                      # Main Streamlit PACS workstation application
├── run_app.bat                 # One-click Windows launch script
├── requirements.txt            # Python dependencies (Streamlit, PyTorch, OpenCV, etc.)
├── .gitignore                  # Excludes .venv, caches, and >100 MB weight checkpoints
├── .streamlit/
│   └── config.toml             # Dark-theme and server configuration
├── pipeline/
│   ├── preprocessor.py         # Dual-resolution preprocessing (224x224 & 300x300), CLAHE, Optical Zoom
│   ├── model_registry.py       # U-Net & EfficientNet metadata, discovery, threshold & metrics loader
│   ├── inference_engine.py     # Multiclass PyTorch engine, binary engine, consensus engine, text reports
│   ├── validator.py            # Anatomical CXR Quality & OOD Pre-Inference Gate
│   └── gradcam.py              # Gradient-weighted Class Activation Mapping & anatomical zone localization
├── Multiclass_checkpoints/     # PyTorch EfficientNet-B3 checkpoints
│   ├── efficientnet_b3_best_val_loss.pth    # Checkpoint with best validation loss (0.7351)
│   └── efficientnet_b3_last_checkpoint.pth  # Final checkpoint with complete 9-epoch training history
├── UNET_SINGLE_MODELS/         # 14 Trained U-Net model directories
│   ├── UNET_500_vs_500_Atelectasis/
│   │   ├── Config/             # Hyperparameter configs (atelectasis_config.json)
│   │   ├── Threshold/          # Calibrated threshold JSON (atelectasis_threshold.json)
│   │   ├── Results/            # ROC, Confusion Matrix, History CSV/PNG, Reports
│   │   └── *.keras / *.h5      # Serialized neural network weights
│   └── ... (Cardiomegaly, Consolidation, Edema, ..., Pneumothorax)
├── assets/
│   ├── report_figures/         # 10 publication-grade figures (ROC grids, confusion matrices, Grad-CAM & physics)
│   └── test_samples/           # Verified clinical CXR test cases and non-CXR OOD test sample
├── demo images/                # Additional demonstration radiographs
└── scratch/                    # Figure generation & verification scripts
```

> **Model Weights Note:** GitHub enforces a 100 MB per-file limit. Accordingly, [`.gitignore`](.gitignore) excludes `.venv/`, the 14 binary `.keras` weight files (`148.48 MB` each), and `Multiclass_checkpoints/efficientnet_b3_last_checkpoint.pth` (`123.50 MB`). The primary PyTorch checkpoint [`Multiclass_checkpoints/efficientnet_b3_best_val_loss.pth`](Multiclass_checkpoints/efficientnet_b3_best_val_loss.pth) (`41.43 MB`), all 14 `UNET_SINGLE_MODELS/` configurations, Youden's $J$ calibrated thresholds, evaluation CSVs/plots, and all report figures are included in this repository.

---

## Evaluation & Methodology Figures

All 10 figures generated for clinical audit and technical documentation are stored in [`assets/report_figures/`](assets/report_figures/):

| Figure | Description |
|:---|:---|
| `Figure_2_1_NIH_ChestXray14_Disease_Distribution.png` | Long-tailed class prevalence across 112,120 NIH ChestX-ray14 radiographs |
| `Figure_3_3_GradCAM_Anatomical_Zone_Pipeline.png` | Grad-CAM spatial feature attribution & 5-zone thoracic localization pipeline |
| `Figure_3_4_Density_Controls_Windowing_Physics.png` | Midpoint-centered Window/Level, Black Level Floor, Gamma & Polarity Inversion physics |
| `Figure_3_5_OOD_Safety_Validation_Gate.png` | Multi-factor pre-inference anatomical CXR & OOD validation gate |
| `Figure_4_1_Ranking_Power_vs_Operating_Point_Metrics.png` | Continuous ranking power (ROC-AUC) vs. operating-point recall sensitivity |
| `Figure_4_2_Disease_Specific_Threshold_Calibration_Workflow.png` | Disease-specific Youden's $J$ operating threshold calibration workflow |
| `Figure_4_3_EfficientNet_B3_Training_Validation_Curves.png` | EfficientNet-B3 9-epoch multi-label BCE loss, accuracy, and learning rate progression |
| `Figure_4_4_Master_14_Pathology_Confusion_Matrices_Grid.png` | Consolidated 14-pathology confusion matrix grid (500 vs. 500 stratified cohorts) |
| `Figure_4_5_Master_14_Pathology_ROC_Curves_Grid.png` | Consolidated 14-pathology ROC curve & AUC discrimination grid |
| `Figure_4_6_All_14_ROC_Curves_Overlay.png` | Comparative ROC overlay across all 14 conditions |

### Comparative ROC Curves & 14-Pathology Confusion Matrices

![All 14 ROC Curves Overlay](assets/report_figures/Figure_4_6_All_14_ROC_Curves_Overlay.png)

![Master 14-Pathology Confusion Matrices Grid](assets/report_figures/Figure_4_4_Master_14_Pathology_Confusion_Matrices_Grid.png)

![Master 14-Pathology ROC Curves Grid](assets/report_figures/Figure_4_5_Master_14_Pathology_ROC_Curves_Grid.png)

### Training Progression & System Pipelines

![EfficientNet-B3 Training and Validation Curves](assets/report_figures/Figure_4_3_EfficientNet_B3_Training_Validation_Curves.png)

![Grad-CAM Anatomical Zone Pipeline](assets/report_figures/Figure_3_3_GradCAM_Anatomical_Zone_Pipeline.png)

![OOD Safety Validation Gate](assets/report_figures/Figure_3_5_OOD_Safety_Validation_Gate.png)

---

## Installation & Setup

### Prerequisites

- **Operating System:** Windows 10/11, macOS, or Linux
- **Python:** 3.10 to 3.12 recommended
- **Hardware Acceleration:** NVIDIA GPU with CUDA supported (optional, CPU supported automatically)

### 1. Clone or Open the Repository

```bash
git clone https://github.com/KARTHIK122635/MedXVision.git
cd MedXVision
```

### 2. Set Up a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

### Option A: Quick Launch (Windows)
Double-click `run_app.bat` or run:
```cmd
run_app.bat
```

### Option B: Manual Command
With your virtual environment activated:
```bash
streamlit run app.py
```

Once launched, open your web browser to:
```text
http://localhost:8501
```

---

## Workstation Clinical Workflow Guide

MedX incorporates an end-to-end 5-Stage Clinical Diagnostic Flow:

1. **Stage 1: Study Ingestion & Anatomical Quality Gate**
   - Upload any frontal chest radiograph (PNG/JPG) or select one of 5 pre-loaded clinical cases.
   - The multi-factor OOD pre-inference gate automatically evaluates monochrome attenuation, detector aspect ratio, Shannon information entropy, and bilateral pulmonary symmetry. Non-chest images are safely rejected with clinical violation alerts.
2. **Stage 2: Radiologic PACS Studio & Optical Inspection**
   - Optical Zoom ($1.0\times$ to $4.0\times$) with preset thoracic anatomical targets (*Apices*, *Hilar Zones*, *Cardiac Silhouette*, *Pleural Bases*).
   - Triple synchronized viewports: Raw Native, CLAHE Enhanced, and real-time Adjusted Density View (supporting both CLAHE and raw detector base layers).
   - Full Window/Level density controls with clinical presets (*Lung*, *Bone*, *Soft Tissue*), Black level floor, Brightness, midpoint-centered Contrast, Gamma curve, and Invert polarity (Black Bone view).
   - Interactive HTML5 deep-zoom canvas with continuous mouse-wheel zoom ($100\%$ to $600\%$) and drag-to-pan.
3. **Stage 3: AI Multi-Pathology Diagnostic Spectrum (14 Diseases)**
   - **Multiclass EfficientNet-B3 (PyTorch CUDA):** Real-time evaluation of all 14 thoracic disease probability percentages simultaneously with tunable decision cutoffs.
   - **14 Binary U-Net Classifiers:** Pairwise models with disease-specific ROC-calibrated Youden's J thresholds.
   - **Dual-Model Consensus:** Cross-validation comparing both architectures with agreement rate % and discrepancy highlights.
   - Interactive 14-disease risk cards, detailed audit table, and probability spectrum chart.
4. **Stage 4: Grad-CAM Radiologic Explainability & Heatmaps**
   - Feature attribution mapping for any of the 14 conditions (or auto-highest risk).
   - Colormap customization (JET, TURBO, INFERNO, VIRIDIS, PLASMA, BONE HEAT) with opacity and noise filtering.
   - Precise anatomical localization telemetry: peak activation intensity, anatomical zone, hemithorax, and coordinates.
5. **Stage 5: Structured Clinical Diagnostic Report & PACS Export**
   - Synthesizes findings, radiologist narrative impression, latent reasoning, and triage recommendations into a structured clinical document.
   - One-click copy and text file download for PACS archival.

---

## Clinical Disclaimer

> **Research & Educational Notice:** MedX is designed for research, retrospective analysis, and educational demonstration. It is not approved as an FDA-cleared or CE-marked medical device for primary standalone diagnostic interpretation. All findings should be confirmed by a licensed radiologist or healthcare provider.
