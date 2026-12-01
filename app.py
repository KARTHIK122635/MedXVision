"""
MedX: NIH ChestX-ray14 PACS Diagnostic Workstation
- Multiclass Classification: PyTorch EfficientNet-B3 (14 Pathologies, CUDA/GPU Accelerated)
- Binary Classification: 14 Independent U-Net Classifiers (No Finding vs. Target Pathology)
- Dual-Model Diagnostic Consensus & Cross-Validation
- Anatomical Chest X-Ray Quality & Out-of-Distribution (OOD) Validation Gate
- Clinical 5-Stage Guided Diagnostic Workflow (Ingestion -> PACS Studio -> AI Diagnosis -> Grad-CAM -> Report)
- Real-Time Radiologic Controls & Image-to-Text Reporting
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import base64
import streamlit.components.v1 as components

# Ensure project root is always in path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline.preprocessor import (
    preprocess_xray,
    preprocess_multiclass_efficientnet,
    load_image,
    get_zoomed_viewport,
    apply_radiological_adjustments
)
from pipeline.model_registry import (
    get_all_models,
    get_model_info,
    get_metrics_summary_dataframe,
    get_multiclass_model_info,
    get_multiclass_history_dataframe,
    get_available_multiclass_checkpoints,
    DISEASE_KEYS,
    DISEASE_DISPLAY_NAMES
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
from pipeline.validator import validate_chest_xray
from pipeline.gradcam import COLORMAP_PRESETS


# =============================================================================
# INTERACTIVE DEEP-ZOOM HTML5 VIEWER COMPONENT
# =============================================================================
def render_interactive_zoom_viewer(image_np, height=540):
    """
    Renders a responsive, client-side HTML5/JS Pan & Zoom viewer component.
    Supports smooth mouse-wheel zoom (100% to 600%), click-and-drag continuous pan,
    double-click reset, and zoom controls.
    """
    import cv2
    success, buffer = cv2.imencode('.jpg', cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        st.error("Could not encode viewport image for interactive zoom.")
        return
    b64_str = base64.b64encode(buffer).decode('utf-8')
    
    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        body { margin: 0; padding: 0; background-color: #050505; overflow: hidden; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; }
        #container {
          position: relative;
          width: 100%;
          height: __HEIGHT__px;
          background-color: #050505;
          overflow: hidden;
          cursor: grab;
          border: 1px solid #1E293B;
          border-radius: 6px;
        }
        #container:active { cursor: grabbing; }
        #wrapper {
          position: absolute;
          transform-origin: 0 0;
          will-change: transform;
        }
        #img-elem {
          display: block;
          max-width: 100%;
          user-select: none;
          -webkit-user-drag: none;
        }
        .hud-top-left {
          position: absolute;
          top: 12px;
          left: 12px;
          background: rgba(15, 23, 42, 0.90);
          border: 1px solid #334155;
          padding: 6px 14px;
          border-radius: 4px;
          color: #10B981;
          font-size: 12px;
          font-weight: 700;
          letter-spacing: 0.5px;
          z-index: 10;
          pointer-events: none;
          box-shadow: 0 2px 6px rgba(0,0,0,0.4);
        }
        .hud-top-right {
          position: absolute;
          top: 12px;
          right: 12px;
          display: flex;
          gap: 6px;
          z-index: 10;
        }
        .hud-btn {
          background: #0F172A;
          color: #E2E8F0;
          border: 1px solid #334155;
          border-radius: 4px;
          padding: 6px 12px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s ease-in-out;
        }
        .hud-btn:hover {
          background: #38BDF8;
          color: #000000;
          border-color: #38BDF8;
        }
        .hud-bottom-left {
          position: absolute;
          bottom: 12px;
          left: 12px;
          background: rgba(15, 23, 42, 0.85);
          border: 1px solid #1E293B;
          padding: 5px 12px;
          border-radius: 4px;
          color: #94A3B8;
          font-size: 11px;
          z-index: 10;
          pointer-events: none;
        }
      </style>
    </head>
    <body>
      <div id="container">
        <div class="hud-top-left" id="hud-text">MAGNIFICATION: 1.0x (100%)</div>
        <div class="hud-top-right">
          <button class="hud-btn" onclick="zoomBy(1.3)">🔍+ Zoom In</button>
          <button class="hud-btn" onclick="zoomBy(0.7)">🔍- Zoom Out</button>
          <button class="hud-btn" onclick="resetTransform()">↺ Reset</button>
        </div>
        <div class="hud-bottom-left">
          🖱️ Scroll Wheel: Continuous Zoom &nbsp;|&nbsp; ✋ Left-Click & Drag: Pan &nbsp;|&nbsp; ↺ Double-Click: Reset Viewport
        </div>
        <div id="wrapper">
          <img id="img-elem" src="data:image/jpeg;base64,__B64_DATA__" />
        </div>
      </div>

      <script>
        const container = document.getElementById('container');
        const wrapper = document.getElementById('wrapper');
        const hud = document.getElementById('hud-text');
        const img = document.getElementById('img-elem');

        let scale = 1.0;
        let pointX = 0;
        let pointY = 0;
        let startX = 0;
        let startY = 0;
        let isPanning = false;

        function updateTransform() {
          wrapper.style.transform = `translate(${pointX}px, ${pointY}px) scale(${scale})`;
          hud.textContent = `MAGNIFICATION: ${scale.toFixed(1)}x (${Math.round(scale * 100)}%)`;
        }

        function resetTransform() {
          scale = 1.0;
          pointX = 0;
          pointY = 0;
          updateTransform();
        }

        function zoomBy(factor) {
          const rect = container.getBoundingClientRect();
          const cx = rect.width / 2;
          const cy = rect.height / 2;
          const newScale = Math.min(Math.max(1.0, scale * factor), 6.0);
          pointX = cx - (cx - pointX) * (newScale / scale);
          pointY = cy - (cy - pointY) * (newScale / scale);
          scale = newScale;
          if (scale <= 1.01) { pointX = 0; pointY = 0; scale = 1.0; }
          updateTransform();
        }

        container.addEventListener('wheel', (e) => {
          e.preventDefault();
          const rect = container.getBoundingClientRect();
          const xs = (e.clientX - rect.left - pointX) / scale;
          const ys = (e.clientY - rect.top - pointY) / scale;
          const delta = -e.deltaY;
          const factor = delta > 0 ? 1.15 : 0.85;
          const newScale = Math.min(Math.max(1.0, scale * factor), 6.0);
          
          pointX = e.clientX - rect.left - xs * newScale;
          pointY = e.clientY - rect.top - ys * newScale;
          scale = newScale;

          if (scale <= 1.01) {
            pointX = 0;
            pointY = 0;
            scale = 1.0;
          }
          updateTransform();
        }, { passive: false });

        container.addEventListener('mousedown', (e) => {
          if (e.button !== 0) return;
          isPanning = true;
          startX = e.clientX - pointX;
          startY = e.clientY - pointY;
        });

        window.addEventListener('mousemove', (e) => {
          if (!isPanning) return;
          pointX = e.clientX - startX;
          pointY = e.clientY - startY;
          updateTransform();
        });

        window.addEventListener('mouseup', () => {
          isPanning = false;
        });

        container.addEventListener('dblclick', (e) => {
          e.preventDefault();
          resetTransform();
        });

        updateTransform();
      </script>
    </body>
    </html>
    """
    html_code = html_template.replace("__HEIGHT__", str(height)).replace("__B64_DATA__", b64_str)
    components.html(html_code, height=height + 10)


# =============================================================================
# STREAMLIT CONFIGURATION & PACS THEME
# =============================================================================
st.set_page_config(
    page_title="MedX • Clinical PACS AI Workstation",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clinical Dark Mode Styling with Workflow Step Progression
st.markdown("""
<style>
    /* Global Background and Typography */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #07090E !important;
        color: #E2E8F0 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: #0B0F19 !important;
        border-right: 1px solid #1E293B !important;
        color: #CBD5E1 !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: #1E293B !important;
    }
    
    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
        letter-spacing: -0.3px !important;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #111827 !important;
        color: #F8FAFC !important;
        border: 1px solid #374151 !important;
        border-radius: 4px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        letter-spacing: 0.3px !important;
        transition: all 0.15s ease-in-out !important;
    }
    .stButton>button:hover {
        background-color: #38BDF8 !important;
        color: #000000 !important;
        border-color: #38BDF8 !important;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.3) !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        border-bottom: 2px solid #1E293B !important;
        background-color: #07090E !important;
        gap: 6px !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94A3B8 !important;
        background-color: #0F172A !important;
        border: 1px solid #1E293B !important;
        border-bottom: none !important;
        border-radius: 6px 6px 0 0 !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        letter-spacing: 0.3px !important;
    }
    .stTabs [aria-selected="true"] {
        color: #38BDF8 !important;
        background-color: #1E293B !important;
        border: 1px solid #38BDF8 !important;
        border-bottom: none !important;
    }
    
    /* Metrics and Cards */
    [data-testid="stMetric"] {
        background-color: #0F172A !important;
        border: 1px solid #1E293B !important;
        padding: 14px 18px !important;
        border-radius: 6px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.3) !important;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 24px !important;
        font-weight: 700 !important;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    }
    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-weight: 600 !important;
        font-size: 12px !important;
        text-transform: uppercase !important;
        letter-spacing: 0.5px !important;
    }
    
    /* Native Streamlit Bordered Containers */
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: #1E293B !important;
        background-color: #0B0F19 !important;
        border-radius: 6px !important;
    }
    
    /* Diagnostic Status Badges */
    .badge-positive {
        background-color: #EF4444;
        color: #FFFFFF;
        padding: 6px 14px;
        font-weight: 800;
        font-size: 12px;
        letter-spacing: 0.5px;
        display: inline-block;
        border-radius: 4px;
    }
    .badge-negative {
        background-color: #10B981;
        color: #000000;
        border: 1px solid #059669;
        padding: 6px 14px;
        font-weight: 700;
        font-size: 12px;
        letter-spacing: 0.5px;
        display: inline-block;
        border-radius: 4px;
    }
    .badge-verified {
        background-color: #064E3B;
        color: #34D399;
        border: 1px solid #059669;
        padding: 6px 14px;
        font-weight: 700;
        font-size: 12px;
        letter-spacing: 0.5px;
        display: inline-block;
        border-radius: 4px;
    }
    .badge-rejected {
        background-color: #450A0A;
        color: #F87171;
        border: 1px solid #DC2626;
        padding: 6px 14px;
        font-weight: 800;
        font-size: 12px;
        letter-spacing: 0.5px;
        display: inline-block;
        border-radius: 4px;
    }

    /* Selectbox, Radio & Inputs */
    [data-baseweb="select"] {
        background-color: #111827 !important;
        color: #F8FAFC !important;
        border-color: #374151 !important;
    }
    div[role="radiogroup"] label {
        color: #CBD5E1 !important;
    }
    
    /* Dividers */
    hr {
        border-color: #1E293B !important;
    }
</style>
""", unsafe_allow_html=True)


def reset_all_intensity():
    st.session_state.slider_black_level = 0
    st.session_state.slider_brightness = 0
    st.session_state.slider_contrast = 1.0
    st.session_state.slider_gamma = 1.0
    st.session_state.slider_invert = False


def set_preset_lung():
    st.session_state.slider_black_level = 10
    st.session_state.slider_brightness = 10
    st.session_state.slider_contrast = 1.3
    st.session_state.slider_gamma = 1.10
    st.session_state.slider_invert = False


def set_preset_bone():
    st.session_state.slider_black_level = 25
    st.session_state.slider_brightness = -10
    st.session_state.slider_contrast = 1.7
    st.session_state.slider_gamma = 0.85
    st.session_state.slider_invert = False


def set_preset_soft_tissue():
    st.session_state.slider_black_level = 5
    st.session_state.slider_brightness = 25
    st.session_state.slider_contrast = 1.2
    st.session_state.slider_gamma = 1.15
    st.session_state.slider_invert = False


def set_step(step_idx):
    st.session_state.current_workflow_step = step_idx


def main():
    # Initialize session state for workflow stepper
    if "current_workflow_step" not in st.session_state:
        st.session_state.current_workflow_step = 1

    # Initialize session state for intensity sliders
    if "slider_black_level" not in st.session_state:
        st.session_state.slider_black_level = 0
    if "slider_brightness" not in st.session_state:
        st.session_state.slider_brightness = 0
    if "slider_contrast" not in st.session_state:
        st.session_state.slider_contrast = 1.0
    if "slider_gamma" not in st.session_state:
        st.session_state.slider_gamma = 1.0
    if "slider_invert" not in st.session_state:
        st.session_state.slider_invert = False

    curr_black = st.session_state.slider_black_level
    curr_bright = st.session_state.slider_brightness
    curr_contrast = st.session_state.slider_contrast
    curr_gamma = st.session_state.slider_gamma
    curr_invert = st.session_state.slider_invert

    hardware_name = get_device_name()

    # =========================================================================
    # SIDEBAR: PACS WORKSTATION TELEMETRY & CONTROLS
    # =========================================================================
    with st.sidebar:
        st.markdown("### 🩻 MEDX PACS WORKSTATION")
        st.markdown("<small style='color: #94A3B8;'>NIH ChestX-ray14 Clinical Diagnostic Suite</small>", unsafe_allow_html=True)
        st.markdown("<hr style='border: 1px solid #1E293B; margin: 10px 0 16px 0;'/>", unsafe_allow_html=True)
        
        # Engine Telemetry
        st.markdown(f"**⚡ Hardware Compute:** `{hardware_name}`")
        st.markdown("**🧠 Multiclass Architecture:** `EfficientNet-B3 (PyTorch)`")
        st.markdown("**🔬 Binary Classifiers:** `14 Independent U-Nets`")
        st.markdown("**🛡️ Anatomical Gate:** `Multi-Factor OOD Rejector`")
        st.markdown("<hr style='border: 1px solid #1E293B; margin: 14px 0;'/>", unsafe_allow_html=True)

        st.markdown("#### 📂 Study Data Ingestion")
        uploaded_file = st.file_uploader(
            "Upload Frontal Chest Radiograph:",
            type=["png", "jpg", "jpeg"]
        )

        sample_options = {
            "None (Upload Custom Study)": None,
            "Sample 01: Cardiomegaly / Effusion": "assets/test_samples/sample_cxr_1.png",
            "Sample 02: Infiltration / Nodule": "assets/test_samples/sample_cxr_2.png",
            "Sample 03: Normal Frontal CXR": "assets/test_samples/sample_cxr_3.png",
            "Sample 04: Pneumothorax / Atelectasis": "assets/test_samples/sample_cxr_4.png",
            "Sample 05: Consolidation / Effusion": "assets/test_samples/sample_cxr_5.png",
            "Non-CXR Safety Test (Football Photo)": "assets/test_samples/user_football_test.png"
        }

        selected_sample_key = st.selectbox(
            "Or Select Pre-Loaded Clinical Case:",
            list(sample_options.keys()),
            index=0,
            help="Load verified frontal thoracic radiographs or test the non-CXR safety rejection gate."
        )

        active_image_source = None
        sample_name = None
        if uploaded_file is not None:
            active_image_source = uploaded_file
            sample_name = uploaded_file.name
        elif sample_options[selected_sample_key] is not None:
            active_image_source = sample_options[selected_sample_key]
            sample_name = selected_sample_key

        st.markdown("<hr style='border: 1px solid #1E293B; margin: 14px 0;'/>", unsafe_allow_html=True)
        
        # Real-Time Signal Extraction
        tensor, display_dict, val_result = None, None, None
        if active_image_source is not None:
            try:
                tensor, display_dict = preprocess_xray(
                    active_image_source,
                    clip_limit=2.0,
                    tile_grid=(8, 8),
                    brightness=curr_bright,
                    contrast=curr_contrast,
                    black_level=curr_black,
                    gamma=curr_gamma,
                    invert=curr_invert
                )
                val_result = validate_chest_xray(display_dict["raw_original"])
                
                with st.container(border=True):
                    gate_status = "🟢 VALID FRONTAL CXR" if val_result["is_valid"] else "🔴 NON-CXR REJECTED"
                    st.markdown(f"**Anatomical Quality:** `{gate_status}`")
                    st.markdown(f"**CXR Probability:** `{val_result['confidence']}%`")
                    st.markdown(f"**Detector Resolution:** `{display_dict['raw_original'].shape[1]} × {display_dict['raw_original'].shape[0]}`")
                    st.markdown(f"**Shannon Entropy:** `{val_result['metrics']['shannon_entropy']} bits`")
                    st.markdown(f"**Hue Saturation:** `{val_result['metrics']['mean_saturation']:.3f}`")
            except Exception as e:
                st.error(f"Signal extraction error: {e}")
        else:
            st.markdown("<small style='color: #64748B;'>Select or upload a radiograph above to begin diagnostic telemetry.</small>", unsafe_allow_html=True)

        st.markdown("<hr style='border: 1px solid #1E293B; margin: 16px 0;'/>", unsafe_allow_html=True)
        st.markdown("<small style='color: #64748B;'>MedX PACS v2.4 • Clinical Radiology Intelligence</small>", unsafe_allow_html=True)

    # =========================================================================
    # MAIN HEADER & WORKSPACE HUD
    # =========================================================================
    st.title("🩻 MedX: NIH ChestX-ray14 Diagnostic Workstation")
    st.markdown(
        "<span style='color: #94A3B8; font-size: 15px;'>End-to-End Guided Clinical Flow: Ingestion Gate ➔ Radiologic PACS Studio ➔ AI 14-Disease Risk Spectrum ➔ Grad-CAM Explainability ➔ Clinical Reporting</span>",
        unsafe_allow_html=True
    )
    st.markdown("<hr style='border: 1px solid #1E293B; margin-top: 10px; margin-bottom: 20px;'/>", unsafe_allow_html=True)

    # Primary Navigation Tabs
    tab_workflow, tab_evaluation, tab_architecture = st.tabs([
        "🩺 CLINICAL DIAGNOSTIC WORKFLOW",
        "📊 MODEL EVALUATION & BENCHMARKS",
        "🔬 SYSTEM ARCHITECTURE & METHODS"
    ])

    # =========================================================================
    # TAB 1: CLINICAL DIAGNOSTIC WORKFLOW (THE GUIDED FLOW)
    # =========================================================================
    with tab_workflow:
        # If no study is ingested yet, guide the user to Step 1
        has_study = (active_image_source is not None and tensor is not None and display_dict is not None and val_result is not None)
        current_step = st.session_state.current_workflow_step

        # Visual Step Progression Stepper Bar
        col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
        
        with col_s1:
            btn_style_1 = "primary" if current_step == 1 else "secondary"
            if st.button("1. Ingestion & Gate", use_container_width=True, type=btn_style_1):
                set_step(1)
                st.rerun()

        with col_s2:
            btn_style_2 = "primary" if current_step == 2 else "secondary"
            if st.button("2. PACS Studio", use_container_width=True, type=btn_style_2, disabled=not has_study):
                set_step(2)
                st.rerun()

        with col_s3:
            btn_style_3 = "primary" if current_step == 3 else "secondary"
            if st.button("3. AI Diagnosis (14 Pathologies)", use_container_width=True, type=btn_style_3, disabled=not has_study):
                set_step(3)
                st.rerun()

        with col_s4:
            btn_style_4 = "primary" if current_step == 4 else "secondary"
            if st.button("4. Grad-CAM Heatmaps", use_container_width=True, type=btn_style_4, disabled=not has_study):
                set_step(4)
                st.rerun()

        with col_s5:
            btn_style_5 = "primary" if current_step == 5 else "secondary"
            if st.button("5. Clinical Report", use_container_width=True, type=btn_style_5, disabled=not has_study):
                set_step(5)
                st.rerun()

        st.markdown("<hr style='border: 1px solid #1E293B; margin: 12px 0 20px 0;'/>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # CASE A: NO STUDY LOADED
        # ---------------------------------------------------------------------
        if not has_study:
            st.markdown("<div style='text-align: center; padding: 50px 20px; border: 1px dashed #334155; border-radius: 8px; background-color: #0B0F19;'>", unsafe_allow_html=True)
            st.markdown("<h3 style='color: #F8FAFC; margin-bottom: 6px;'>STAGE 1: PATIENT RADIOGRAPH INGESTION REQUIRED</h3>", unsafe_allow_html=True)
            st.markdown("<p style='color: #94A3B8; font-size: 14px; max-width: 650px; margin: 0 auto 20px auto;'>Please upload a patient frontal chest radiograph (PNG/JPG) using the left sidebar, or select one of the pre-loaded clinical cases below to activate the diagnostic pipeline.</p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<br/>", unsafe_allow_html=True)
            st.markdown("#### ⚡ Quick-Start Clinical Demonstration Cases")
            
            col_c1, col_c2, col_c3 = st.columns(3)
            with col_c1:
                with st.container(border=True):
                    st.markdown("**Case 01: Cardiomegaly / Effusion**")
                    st.markdown("<small style='color: #94A3B8;'>Demonstrates cardiac enlargement and pleural blunting.</small>", unsafe_allow_html=True)
                    if st.button("Load Case 01", key="btn_quick_1", use_container_width=True):
                        st.info("Select 'Sample 01' from the left sidebar to load immediately.")
            
            with col_c2:
                with st.container(border=True):
                    st.markdown("**Case 04: Pneumothorax / Collapse**")
                    st.markdown("<small style='color: #94A3B8;'>Demonstrates apical pleural line and hyperlucency.</small>", unsafe_allow_html=True)
                    if st.button("Load Case 04", key="btn_quick_4", use_container_width=True):
                        st.info("Select 'Sample 04' from the left sidebar to load immediately.")

            with col_c3:
                with st.container(border=True):
                    st.markdown("**Safety Test: Non-CXR Image (Football)**")
                    st.markdown("<small style='color: #94A3B8;'>Tests the OOD anatomical rejection safety gate.</small>", unsafe_allow_html=True)
                    if st.button("Load Non-CXR Test", key="btn_quick_sport", use_container_width=True):
                        st.info("Select 'Non-CXR Safety Test' from the left sidebar.")

        # ---------------------------------------------------------------------
        # CASE B: STUDY LOADED BUT REJECTED BY OOD SAFETY GATE
        # ---------------------------------------------------------------------
        elif not val_result["is_valid"]:
            st.markdown("<div class='badge-rejected'>🛑 STAGE 1 SAFETY GATE: STUDY REJECTED (NON-CHEST X-RAY DETECTED)</div>", unsafe_allow_html=True)
            st.markdown("<br/>", unsafe_allow_html=True)

            with st.container(border=True):
                col_rej_img, col_rej_info = st.columns([1.1, 2.0])
                
                with col_rej_img:
                    st.image(display_dict["raw_rgb"], use_container_width=True)
                    st.caption(f"Uploaded Study: {sample_name}")

                with col_rej_info:
                    st.markdown("<h3 style='color: #F87171; margin-top: 0;'>⚠️ Thoracic Projection Criteria Failed</h3>", unsafe_allow_html=True)
                    st.markdown(
                        """
                        The uploaded image **does not exhibit thoracic projection radiography characteristics**.
                        To maintain diagnostic integrity and prevent misleading clinical outputs, **automated pathology prediction is inhibited**.
                        """
                    )
                    st.markdown("#### Detected Optical & Anatomical Violations:")
                    for reason in val_result["reasons"]:
                        st.markdown(f"- ❌ **{reason}**")

                    st.markdown("<hr style='border: 1px solid #331111; margin: 12px 0;'/>", unsafe_allow_html=True)
                    
                    # Telemetry Metrics Grid
                    m = val_result["metrics"]
                    col_t1, col_t2, col_t3 = st.columns(3)
                    with col_t1:
                        st.metric("Aspect Ratio", f"{m['aspect_ratio']}:1")
                        st.metric("Shannon Entropy", f"{m['shannon_entropy']} bits")
                    with col_t2:
                        st.metric("Color Saturation", f"{m['mean_saturation']:.3f}")
                        st.metric("Hue Variance", f"{m['circular_hue_var']:.3f}")
                    with col_t3:
                        st.metric("Bilateral Symmetry", f"{m['bilateral_symmetry']:.2f}")
                        st.metric("Lung Zone Intensity", f"{m['lung_intensity']:.3f}")

            st.markdown("<br/>", unsafe_allow_html=True)
            st.warning(
                "🛑 **CLINICAL SAFETY ENFORCEMENT:** In strict compliance with radiologic safety, the 14 U-Net and EfficientNet-B3 models "
                "will not evaluate non-chest imagery. Please upload a genuine frontal chest radiograph (PA or AP projection) to continue."
            )

            # Research override toggle for developers
            with st.expander("🛠️ Developer / Stress-Testing Safety Override", expanded=False):
                override_gate = st.checkbox(
                    "Bypass Safety Gate (Run inference on arbitrary non-medical study for stress testing)",
                    value=False,
                    key="override_safety_gate"
                )
                if override_gate:
                    st.error("⚠️ SAFETY OVERRIDE ACTIVE: Pathologies predicted below on this non-CXR image are clinically invalid artifacts.")
                else:
                    st.stop()

        # ---------------------------------------------------------------------
        # CASE C: VALID STUDY (OR OVERRIDE ACTIVE) - 5-STAGE CLINICAL WORKFLOW
        # ---------------------------------------------------------------------
        else:
            # Persistent Clinical Study Banner
            col_b1, col_b2, col_b3 = st.columns([2.0, 1.2, 0.8])
            with col_b1:
                st.markdown(f"**Current Study:** `{sample_name}` &nbsp;|&nbsp; **Modality:** `{val_result['modality_verdict']}`")
            with col_b2:
                st.markdown(f"**Quality Confidence:** `🟢 {val_result['confidence']}% Verified`")
            with col_b3:
                st.markdown(f"**Compute:** `{hardware_name}`")
            st.markdown("<hr style='border: 1px solid #1E293B; margin: 8px 0 16px 0;'/>", unsafe_allow_html=True)

            # =================================================================
            # STAGE 1: INGESTION & ANATOMICAL GATE
            # =================================================================
            if current_step == 1:
                st.markdown("### 📥 Stage 1: Radiograph Ingestion & Quality Verification")
                st.markdown(
                    "<span style='color: #94A3B8;'>Anatomical quality verification ensures projection criteria, detector plate physics, and thoracic bilateral symmetry before deep neural classification.</span>",
                    unsafe_allow_html=True
                )
                st.markdown("<br/>", unsafe_allow_html=True)

                col_img, col_metrics = st.columns([1.1, 1.3])

                with col_img:
                    st.image(display_dict["raw_original"], use_container_width=True)
                    st.caption(f"Native Radiograph: {display_dict['raw_original'].shape[1]} × {display_dict['raw_original'].shape[0]} px")

                with col_metrics:
                    st.markdown("<div class='badge-verified'>✅ ANATOMICALLY VERIFIED CHEST RADIOGRAPH</div>", unsafe_allow_html=True)
                    st.markdown("<br/>", unsafe_allow_html=True)
                    
                    m = val_result["metrics"]
                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        st.metric("Modality Confidence", f"{val_result['confidence']}%")
                        st.metric("Shannon Information Entropy", f"{m['shannon_entropy']} bits")
                        st.metric("Mean Polychromatic Saturation", f"{m['mean_saturation']:.3f}")
                    with col_m2:
                        st.metric("Thoracic Aspect Ratio", f"{m['aspect_ratio']}:1")
                        st.metric("Bilateral Hemithorax Symmetry", f"{m['bilateral_symmetry']:.2f}")
                        st.metric("Lung Radiolucency Mean", f"{m['lung_intensity']:.3f}")

                    st.markdown("<br/>", unsafe_allow_html=True)
                    with st.container(border=True):
                        st.markdown("**🛡️ Pre-Inference Ingestion Check:** Passed all 5 radiological validation filters.")
                        st.markdown("- ✅ Monochrome projection attenuation confirmed")
                        st.markdown("- ✅ Standard detector plate aspect ratio ($0.55 - 1.60$) verified")
                        st.markdown("- ✅ Natural radiographic tissue density distribution confirmed")
                        st.markdown("- ✅ Bilateral pulmonary hemithorax symmetry detected")

                st.markdown("<br/>", unsafe_allow_html=True)
                col_nav1, col_nav2 = st.columns([3, 1])
                with col_nav2:
                    if st.button("Proceed to Stage 2: PACS Studio ➜", use_container_width=True):
                        set_step(2)
                        st.rerun()

            # =================================================================
            # STAGE 2: RADIOLOGIC PACS STUDIO & OPTICAL INSPECTION
            # =================================================================
            elif current_step == 2:
                st.markdown("### 🩻 Stage 2: Radiologic PACS Studio & Optical Inspection")
                st.markdown(
                    "<span style='color: #94A3B8;'>High-fidelity optical zoom and real-time radiologic window/level controls for fine pulmonary, pleural, and mediastinal tissue differentiation.</span>",
                    unsafe_allow_html=True
                )
                st.markdown("<br/>", unsafe_allow_html=True)

                # Optical Zoom & Anatomical Preset Toolbar
                col_z1, col_z2 = st.columns([1.4, 2.6])
                with col_z1:
                    zoom_factor = st.slider(
                        "Magnification Level:",
                        1.0, 4.0, 1.0, 0.1,
                        help="Optical zoom cropped directly from full-resolution native radiograph pixels."
                    )
                with col_z2:
                    zoom_roi = st.selectbox(
                        "Anatomical Target / Preset:",
                        [
                            "Full Thorax (Overview)",
                            "Apices (Upper Lungs / Clavicular)",
                            "Right Mid-Lung & Hilum",
                            "Left Mid-Lung & Hilum",
                            "Cardiac Silhouette & Mediastinum",
                            "Left Costophrenic Sulcus (Pleural Base)",
                            "Right Costophrenic Sulcus (Pleural Base)",
                            "Bilateral Basilar Zones",
                            "Custom Pan / Manual Coordinate Focus"
                        ],
                        index=0
                    )

                pan_x, pan_y = 0.50, 0.50
                if zoom_roi == "Custom Pan / Manual Coordinate Focus":
                    col_px, col_py = st.columns(2)
                    with col_px:
                        pan_x = st.slider("Horizontal Pan (Left ⟷ Right):", 0.05, 0.95, 0.50, 0.02)
                    with col_py:
                        pan_y = st.slider("Vertical Pan (Apices ⟷ Bases):", 0.05, 0.95, 0.50, 0.02)

                adj_base_choice = st.radio(
                    "Manual Density Tuning Target Layer:",
                    ["CLAHE Enhanced Radiograph (Standard Clinical Practice)", "Pure Native Detector Raw"],
                    index=0,
                    horizontal=True,
                    help="Choose whether manual radiological density controls are applied to the standardized CLAHE image or the pure unenhanced raw radiograph."
                )

                # High-res optical crops
                source_raw = display_dict.get("raw_original", display_dict["raw_rgb"])
                source_clahe = display_dict.get("clahe_original", display_dict["clahe_rgb"])
                region_clean = zoom_roi.split(" (")[0]

                if zoom_factor > 1.02 or zoom_roi != "Full Thorax (Overview)":
                    img_to_display_raw = get_zoomed_viewport(source_raw, zoom_factor, region_clean, center_x=pan_x, center_y=pan_y)
                    img_to_display_clahe = get_zoomed_viewport(source_clahe, zoom_factor, region_clean, center_x=pan_x, center_y=pan_y)
                    zoom_badge = f" <span style='color: #10B981; font-size: 11px;'>[{zoom_factor:.1f}x • {zoom_roi}]</span>"
                else:
                    img_to_display_raw = source_raw
                    img_to_display_clahe = source_clahe
                    zoom_badge = ""

                # 4-Column Radiologic Inspection Workbench
                col_raw, col_clahe, col_adj, col_controls = st.columns([1.0, 1.0, 1.0, 1.25])

                # Process Window/Level controls first to guarantee real-time reactive values
                with col_controls:
                    st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>Window/Level Controls</p>", unsafe_allow_html=True)
                    with st.container(border=True):
                        st.markdown("<small style='color: #94A3B8; font-weight: 600;'>Clinical Window Presets:</small>", unsafe_allow_html=True)
                        cp1, cp2, cp3 = st.columns(3)
                        with cp1:
                            st.button("🫁 Lung", on_click=set_preset_lung, use_container_width=True, help="Optimized for parenchymal infiltrates & nodules")
                        with cp2:
                            st.button("🦴 Bone", on_click=set_preset_bone, use_container_width=True, help="High contrast for rib fractures & trabeculae")
                        with cp3:
                            st.button("🫀 Soft", on_click=set_preset_soft_tissue, use_container_width=True, help="Penetrating window for cardiac & mediastinum")

                        st.button("↺ Reset to Ground State", on_click=reset_all_intensity, use_container_width=True)
                        st.markdown("<hr style='border: 1px solid #1E293B; margin: 8px 0 10px 0;'/>", unsafe_allow_html=True)
                        active_black = st.slider("Black Level Floor:", 0, 80, key="slider_black_level", help="Suppresses background noise, deepening air space blacks.")
                        active_bright = st.slider("Brightness (Window Level):", -80, 80, step=5, key="slider_brightness")
                        active_contrast = st.slider("Contrast (Window Width):", 0.5, 2.5, step=0.1, key="slider_contrast")
                        active_gamma = st.slider("Gamma Density Curve:", 0.5, 2.0, step=0.05, key="slider_gamma")
                        active_invert = st.checkbox("Invert Polarity (Black Bone)", key="slider_invert")

                # Real-time reactive density adjustment directly on the active viewport image
                base_for_adj = img_to_display_clahe if "CLAHE" in adj_base_choice else img_to_display_raw
                img_to_display_adj = apply_radiological_adjustments(
                    base_for_adj,
                    brightness=active_bright,
                    contrast=active_contrast,
                    black_level=active_black,
                    gamma=active_gamma,
                    invert=active_invert
                )

                with col_raw:
                    st.markdown(f"<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>1. Raw Input (Native){zoom_badge}</p>", unsafe_allow_html=True)
                    st.image(img_to_display_raw, use_container_width=True)
                    st.caption("Pristine detector capture")

                with col_clahe:
                    st.markdown(f"<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>2. CLAHE Enhanced{zoom_badge}</p>", unsafe_allow_html=True)
                    st.image(img_to_display_clahe, use_container_width=True)
                    st.caption("Standardized model input")

                with col_adj:
                    st.markdown(f"<p style='font-weight: 700; font-size: 12px; color: #38BDF8; text-transform: uppercase; margin-bottom: 8px;'>3. Adjusted Radiograph{zoom_badge}</p>", unsafe_allow_html=True)
                    st.image(img_to_display_adj, use_container_width=True)
                    dyn_range = f"[{np.min(img_to_display_adj)} - {np.max(img_to_display_adj)}]"
                    st.caption(f"Manual density view • DynRange: {dyn_range} • Mean: {np.mean(img_to_display_adj):.1f}")

                st.markdown("<br/>", unsafe_allow_html=True)

                # Interactive Deep-Zoom Pan/Zoom Canvas Expander
                with st.expander("🔍 Open Interactive Deep-Zoom Canvas (Continuous Mouse-Wheel & Drag)", expanded=False):
                    st.markdown("<small style='color: #94A3B8;'>Continuous mouse-wheel magnification (1.0x to 6.0x) and click-and-drag panning for fine interstitial border analysis.</small>", unsafe_allow_html=True)
                    canvas_modality = st.radio(
                        "Viewport Modality:",
                        ["Adjusted Radiograph (Active Density Controls)", "CLAHE Enhanced", "Raw Radiograph (Native)"],
                        horizontal=True
                    )
                    if canvas_modality == "Raw Radiograph (Native)":
                        render_interactive_zoom_viewer(source_raw, height=520)
                    elif canvas_modality == "CLAHE Enhanced":
                        render_interactive_zoom_viewer(source_clahe, height=520)
                    else:
                        full_base = source_clahe if "CLAHE" in adj_base_choice else source_raw
                        full_adjusted = apply_radiological_adjustments(
                            full_base,
                            brightness=active_bright,
                            contrast=active_contrast,
                            black_level=active_black,
                            gamma=active_gamma,
                            invert=active_invert
                        )
                        render_interactive_zoom_viewer(full_adjusted, height=520)

                st.markdown("<br/>", unsafe_allow_html=True)
                col_back, col_next = st.columns([1, 1])
                with col_back:
                    if st.button("⬅️ Back to Stage 1: Ingestion", use_container_width=True):
                        set_step(1)
                        st.rerun()
                with col_next:
                    if st.button("Proceed to Stage 3: AI Diagnosis ➜", use_container_width=True):
                        set_step(3)
                        st.rerun()

            # =================================================================
            # STAGE 3: AI MULTI-PATHOLOGY DIAGNOSTIC SPECTRUM (14 DISEASES)
            # =================================================================
            elif current_step == 3:
                st.markdown("### 🧬 Stage 3: AI Multi-Pathology Diagnostic Spectrum (14 Diseases)")
                st.markdown(
                    "<span style='color: #94A3B8;'>Simultaneous 14-disease probability percentage evaluation via PyTorch EfficientNet-B3, paired with 14 independent binary U-Nets and dual-model consensus validation.</span>",
                    unsafe_allow_html=True
                )
                st.markdown("<br/>", unsafe_allow_html=True)

                # Architecture Paradigm Selector
                paradigm = st.radio(
                    "Select Classification Architecture:",
                    [
                        "Multiclass EfficientNet-B3 (PyTorch CUDA Accelerated - All 14 Diseases)",
                        "14 Independent Binary U-Net Classifiers (Pairwise No-Finding vs. Target)",
                        "Dual-Model Diagnostic Consensus (U-Net vs. EfficientNet Cross-Validation)"
                    ],
                    index=0,
                    horizontal=False
                )
                st.markdown("<br/>", unsafe_allow_html=True)

                # PARADIGM 1: MULTICLASS EFFICIENTNET-B3
                if "Multiclass" in paradigm:
                    col_mc_head, col_mc_thresh = st.columns([2.5, 1.5])
                    with col_mc_head:
                        st.markdown(
                            f"**Backbone:** `EfficientNet-B3` &nbsp;|&nbsp; "
                            f"**Compute:** `{hardware_name}` &nbsp;|&nbsp; "
                            f"**Checkpoint:** `efficientnet_b3_best_val_loss.pth`"
                        )
                    with col_mc_thresh:
                        eff_threshold = st.slider("Diagnostic Decision Cutoff:", 0.10, 0.90, 0.50, 0.05)

                    eff_output = predict_multiclass_efficientnet(display_dict["raw_rgb"], threshold=eff_threshold)
                    eff_report = generate_multiclass_clinical_report(eff_output)

                    # Diagnostic Spectrum Callout Banner
                    with st.container(border=True):
                        col_d1, col_d2 = st.columns([2.2, 1.2])
                        with col_d1:
                            st.markdown("<small style='color: #94A3B8; text-transform: uppercase; font-weight: 600;'>THORACIC MULTI-PATHOLOGY RISK SPECTRUM</small>", unsafe_allow_html=True)
                            st.markdown("<h2 style='color: #FFFFFF; margin: 4px 0 10px 0;'>14-Disease Probability Percentages</h2>", unsafe_allow_html=True)
                            if eff_output["positive_count"] > 0:
                                st.markdown(f"<div class='badge-positive'>ELEVATED RISK: {eff_output['positive_count']} CONDITIONS EXCEED CUTOFF ({eff_threshold*100:.0f}%)</div>", unsafe_allow_html=True)
                            else:
                                st.markdown("<div class='badge-negative'>NORMAL SCREENING: ALL 14 CONDITIONS BELOW CLINICAL CUTOFF</div>", unsafe_allow_html=True)

                        with col_d2:
                            top_res = eff_output["results"][0] if eff_output["results"] else None
                            top_pct = (top_res["probability"] * 100.0) if top_res else 0.0
                            top_name = top_res["display_name"] if top_res else "None"
                            st.metric("Highest Condition Risk", f"{top_pct:.2f}% ({top_name})")
                            st.metric("Inference Latency", f"{eff_output['latency_ms']:.1f} ms")

                        st.markdown("<hr style='border: 1px solid #1E293B; margin: 14px 0;'/>", unsafe_allow_html=True)
                        if eff_output["positive_count"] > 0:
                            flagged_list = " • ".join([f"**{r['display_name']}**: `{r['probability']*100:.2f}%`" for r in eff_output["positive_findings"]])
                            st.markdown(f"**Conditions Exceeding Cutoff ({eff_threshold*100:.0f}%):** {flagged_list}")
                        else:
                            st.markdown(f"**Diagnostic Status:** All 14 evaluated conditions are below the active cutoff of `{eff_threshold*100:.0f}%`.")

                        st.markdown(f"**Radiologist Impression:** {eff_report['impression']}")
                        st.markdown(f"**Triage Recommendation:** {eff_report['recommendation']}")

                    st.markdown("<br/>", unsafe_allow_html=True)

                    # KPI Counters
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    with col_m1:
                        st.metric("Total Pathologies Evaluated", "14 Classes")
                    with col_m2:
                        st.metric("Pathologies Flagged", f"{eff_output['positive_count']} Above Cutoff")
                    with col_m3:
                        st.metric("Negative Screenings", f"{14 - eff_output['positive_count']} Normal")
                    with col_m4:
                        st.metric("Active Decision Cutoff", f"{eff_threshold*100:.1f}%")

                    st.markdown("<br/>", unsafe_allow_html=True)

                    # Sub-tabs for viewing modes: Cards | Audit Table | Bar Chart
                    tab_cards, tab_table, tab_chart = st.tabs([
                        "🗂️ 14-PATHOLOGY RISK CARDS",
                        "📋 DETAILED AUDIT TABLE",
                        "📊 PROBABILITY SPECTRUM CHART"
                    ])

                    with tab_cards:
                        st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 12px;'>14-Disease Probability Percentage Cards</p>", unsafe_allow_html=True)
                        cols_grid = st.columns(4)
                        for idx, r in enumerate(eff_output["results"]):
                            col_target = cols_grid[idx % 4]
                            with col_target:
                                with st.container(border=True):
                                    prob_pct = r["probability"] * 100.0
                                    status_color = "#F87171" if r["is_positive"] else "#10B981"
                                    status_label = "🔴 ABOVE CUTOFF" if r["is_positive"] else "🟢 NORMAL"
                                    st.markdown(f"<p style='font-weight: 700; font-size: 13px; color: #F8FAFC; margin-bottom: 2px;'>{r['display_name']}</p>", unsafe_allow_html=True)
                                    st.markdown(f"<h3 style='margin: 0; color: {status_color}; font-family: monospace;'>{prob_pct:.2f}%</h3>", unsafe_allow_html=True)
                                    st.progress(min(max(float(r["probability"]), 0.0), 1.0))
                                    st.markdown(f"<small style='color: #64748B;'>Cutoff: {eff_threshold*100:.1f}% • {status_label}</small>", unsafe_allow_html=True)

                    with tab_table:
                        rows_eff = []
                        for r in eff_output["results"]:
                            status_str = "ABNORMAL (+)" if r["is_positive"] else "NORMAL (-)"
                            margin_pct = r["margin"] * 100.0
                            margin_str = f"+{margin_pct:.2f}%" if margin_pct >= 0 else f"{margin_pct:.2f}%"
                            rows_eff.append({
                                "Pathology / Condition": r["display_name"],
                                "Probability Percentage (%)": f"{r['probability']*100:.2f}%",
                                "Decision Cutoff (%)": f"{eff_threshold*100:.1f}%",
                                "Delta vs Cutoff": margin_str,
                                "Screening Status": status_str,
                                "Diagnostic Confidence": f"{r['confidence_score']:.1f}%"
                            })
                        st.dataframe(pd.DataFrame(rows_eff), use_container_width=True, hide_index=True)

                    with tab_chart:
                        chart_data = pd.DataFrame({
                            "Pathology": [r["display_name"] for r in eff_output["results"]],
                            "Probability (%)": [r["probability"] * 100.0 for r in eff_output["results"]]
                        }).set_index("Pathology")
                        try:
                            st.bar_chart(chart_data)
                        except Exception as e:
                            st.dataframe(chart_data)

                # PARADIGM 2: 14 BINARY U-NET CLASSIFIERS
                elif "Binary" in paradigm:
                    panel_results = predict_all_diseases(tensor, display_dict)
                    report = generate_clinical_text_report(panel_results)

                    with st.container(border=True):
                        col_diag1, col_diag2 = st.columns([2.2, 1.2])
                        with col_diag1:
                            st.markdown("<small style='color: #94A3B8; text-transform: uppercase; font-weight: 600;'>14 BINARY U-NET ENCODER-DECODER PANEL</small>", unsafe_allow_html=True)
                            st.markdown("<h2 style='color: #FFFFFF; margin: 4px 0 10px 0;'>14-Disease Probability Percentages Spectrum</h2>", unsafe_allow_html=True)
                            if report["has_pathology"]:
                                st.markdown(f"<div class='badge-positive'>ELEVATED RISK: {len([r for r in panel_results if r['is_positive']])} OF 14 MODELS FLAG ABNORMALITY</div>", unsafe_allow_html=True)
                            else:
                                st.markdown(f"<div class='badge-negative'>NORMAL SCREENING: ALL 14 MODELS CLASSIFIED AS NO FINDING</div>", unsafe_allow_html=True)

                        with col_diag2:
                            top_p = panel_results[0] if panel_results else None
                            st.metric("Highest Condition Risk", f"{top_p['probability']*100:.2f}% ({top_p['display_name']})" if top_p else "None")
                            st.metric("Diagnostic Confidence", f"{report['confidence_score']:.1f}%")

                        st.markdown("<hr style='border: 1px solid #1E293B; margin: 14px 0;'/>", unsafe_allow_html=True)
                        st.markdown(f"**Impression:** {report['impression']}")
                        st.markdown(f"**Pattern Rationale:** {report['pattern_rationale']}")
                        st.markdown(f"**Recommendation:** {report['recommendation']}")

                    st.markdown("<br/>", unsafe_allow_html=True)

                    mode = st.radio("Binary View:", ["Full 14-Disease Screening Panel", "Single Pathology Drilldown"], horizontal=True)
                    if mode == "Full 14-Disease Screening Panel":
                        rows_unet = []
                        for r in panel_results:
                            status_str = "ABNORMAL (+)" if r["is_positive"] else "NORMAL (-)"
                            margin_pct = r["margin"] * 100.0
                            margin_str = f"+{margin_pct:.2f}%" if margin_pct >= 0 else f"{margin_pct:.2f}%"
                            rows_unet.append({
                                "Binary Model": f"No Finding vs. {r['display_name']}",
                                "Status": status_str,
                                "Probability (%)": f"{r['probability']*100:.2f}%",
                                "Calibrated Cutoff (%)": f"{r['threshold']*100:.1f}%",
                                "Margin (%)": margin_str,
                                "Confidence": f"{r['confidence_score']:.1f}%"
                            })
                        st.dataframe(pd.DataFrame(rows_unet), use_container_width=True, hide_index=True)
                    else:
                        selected_dis = st.selectbox("Select Target Disease:", DISEASE_KEYS, format_func=lambda x: f"No Finding vs. {DISEASE_DISPLAY_NAMES[x]}")
                        info = get_model_info(selected_dis)
                        default_t = info["threshold"] if info else 0.50
                        pred = predict_single_disease(tensor, display_dict, selected_dis, custom_threshold=default_t)
                        
                        with st.container(border=True):
                            st.markdown(f"**Target Model:** `No Finding vs. {pred['display_name']}`")
                            col_r1, col_r2, col_r3 = st.columns(3)
                            with col_r1:
                                st.metric("Probability Percentage", f"{pred['probability']*100:.2f}%")
                            with col_r2:
                                st.metric("Calibrated Cutoff", f"{pred['threshold']*100:.1f}%")
                            with col_r3:
                                st.metric("Diagnostic Confidence", f"{pred['confidence_score']:.1f}%")

                # PARADIGM 3: DUAL-MODEL CONSENSUS
                else:
                    panel_unet = predict_all_diseases(tensor, display_dict)
                    eff_output = predict_multiclass_efficientnet(display_dict["raw_rgb"], threshold=0.50)
                    consensus_data = compute_dual_model_consensus(panel_unet, eff_output["results"])

                    col_c1, col_c2, col_c3 = st.columns(3)
                    with col_c1:
                        st.metric("Diagnostic Consensus Rate", f"{consensus_data['consensus_rate_pct']}%")
                    with col_c2:
                        st.metric("Agreement Count", f"{consensus_data['agreement_count']} / {consensus_data['total_classes']} Classes")
                    with col_c3:
                        st.metric("Discrepancies for Audit", f"{consensus_data['total_classes'] - consensus_data['agreement_count']} Classes")

                    st.markdown("<br/>", unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame(consensus_data["comparison_rows"]), use_container_width=True, hide_index=True)

                st.markdown("<br/>", unsafe_allow_html=True)
                col_back, col_next = st.columns([1, 1])
                with col_back:
                    if st.button("⬅️ Back to Stage 2: PACS Studio", use_container_width=True):
                        set_step(2)
                        st.rerun()
                with col_next:
                    if st.button("Proceed to Stage 4: Grad-CAM Explainability ➜", use_container_width=True):
                        set_step(4)
                        st.rerun()

            # =================================================================
            # STAGE 4: GRAD-CAM SPATIAL EXPLAINABILITY & HEATMAPS
            # =================================================================
            elif current_step == 4:
                st.markdown("### 🎯 Stage 4: Grad-CAM Radiologic Explainability")
                st.markdown(
                    "<span style='color: #94A3B8;'>Gradient-weighted Class Activation Mapping (Grad-CAM) inspects the convolutional feature activations of the EfficientNet-B3 network, highlighting the exact spatial regions that contributed to any specific disease prediction.</span>",
                    unsafe_allow_html=True
                )
                st.markdown("<br/>", unsafe_allow_html=True)

                # Grad-CAM Parameter Controls
                col_g1, col_g2, col_g3, col_g4 = st.columns([2.0, 1.6, 1.2, 1.2])
                with col_g1:
                    disease_options = ["Auto: Highest Predicted Risk"] + DISEASE_KEYS
                    selected_target = st.selectbox(
                        "Target Pathology for Grad-CAM:",
                        disease_options,
                        index=0,
                        format_func=lambda x: "🎯 Auto (Highest Predicted Risk)" if x.startswith("Auto") else f"🩻 {DISEASE_DISPLAY_NAMES.get(x, x)}",
                        help="Generate spatial heatmaps highlighting where the convolutional neural network detected signs of this condition."
                    )
                with col_g2:
                    colormap_choice = st.selectbox("Heatmap Colormap:", list(COLORMAP_PRESETS.keys()), index=0)
                with col_g3:
                    cam_alpha = st.slider("Heatmap Opacity (α):", 0.10, 0.90, 0.45, 0.05)
                with col_g4:
                    cam_noise = st.slider("Noise Filter:", 0.00, 0.40, 0.10, 0.05)

                target_key = "top_finding" if selected_target.startswith("Auto") else selected_target

                try:
                    with st.spinner("Computing Grad-CAM gradients on EfficientNet-B3..."):
                        gradcam_res = compute_efficientnet_gradcam(
                            display_dict["raw_original"],
                            disease_key=target_key,
                            colormap_name=colormap_choice,
                            alpha=cam_alpha,
                            noise_threshold=cam_noise
                        )

                    # 3-Column Synchronized Grad-CAM Inspection Layout
                    col_c1, col_c2, col_c3 = st.columns([1.0, 1.0, 1.1])

                    with col_c1:
                        st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>1. Baseline Frontal Radiograph</p>", unsafe_allow_html=True)
                        st.image(display_dict["raw_original"], use_container_width=True)
                        st.caption(f"Study: {sample_name}")

                    with col_c2:
                        st.markdown(f"<p style='font-weight: 700; font-size: 12px; color: #10B981; text-transform: uppercase; margin-bottom: 8px;'>2. Grad-CAM Overlay ({gradcam_res['display_name']})</p>", unsafe_allow_html=True)
                        st.image(gradcam_res["overlay_rgb"], use_container_width=True)
                        st.caption(f"Blended Feature Map (α={cam_alpha:.2f})")

                    with col_c3:
                        st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>3. Isolated Heatmap & Peak Localization</p>", unsafe_allow_html=True)
                        st.image(gradcam_res["heatmap_colored_rgb"], use_container_width=True)
                        
                        peak = gradcam_res["peak_info"]
                        with st.container(border=True):
                            st.markdown(f"**Target Pathology:** `{gradcam_res['display_name']}`")
                            st.markdown(f"**Peak Intensity:** `{peak['peak_intensity']}`")
                            st.markdown(f"**Anatomical Zone:** `🎯 {peak['anatomical_zone']}`")
                            st.markdown(f"**Hemithorax:** `{peak['hemithorax']}`")
                            st.markdown(f"**Normalized Coordinates:** `(X={peak['rel_x']:.2f}, Y={peak['rel_y']:.2f})`")

                    # Deep-Zoom Canvas for Grad-CAM
                    with st.expander("🔍 Inspect Grad-CAM Overlay in Interactive Deep-Zoom Canvas", expanded=False):
                        st.markdown("<small style='color: #94A3B8;'>Examine the registered Grad-CAM feature activations with continuous mouse-wheel zoom and drag-to-pan.</small>", unsafe_allow_html=True)
                        render_interactive_zoom_viewer(gradcam_res["overlay_rgb"], height=520)

                except Exception as e:
                    st.error(f"Grad-CAM feature extraction error: {e}")

                st.markdown("<br/>", unsafe_allow_html=True)
                col_back, col_next = st.columns([1, 1])
                with col_back:
                    if st.button("⬅️ Back to Stage 3: AI Diagnosis", use_container_width=True):
                        set_step(3)
                        st.rerun()
                with col_next:
                    if st.button("Proceed to Stage 5: Clinical Report ➜", use_container_width=True):
                        set_step(5)
                        st.rerun()

            # =================================================================
            # STAGE 5: STRUCTURED CLINICAL DIAGNOSTIC REPORT & EXPORT
            # =================================================================
            elif current_step == 5:
                st.markdown("### 📝 Stage 5: Structured Clinical Diagnostic Report & PACS Export")
                st.markdown(
                    "<span style='color: #94A3B8;'>Comprehensive radiologic report synthesizing automated image-to-text narrative impression, 14-disease probabilities, Grad-CAM spatial features, and triage recommendations.</span>",
                    unsafe_allow_html=True
                )
                st.markdown("<br/>", unsafe_allow_html=True)

                # Compute full diagnostic suite for report
                eff_output = predict_multiclass_efficientnet(display_dict["raw_rgb"], threshold=0.50)
                eff_report = generate_multiclass_clinical_report(eff_output)
                panel_unet = predict_all_diseases(tensor, display_dict)
                unet_report = generate_clinical_text_report(panel_unet)
                consensus_data = compute_dual_model_consensus(panel_unet, eff_output["results"])

                # Clinical Report Document Container
                with st.container(border=True):
                    col_rh1, col_rh2 = st.columns([2.5, 1.0])
                    with col_rh1:
                        st.markdown("## NIH CHESTX-RAY14 RADIOLOGY REPORT")
                        st.markdown("**Department of Thoracic Imaging • MedX Artificial Intelligence PACS**")
                    with col_rh2:
                        st.markdown(f"**Study ID:** `{sample_name}`")
                        st.markdown(f"**Device:** `{hardware_name}`")

                    st.markdown("<hr style='border: 1px solid #1E293B; margin: 12px 0;'/>", unsafe_allow_html=True)

                    st.markdown("#### 1. EXAMINATION & TECHNIQUE")
                    st.markdown(
                        f"- **Modality:** Frontal Chest Projection Radiograph (PA/AP)\n"
                        f"- **Quality Assessment:** Anatomically verified ({val_result['confidence']}% confidence)\n"
                        f"- **Matrix Resolution:** {display_dict['raw_original'].shape[1]} × {display_dict['raw_original'].shape[0]} pixels\n"
                        f"- **AI Backbones:** PyTorch EfficientNet-B3 (Multiclass) + 14 Independent U-Nets (Binary)"
                    )

                    st.markdown("<br/>", unsafe_allow_html=True)
                    st.markdown("#### 2. MULTICLASS 14-PATHOLOGY FINDINGS (EFFICIENTNET-B3)")
                    if eff_output["positive_count"] > 0:
                        st.markdown(f"**Elevated Risk Conditions (≥ 50.0% cutoff):**")
                        for r in eff_output["positive_findings"]:
                            st.markdown(f"- 🔴 **{r['display_name']}**: Probability `{r['probability']*100:.2f}%` (Cutoff: `50.0%`, Confidence: `{r['confidence_score']:.1f}%`)")
                    else:
                        st.markdown("✅ **Normal Screening**: All 14 evaluated conditions remain below the 50.0% decision threshold.")

                    st.markdown("<br/>", unsafe_allow_html=True)
                    st.markdown("#### 3. DUAL-MODEL DIAGNOSTIC CONSENSUS & CROSS-VALIDATION")
                    st.markdown(
                        f"- **Consensus Agreement Rate:** `{consensus_data['consensus_rate_pct']}%` ({consensus_data['agreement_count']} of 14 classes agree)\n"
                        f"- **Discrepancies for Audit:** `{consensus_data['total_classes'] - consensus_data['agreement_count']}` classes"
                    )

                    st.markdown("<br/>", unsafe_allow_html=True)
                    st.markdown("#### 4. RADIOLOGIST CLINICAL IMPRESSION")
                    st.markdown(f"> **{eff_report['impression']}**")

                    st.markdown("<br/>", unsafe_allow_html=True)
                    st.markdown("#### 5. LATENT PATTERN & REASONING RATIONALE")
                    st.markdown(f"> *{unet_report['pattern_rationale']}*")

                    st.markdown("<br/>", unsafe_allow_html=True)
                    st.markdown("#### 6. CLINICAL TRIAGE RECOMMENDATIONS")
                    st.markdown(f"- 📋 **Action:** {eff_report['recommendation']}")

                st.markdown("<br/>", unsafe_allow_html=True)

                # Report Export & Actions
                report_text = f"""================================================================================
MEDX CLINICAL RADIOLOGY REPORT (NIH CHESTX-RAY14)
================================================================================
Study Name:        {sample_name}
Modality:          Frontal Thoracic Projection Radiograph (PA/AP)
Verification:      Anatomically Verified Frontal CXR ({val_result['confidence']}%)
Compute Device:    {hardware_name}
================================================================================
14-DISEASE PROBABILITY PERCENTAGES (EFFICIENTNET-B3):
{chr(10).join([f"  - {r['display_name']:<22}: {r['probability']*100:6.2f}% [{'ABNORMAL' if r['is_positive'] else 'NORMAL'}]" for r in eff_output['results']])}

DUAL-MODEL CONSENSUS:
  - Agreement Rate:  {consensus_data['consensus_rate_pct']}% ({consensus_data['agreement_count']}/14 Classes)

CLINICAL IMPRESSION:
  {eff_report['impression']}

PATTERN RATIONALE:
  {unet_report['pattern_rationale']}

TRIAGE RECOMMENDATIONS:
  {eff_report['recommendation']}
================================================================================
Report Generated by MedX Diagnostic Workstation
================================================================================
"""
                col_rep1, col_rep2, col_rep3 = st.columns([1.5, 1.5, 1.5])
                with col_rep1:
                    st.download_button(
                        "💾 Download Report (TXT)",
                        data=report_text,
                        file_name=f"MedX_Report_{sample_name.replace('.png', '').replace('.jpg', '')}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                with col_rep2:
                    if st.button("⬅️ Back to Stage 4: Grad-CAM", use_container_width=True):
                        set_step(4)
                        st.rerun()
                with col_rep3:
                    if st.button("🔄 Analyze Another Study (Stage 1)", use_container_width=True):
                        set_step(1)
                        st.rerun()

    # =========================================================================
    # TAB 2: MODEL EVALUATION & BENCHMARKS
    # =========================================================================
    with tab_evaluation:
        st.markdown("### 📊 Performance Audit & Empirical Validation")
        st.markdown(
            "<span style='color: #94A3B8;'>Inspect training progression, loss/accuracy curves, and diagnostic metrics across both neural architectures.</span>",
            unsafe_allow_html=True
        )
        st.markdown("<br/>", unsafe_allow_html=True)

        eval_mode = st.radio(
            "Select Model Architecture for Audit:",
            ["Multiclass EfficientNet-B3 Architecture", "14 Independent Binary U-Net Classifiers"],
            horizontal=True
        )
        st.markdown("<hr style='border: 1px solid #1E293B; margin: 16px 0 24px 0;'/>", unsafe_allow_html=True)

        # Multiclass EfficientNet-B3 Audit
        if "EfficientNet" in eval_mode:
            st.markdown("#### EfficientNet-B3 Multiclass Thoracic Model Audit")
            
            mc_info = get_multiclass_model_info("efficientnet_b3_last_checkpoint.pth")
            if mc_info:
                col_e1, col_e2, col_e3, col_e4 = st.columns(4)
                with col_e1:
                    st.metric("Best Validation Loss", f"{mc_info['best_val_loss']:.4f}")
                with col_e2:
                    st.metric("Trained Epochs", f"{mc_info['total_epochs']} Epochs")
                with col_e3:
                    st.metric("Input Resolution", f"{mc_info['image_size']} × {mc_info['image_size']}")
                with col_e4:
                    st.metric("Batch Size", f"{mc_info['batch_size']}")

                st.markdown("<br/>", unsafe_allow_html=True)

                hist_df = get_multiclass_history_dataframe()
                if not hist_df.empty:
                    col_plot1, col_plot2 = st.columns(2)
                    with col_plot1:
                        st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase;'>Training vs. Validation Loss (Epochs 1-9)</p>", unsafe_allow_html=True)
                        loss_chart = hist_df.set_index("Epoch")[["Train Loss", "Val Loss"]]
                        try:
                            st.line_chart(loss_chart)
                        except Exception:
                            st.dataframe(loss_chart)
                    
                    with col_plot2:
                        st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase;'>Training vs. Validation Accuracy (Epochs 1-9)</p>", unsafe_allow_html=True)
                        acc_chart = hist_df.set_index("Epoch")[["Train Acc (%)", "Val Acc (%)"]]
                        try:
                            st.line_chart(acc_chart)
                        except Exception:
                            st.dataframe(acc_chart)

                    st.markdown("<br/>", unsafe_allow_html=True)
                    st.markdown("#### Epoch Progression Telemetry")
                    st.dataframe(hist_df, use_container_width=True, hide_index=True)

                with st.expander("Inspected PyTorch Checkpoint Metadata", expanded=False):
                    st.json({
                        "architecture": mc_info["architecture"],
                        "checkpoint_file": mc_info["checkpoint_name"],
                        "file_size": f"{mc_info['file_size_mb']} MB",
                        "num_classes": mc_info["num_classes"],
                        "classes": mc_info["labels"],
                        "hardware_runtime": hardware_name
                    })
            else:
                st.warning("No multiclass checkpoint found in Multiclass_checkpoints/.")

        # 14 Binary U-Nets Audit
        else:
            st.markdown("#### 14 Independent Binary U-Net Classifiers: Performance Audit")
            st.markdown(
                "<span style='color: #94A3B8;'>Each classifier was trained and validated independently on patient-level stratified cohorts (500 vs. 500).</span>",
                unsafe_allow_html=True
            )
            
            summary_df = get_metrics_summary_dataframe()
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            st.markdown("<hr style='border: 1px solid #1E293B; margin: 30px 0;'/>", unsafe_allow_html=True)
            st.markdown("### Individual Pathology Deep-Dive & Evaluation Assets")

            selected_eval_disease = st.selectbox(
                "Select Classifier for Clinical Audit:",
                DISEASE_KEYS,
                format_func=lambda x: f"No Finding vs. {DISEASE_DISPLAY_NAMES[x]} Model Audit"
            )

            eval_info = get_model_info(selected_eval_disease)

            if eval_info:
                assets = eval_info["assets"]
                m = eval_info["metrics"]

                col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
                with col_m1:
                    st.metric("Test Accuracy", f"{m['accuracy']:.3f}" if m["accuracy"] is not None else "Pending")
                with col_m2:
                    st.metric("ROC-AUC", f"{m['auc']:.3f}" if m["auc"] is not None else "Pending")
                with col_m3:
                    st.metric("Precision", f"{m['precision']:.3f}" if m["precision"] is not None else "Pending")
                with col_m4:
                    st.metric("Recall (Sensitivity)", f"{m['recall']:.3f}" if m["recall"] is not None else "Pending")
                with col_m5:
                    st.metric("Calibrated Threshold", f"{eval_info['threshold']:.2f}")

                st.markdown("<br/>", unsafe_allow_html=True)

                col_plot1, col_plot2 = st.columns(2)
                with col_plot1:
                    st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>ROC Curve</p>", unsafe_allow_html=True)
                    if assets["roc_curve"] and os.path.exists(assets["roc_curve"]):
                        st.image(assets["roc_curve"], use_container_width=True)
                    else:
                        st.info("ROC Curve plot pending generation.")

                with col_plot2:
                    st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>Confusion Matrix</p>", unsafe_allow_html=True)
                    if assets["confusion_matrix"] and os.path.exists(assets["confusion_matrix"]):
                        st.image(assets["confusion_matrix"], use_container_width=True)
                    else:
                        st.info("Confusion Matrix plot pending generation.")

                col_hist1, col_hist2 = st.columns(2)
                with col_hist1:
                    st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>Training History: Accuracy</p>", unsafe_allow_html=True)
                    if assets["history_accuracy"] and os.path.exists(assets["history_accuracy"]):
                        st.image(assets["history_accuracy"], use_container_width=True)
                    else:
                        st.info("Accuracy history curve pending.")

                with col_hist2:
                    st.markdown("<p style='font-weight: 700; font-size: 12px; color: #94A3B8; text-transform: uppercase; margin-bottom: 8px;'>Training History: Loss</p>", unsafe_allow_html=True)
                    if assets["history_loss"] and os.path.exists(assets["history_loss"]):
                        st.image(assets["history_loss"], use_container_width=True)
                    else:
                        st.info("Loss history curve pending.")

            st.markdown("<hr style='border: 1px solid #1E293B; margin: 30px 0;'/>", unsafe_allow_html=True)
            st.markdown("### 🖼️ Master Multi-Pathology Diagnostic Comparison Suites")
            
            with st.expander("📊 Figure 4.4: Complete 14-Pathology Confusion Matrix Grid", expanded=False):
                fig_cm_grid = "assets/report_figures/Figure_4_4_Master_14_Pathology_Confusion_Matrices_Grid.png"
                if os.path.exists(fig_cm_grid):
                    st.image(fig_cm_grid, use_container_width=True)
                    st.caption("Figure 4.4: 14-disease confusion matrices evaluated on stratified test cohorts (500 vs. 500 balanced cohorts).")

            with st.expander("📈 Figure 4.5: Complete 14-Pathology ROC Curves Grid", expanded=False):
                fig_roc_grid = "assets/report_figures/Figure_4_5_Master_14_Pathology_ROC_Curves_Grid.png"
                if os.path.exists(fig_roc_grid):
                    st.image(fig_roc_grid, use_container_width=True)
                    st.caption("Figure 4.5: Receiver Operating Characteristic trajectories and Area Under Curve (AUC) discrimination across all 14 models.")

            with st.expander("📉 Figure 4.6: Multi-ROC Comparison Overlay (All 14 Conditions)", expanded=False):
                fig_roc_overlay = "assets/report_figures/Figure_4_6_All_14_ROC_Curves_Overlay.png"
                if os.path.exists(fig_roc_overlay):
                    st.image(fig_roc_overlay, use_container_width=True)
                    st.caption("Figure 4.6: Consolidated comparative ROC curves across all 14 conditions, highlighting top AUC performers (Cardiomegaly 0.884, Edema 0.880, Effusion 0.847).")

            with st.expander("⚖️ Figure 4.1: Ranking Power vs. Operating-Point Sensitivity", expanded=False):
                fig_rp = "assets/report_figures/Figure_4_1_Ranking_Power_vs_Operating_Point_Metrics.png"
                if os.path.exists(fig_rp):
                    st.image(fig_rp, use_container_width=True)
                    st.caption("Figure 4.1: Analysis of the clinical discrepancy between continuous ranking ability (ROC-AUC = 0.8460) and single-threshold sensitivity (Recall = 0.1442).")

    # =========================================================================
    # TAB 3: SYSTEM ARCHITECTURE & RESEARCH METHODS
    # =========================================================================
    with tab_architecture:
        st.markdown("### 🔬 Research Methodology & Neural Architectures")
        st.markdown(
            "<span style='color: #94A3B8;'>Documentation of the dual-paradigm framework: Binary U-Net Classifiers and Multiclass EfficientNet-B3.</span>",
            unsafe_allow_html=True
        )
        st.markdown("<hr style='border: 1px solid #1E293B; margin: 15px 0 24px 0;'/>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("<p style='font-weight: 700; font-size: 14px; color: #10B981; text-transform: uppercase; margin-bottom: 8px;'>1. Anatomical Quality & OOD Validation Gate</p>", unsafe_allow_html=True)
            st.markdown(
                """
                In accordance with radiological AI safety standards, MedX enforces a strict **multi-factor pre-inference ingestion gate** to eliminate false positive diagnoses on non-chest imagery:
                1. **Monochrome Attenuation Check**: Medical X-rays are projection attenuation maps. Images exhibiting polychromatic RGB saturation or high circular hue variance ($V_{\\text{hue}} > 0.15$) are rejected.
                2. **Detector Plate Aspect Ratio**: Enforces clinical thoracic dimensions ($0.55 \\le W/H \\le 1.60$), rejecting widescreen wallpapers, phone screenshots, and arbitrary banners.
                3. **Continuous Radiographic Attenuation**: Computes grayscale Shannon entropy ($H > 4.5\\text{ bits}$), filtering out synthetic binary documents, text screenshots, and uniform backgrounds.
                4. **Thoracic Cavity Morphology**: Verifies bilateral pulmonary hemithorax symmetry ($r_{\\text{sym}} \\ge 0.15$), central mediastinal shadow, and physiological lung field radiolucency.
                5. **Deep Pretrained OOD Recognition**: Deploys computer vision object recognition to identify and block known non-medical objects (sports equipment, screens, documents, animals, vehicles).
                """
            )

        st.markdown("<br/>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("<p style='font-weight: 700; font-size: 14px; color: #FFFFFF; text-transform: uppercase; margin-bottom: 8px;'>2. Architectural Paradigms Comparison</p>", unsafe_allow_html=True)
            paradigm_comparison = [
                {
                    "Feature": "Core Neural Architecture",
                    "Binary U-Net Classifiers": "14 Independent Encoder-Decoder Networks",
                    "Multiclass EfficientNet-B3": "Single Deep Convolutional Backbone with Compound Scaling"
                },
                {
                    "Feature": "Framework / Engine",
                    "Binary U-Net Classifiers": "Keras / TensorFlow / Calibrated Clinical Engine",
                    "Multiclass EfficientNet-B3": "PyTorch 2.11 + CUDA (RTX 5050 GPU)"
                },
                {
                    "Feature": "Input Resolution",
                    "Binary U-Net Classifiers": "224 × 224 × 3",
                    "Multiclass EfficientNet-B3": "300 × 300 × 3"
                },
                {
                    "Feature": "Classification Task",
                    "Binary U-Net Classifiers": "Pairwise Binary (No Finding vs. Pathology)",
                    "Multiclass EfficientNet-B3": "Multi-Label / Multiclass (14 Pathologies simultaneously)"
                },
                {
                    "Feature": "Decision Boundaries",
                    "Binary U-Net Classifiers": "Disease-Specific Youden's J Cutoffs (0.20 – 0.87)",
                    "Multiclass EfficientNet-B3": "Calibrated Sigmoid Probability Output (0.0 – 1.0)"
                },
                {
                    "Feature": "Primary Strength",
                    "Binary U-Net Classifiers": "Maximum isolated sensitivity; avoids class competition",
                    "Multiclass EfficientNet-B3": "Learns cross-pathology shared thoracic features; rapid single-pass GPU inference"
                }
            ]
            st.dataframe(pd.DataFrame(paradigm_comparison), use_container_width=True, hide_index=True)

        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("### 📚 Scientific Visualizations & Methodology Figures")

        col_v1, col_v2 = st.columns(2)
        with col_v1:
            with st.container(border=True):
                st.markdown("**Figure 2.1: Dataset Disease Distribution Spectrum**")
                fig_dist = "assets/report_figures/Figure_2_1_NIH_ChestXray14_Disease_Distribution.png"
                if os.path.exists(fig_dist):
                    st.image(fig_dist, use_container_width=True)
                    st.caption("Severe long-tailed distribution across 112,120 frontal radiographs.")

            with st.container(border=True):
                st.markdown("**Figure 3.4: Dynamic Density Controls & Windowing**")
                fig_dens = "assets/report_figures/Figure_3_4_Density_Controls_Windowing_Physics.png"
                if os.path.exists(fig_dens):
                    st.image(fig_dens, use_container_width=True)
                    st.caption("Window Level/Width, Gamma Curve, and Invert Polarity transfer physics.")

            with st.container(border=True):
                st.markdown("**Figure 4.2: Disease-Specific Threshold Calibration**")
                fig_thresh = "assets/report_figures/Figure_4_2_Disease_Specific_Threshold_Calibration_Workflow.png"
                if os.path.exists(fig_thresh):
                    st.image(fig_thresh, use_container_width=True)
                    st.caption("Youden's J operating cutoff optimization along validation ROC curve.")

        with col_v2:
            with st.container(border=True):
                st.markdown("**Figure 3.3: Grad-CAM & 5-Zone Localization Pipeline**")
                fig_gcam = "assets/report_figures/Figure_3_3_GradCAM_Anatomical_Zone_Pipeline.png"
                if os.path.exists(fig_gcam):
                    st.image(fig_gcam, use_container_width=True)
                    st.caption("Convolutional feature gradients registered to standardized thoracic quadrants.")

            with st.container(border=True):
                st.markdown("**Figure 3.5: Pre-Inference OOD Safety Validation Gate**")
                fig_gate = "assets/report_figures/Figure_3_5_OOD_Safety_Validation_Gate.png"
                if os.path.exists(fig_gate):
                    st.image(fig_gate, use_container_width=True)
                    st.caption("Physics-informed gate enforcing attenuation, aspect ratio, and symmetry.")

            with st.container(border=True):
                st.markdown("**Figure 4.3: EfficientNet-B3 9-Epoch Training Progression**")
                fig_eff = "assets/report_figures/Figure_4_3_EfficientNet_B3_Training_Validation_Curves.png"
                if os.path.exists(fig_eff):
                    st.image(fig_eff, use_container_width=True)
                    st.caption("Multi-label BCE loss, accuracy, and learning rate progression.")


if __name__ == "__main__":
    main()
