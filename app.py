"""
Streamlit Clinical Demo
=======================
Upload an ovarian ultrasound scan and / or enter clinical parameters to
receive a PCOS risk score, Grad-CAM heatmap, and SHAP feature explanation.

Run:
    streamlit run app.py
"""

import json
import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from dataset import TABULAR_FEATURE_NAMES, preprocess_ultrasound  # noqa: E402
from explainability import GradCAM  # noqa: E402
from models import MultimodalPCOSNet  # noqa: E402

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="PCOS Multimodal Detection", layout="wide")
st.title("🩺 Multimodal PCOS / PCOD Detection")
st.markdown(
    "Upload an ovarian ultrasound scan **and / or** enter clinical "
    "parameters for AI-assisted screening."
)

# ---------------------------------------------------------------------------
# Sidebar – clinical feature inputs
# ---------------------------------------------------------------------------
st.sidebar.header("Clinical Parameters")

_DEFAULTS = {
    "Age": 28.0, "Weight_Kg": 65.0, "Height_Cm": 160.0, "BMI": 25.4,
    "Cycle_Length_days": 28.0, "FSH_mIU_mL": 6.5, "LH_mIU_mL": 8.0,
    "AMH_ng_mL": 4.5, "TSH_mIU_L": 2.5, "Hb_g_dl": 12.5,
    "BP_Systolic_mmHg": 120.0, "BP_Diastolic_mmHg": 80.0,
    "Follicle_No_L": 5.0, "Follicle_No_R": 5.0,
}

clinical: dict = {}
for feat in TABULAR_FEATURE_NAMES:
    clinical[feat] = st.sidebar.number_input(
        feat, value=_DEFAULTS.get(feat, 0.0), format="%.2f"
    )

# ---------------------------------------------------------------------------
# Main area – image upload
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)
pil_img = None
with col1:
    st.subheader("Ultrasound Image")
    uploaded = st.file_uploader(
        "Upload ovarian ultrasound", type=["png", "jpg", "jpeg"]
    )
    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        st.image(pil_img, caption="Uploaded Ultrasound", use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
CKPT = "outputs/checkpoints/multimodal_fold0.pt"
FEAT_PATH = "outputs/checkpoints/feature_names.json"
PREP_PATH = "outputs/checkpoints/tabular_preprocessor_fold0.pkl"

if os.path.exists(FEAT_PATH):
    with open(FEAT_PATH, "r") as _f:
        FEATURE_NAMES = json.load(_f)
else:
    FEATURE_NAMES = TABULAR_FEATURE_NAMES
N_FEATURES = len(FEATURE_NAMES)

if st.button("🔍 Predict PCOS Risk"):
    if not os.path.exists(CKPT):
        st.error(f"Model checkpoint not found at `{CKPT}`. Run training first.")
    else:
        device = torch.device("cpu")
        model = MultimodalPCOSNet(
            tabular_input_dim=N_FEATURES, pretrained=False
        ).to(device)
        model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
        model.eval()

        # Tabular tensor
        tab_raw = np.array(
            [[clinical.get(f, 0.0) for f in FEATURE_NAMES]], dtype=np.float32
        )
        if os.path.exists(PREP_PATH):
            with open(PREP_PATH, "rb") as _pf:
                prep = pickle.load(_pf)
            tab_np = prep.transform(pd.DataFrame(tab_raw, columns=FEATURE_NAMES))
        else:
            tab_np = tab_raw
        tab_t = torch.from_numpy(tab_np)

        # Image tensor
        if pil_img is not None:
            img_arr = np.array(pil_img)
            img_arr = preprocess_ultrasound(img_arr, (224, 224))
            img_arr = img_arr.astype(np.float32) / 255.0
            img_t = torch.from_numpy(np.transpose(img_arr, (2, 0, 1))).unsqueeze(0)
            mask = False
        else:
            img_t = torch.zeros(1, 3, 224, 224)
            mask = True

        with torch.no_grad():
            prob = torch.sigmoid(model(img_t, tab_t, mask_image=mask)).item()

        with col2:
            st.subheader("Results")
            colour = "🔴" if prob >= 0.5 else "🟢"
            st.metric("PCOS Risk Score", f"{prob:.1%}")
            st.markdown(
                f"### {colour} {'PCOS Positive' if prob >= 0.5 else 'PCOS Negative'}"
            )

            if pil_img is not None:
                target_layer = model.image_encoder.backbone.features[-1]
                gc = GradCAM(model, target_layer)
                heatmap = gc.generate(img_t, tab_t)

                fig, ax = plt.subplots(figsize=(5, 5))
                ax.imshow(np.array(pil_img.resize((224, 224))))
                ax.imshow(heatmap, cmap="jet", alpha=0.4)
                ax.set_title("Grad-CAM Overlay", fontsize=12)
                ax.axis("off")
                st.pyplot(fig)
            else:
                st.info(
                    "No ultrasound uploaded — prediction uses clinical features only."
                )

            # Live SHAP feature contribution plot
            st.subheader("SHAP Clinical Feature Contributions")

            def _shap_predict(x_np: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
                    img_batch = img_t.expand(x_t.size(0), -1, -1, -1)
                    logits = model(img_batch, x_t, mask_image=mask)
                    return torch.sigmoid(logits).cpu().numpy()

            bg = np.zeros((1, N_FEATURES), dtype=np.float32)
            explainer = shap.KernelExplainer(_shap_predict, bg)
            shap_vals = explainer.shap_values(tab_np, nsamples=60, silent=True)
            sv = np.asarray(shap_vals).reshape(-1)
            top_idx = np.argsort(np.abs(sv))[-10:]
            fig_shap, ax_shap = plt.subplots(figsize=(6, 4))
            colors = ["#d62728" if v > 0 else "#1f77b4" for v in sv[top_idx]]
            ax_shap.barh([FEATURE_NAMES[i] for i in top_idx], sv[top_idx], color=colors)
            ax_shap.axvline(0, color="black", linewidth=0.8)
            ax_shap.set_xlabel("SHAP Value (Impact on PCOS Risk)")
            ax_shap.set_title("Top 10 Clinical Feature Contributions")
            fig_shap.tight_layout()
            st.pyplot(fig_shap)

