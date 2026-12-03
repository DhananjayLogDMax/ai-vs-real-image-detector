
import sys
import io
import hashlib
from pathlib import Path

import streamlit as st
import torch

from PIL import Image, ImageOps

PROJECT_DIR = str(Path(__file__).resolve().parent)
sys.path.insert(0, PROJECT_DIR)

from model import load_model
from inference import predict_image
from gradcam import GradCAM
from visualization import create_heatmap, create_overlay


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="AI vs Real Image",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main application layout */
.stApp {
    background-color: #101318;
    color: #E8EAF0;
}

/* Remove Streamlit top header and toolbar */
header[data-testid="stHeader"] {
    display: none !important;
    height: 0 !important;
    visibility: hidden !important;
}

div[data-testid="stToolbar"] {
    display: none !important;
}

/* Reduce top blank space while keeping the app title visible */
div[data-testid="stAppViewBlockContainer"] {
    padding-top: 0 !important;
}

.block-container {
    max-width: 1150px !important;
    padding-top: 0.75rem !important;
    padding-bottom: 0.5rem !important;
}

/* Application title */
#app-header {
    display: block !important;
    width: 100% !important;
    text-align: center !important;
    margin: 0 auto 12px auto !important;
    padding: 0 !important;
}

#app-header h1.app-title {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    color: #F5F6FA !important;
    font-size: 27px !important;
    line-height: 1.3 !important;
    font-weight: 800 !important;
    text-align: center !important;
    margin: 0 0 5px 0 !important;
    padding: 0 !important;
}

.app-subtitle {
    text-align: center;
    color: #929BAA;
    font-size: 10px;
    letter-spacing: 1.2px;
    margin-bottom: 8px;
}

/* Hide sidebar and unnecessary elements */
[data-testid="stSidebar"] {
    display: none !important;
}

#MainMenu,
footer {
    visibility: hidden !important;
}

/* Section headings */
.section-heading {
    font-size: 18px;
    font-weight: 700;
    color: #F1F3F8;
    margin-top: 2px;
    margin-bottom: 8px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: #191F29;
    border: 1px dashed #465267;
    border-radius: 10px;
    padding: 5px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1A202B;
    border: 1px solid #30394A;
    border-radius: 9px;
    padding: 9px;
}

[data-testid="stMetricLabel"] {
    font-size: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 20px;
}

/* Buttons */
.stButton > button {
    border-radius: 8px;
    min-height: 40px;
    font-weight: 600;
}

.stDownloadButton > button {
    border-radius: 8px;
    min-height: 38px;
}

/* Dividers */
hr {
    margin-top: 10px !important;
    margin-bottom: 10px !important;
    border-color: #303744;
}

/* Disclaimer */
.disclaimer {
    color: #8993A3;
    text-align: center;
    font-size: 10px;
    margin-top: 8px;
}

/* Reduce vertical gaps */
div[data-testid="stVerticalBlock"] {
    gap: 0.55rem;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div id="app-header">'
    '<h1 class="app-title">AI vs Real Image</h1>'
    '<div class="app-subtitle">IMAGE DETECTION | EXPLAINABLE AI</div>'
    '</div>',
    unsafe_allow_html=True
)


# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def get_model():
    return load_model()


try:

    with st.spinner("Loading EfficientNet-B0..."):
        model, checkpoint, device = get_model()

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()


# ==================================================
# MODEL INFORMATION
# ==================================================

with st.expander("Model Information"):

    c1, c2, c3 = st.columns(3)

    with c1:
        st.write("**Architecture**")
        st.caption("EfficientNet-B0")

    with c2:
        st.write("**Device**")
        st.caption(str(device))

    with c3:
        st.write("**Threshold**")
        st.caption(f"{checkpoint['threshold']:.2f}")


# ==================================================
# IMAGE DISPLAY HELPER
# ==================================================

def make_display_card(image, size=(320, 170)):

    """
    Creates a fixed-size image canvas.

    Preserves original aspect ratio.
    Does not stretch or crop portrait images.
    """

    image = image.convert("RGB")

    fitted = ImageOps.contain(
        image,
        size,
        method=Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        size,
        "#191F29"
    )

    x = (size[0] - fitted.width) // 2
    y = (size[1] - fitted.height) // 2

    canvas.paste(fitted, (x, y))

    return canvas


# ==================================================
# UPLOAD + RESULTS LAYOUT
# ==================================================

upload_col, result_col = st.columns(
    [1, 1.15],
    gap="large"
)

uploaded_file = None
original_image = None
file_hash = None


# ==================================================
# IMAGE UPLOAD
# ==================================================

with upload_col:

    st.markdown(
        '<div class="section-heading">Upload Image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
        key="image_upload"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        file_hash = hashlib.md5(
            image_bytes
        ).hexdigest()

        try:

            original_image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

            # Compact preview
            preview = make_display_card(
                original_image,
                size=(320, 170)
            )

            st.image(
                preview,
                caption="Uploaded Image",
                width="stretch"
            )

        except Exception:

            st.error("Unable to read this image.")
            st.stop()

    else:

        st.info("Upload an image to begin analysis.")

    analyze = st.button(
        "Analyze Image",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None
    )


# ==================================================
# CLEAR PREVIOUS RESULTS
# ==================================================

if (
    file_hash is not None
    and st.session_state.get("analysis_file") != file_hash
):

    st.session_state.pop("analysis", None)
    st.session_state.pop("analysis_file", None)


# ==================================================
# PREDICTION + GRAD-CAM
# ==================================================

if analyze and uploaded_file is not None:

    try:

        with st.spinner("Analyzing image..."):

            results, input_tensor, original_image = predict_image(
                model,
                original_image,
                checkpoint,
                device
            )

        # Original class mapping preserved
        target_class = (
            1 if results["prediction"] == "real" else 0
        )

        with st.spinner("Generating Grad-CAM..."):

            cam = GradCAM(
                model,
                model.features[-1]
            )

            try:

                heatmap_array = cam.generate(
                    input_tensor.to(device),
                    target_class
                )

            finally:

                cam.remove_hooks()

            heatmap_image = create_heatmap(
                heatmap_array,
                original_image
            )

            overlay_image = create_overlay(
                original_image,
                heatmap_image,
                alpha=0.40
            )

        # Save results in session state
        st.session_state["analysis"] = {

            "results": results,

            "original": original_image,

            "heatmap": heatmap_image,

            "overlay": overlay_image

        }

        st.session_state["analysis_file"] = file_hash

    except Exception as error:

        st.error(f"Analysis failed: {error}")
        st.stop()


# ==================================================
# DETECTION RESULTS
# ==================================================

with result_col:

    st.markdown(
        '<div class="section-heading">Detection Results</div>',
        unsafe_allow_html=True
    )

    if "analysis" in st.session_state:

        data = st.session_state["analysis"]

        results = data["results"]

        prediction = results["prediction"].upper()

        # Prediction status
        if prediction == "REAL":

            st.success("REAL PHOTOGRAPH")

        else:

            st.warning("AI-GENERATED IMAGE")

        # Metrics
        c1, c2, c3 = st.columns(3, gap="small")

        c1.metric(
            "Confidence",
            f"{results['confidence']:.2f}%"
        )

        c2.metric(
            "AI Probability",
            f"{results['ai_probability']:.2f}%"
        )

        c3.metric(
            "Real Probability",
            f"{results['real_probability']:.2f}%"
        )

        # Probability breakdown
        with st.expander("View Probability Breakdown"):

            st.write("AI-generated")

            st.progress(
                min(
                    1.0,
                    results["ai_probability"] / 100
                )
            )

            st.write("Real")

            st.progress(
                min(
                    1.0,
                    results["real_probability"] / 100
                )
            )

    else:

        st.info(
            "Upload an image and click Analyze Image "
            "to see detection results here."
        )


# ==================================================
# GRAD-CAM VISUALIZATION
# ==================================================

if "analysis" in st.session_state:

    data = st.session_state["analysis"]

    st.divider()

    st.markdown(
        '<div class="section-heading">'
        'Explainable AI — Grad-CAM'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Highlighted regions indicate image features "
        "that contributed to the selected class score."
    )

    # Fixed-size visualization cards
    original_card = make_display_card(
        data["original"]
    )

    heatmap_card = make_display_card(
        data["heatmap"]
    )

    overlay_card = make_display_card(
        data["overlay"]
    )

    # Three equal columns
    c1, c2, c3 = st.columns(
        3,
        gap="small"
    )

    with c1:

        st.image(
            original_card,
            caption="Original Image",
            width="stretch"
        )

    with c2:

        st.image(
            heatmap_card,
            caption="Grad-CAM Heatmap",
            width="stretch"
        )

    with c3:

        st.image(
            overlay_card,
            caption="Grad-CAM Overlay",
            width="stretch"
        )


    # ==================================================
    # DOWNLOAD VISUALIZATIONS
    # ==================================================

    heatmap_buffer = io.BytesIO()
    overlay_buffer = io.BytesIO()

    data["heatmap"].save(
        heatmap_buffer,
        format="PNG"
    )

    data["overlay"].save(
        overlay_buffer,
        format="PNG"
    )

    d1, d2 = st.columns(2)

    with d1:

        st.download_button(
            "Download Heatmap",
            data=heatmap_buffer.getvalue(),
            file_name="gradcam_heatmap.png",
            mime="image/png",
            use_container_width=True
        )

    with d2:

        st.download_button(
            "Download Overlay",
            data=overlay_buffer.getvalue(),
            file_name="gradcam_overlay.png",
            mime="image/png",
            use_container_width=True
        )

    # Disclaimer
    st.markdown(
        '<div class="disclaimer">'
        'Research and educational purposes only. '
        'Predictions are estimates, not proof of authenticity.'
        '</div>',
        unsafe_allow_html=True
    )
