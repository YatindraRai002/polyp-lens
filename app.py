import io
import numpy as np
import streamlit as st
import torch
import segmentation_models_pytorch as smp
from PIL import Image

st.set_page_config(
    page_title="Polyp Segmentation",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "best_unet_resnet34.pth"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@st.cache_resource
def load_model():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    ).to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    model.eval()
    return model


def preprocess(pil_img, size=256):
    img = pil_img.convert("RGB").resize((size, size))
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def predict(model, tensor, thr=0.5):
    logits = model(tensor.to(DEVICE))
    probs = torch.sigmoid(logits).cpu().squeeze().numpy()
    return probs, (probs > thr).astype(np.uint8)


def denorm(tensor):
    arr = tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    arr = arr * STD + MEAN
    return np.clip(arr, 0, 1)


def make_overlay(img_np, mask, alpha=0.45):
    out = img_np.copy()
    # Teal/green highlight so it stands out against red colon tissue
    color = np.array([0.0, 0.90, 0.65], dtype=np.float32)
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * color
    return out


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif;
    }

    #MainMenu, header, footer, [data-testid="stToolbar"] {
        visibility: hidden;
        height: 0;
    }

    .stApp {
        background: #f1f5f9;
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    /* Top header — clean white card with teal accent line */
    .hero {
        background: #ffffff;
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.4rem;
        border: 1px solid #e2e8f0;
        border-left: 6px solid #0d9488;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06);
    }
    .hero h1 {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.25rem 0;
    }
    .hero p {
        margin: 0;
        font-size: 0.95rem;
        color: #64748b;
    }

    /* Upload dropzone */
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border-radius: 14px;
        padding: 0.5rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }
    [data-testid="stFileUploader"] section {
        background: #f8fafc !important;
        border: 1.5px dashed #94a3b8 !important;
        border-radius: 10px !important;
        padding: 0.9rem !important;
    }
    [data-testid="stFileUploader"] button {
        background: #0d9488 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.4rem 1rem !important;
    }
    [data-testid="stFileUploader"] button:hover {
        background: #0f766e !important;
    }

    /* Slider styling */
    .stSlider label p {
        color: #334155 !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    .stSlider [data-baseweb="slider"] div[role="slider"] {
        background: #0d9488 !important;
    }

    /* Result cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-radius: 14px !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06);
        padding: 0.9rem;
    }

    .panel-label {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #0d9488;
        text-align: center;
        margin-bottom: 0.45rem;
    }

    .metric-bar {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 6px solid #0d9488;
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        text-align: center;
        font-weight: 600;
        font-size: 0.98rem;
        color: #0f172a;
        margin-top: 1rem;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06);
    }

    .stImage img {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>Polyp Segmentation</h1>
        <p>Upload a colonoscopy image to highlight the polyp region.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = load_model()

ctrl1, ctrl2 = st.columns([3, 2])
with ctrl1:
    uploaded = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
with ctrl2:
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    thr = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05)

if uploaded is not None:
    pil = Image.open(io.BytesIO(uploaded.getvalue()))
    tensor = preprocess(pil)
    probs, mask = predict(model, tensor, thr)
    img_np = denorm(tensor)
    ov = make_overlay(img_np, mask)
    area = 100.0 * mask.mean()

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("<div class='panel-label'>Input</div>", unsafe_allow_html=True)
            st.image(pil.convert("RGB"), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.markdown("<div class='panel-label'>Probability Map</div>", unsafe_allow_html=True)
            st.image(probs, clamp=True, use_container_width=True)
    with c3:
        with st.container(border=True):
            st.markdown("<div class='panel-label'>Polyp Overlay</div>", unsafe_allow_html=True)
            st.image(ov, use_container_width=True)

    st.markdown(
        f"<div class='metric-bar'>Detected polyp area: {area:.1f}% of image</div>",
        unsafe_allow_html=True,
    )
else:
    st.info("Choose a colonoscopy JPG or PNG above to run segmentation.")