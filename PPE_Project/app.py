import streamlit as st
import torch
import os
from PIL import Image

from backend.detector import load_model, detect, draw_detections
from backend.logic import evaluate_image



st.set_page_config(page_title="PPE Compliance System", layout="centered")


st.markdown("""
    <style>
        .main {
            background-color: #f4f4f4;
        }
        .header {
            background-color: #f9b000;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
            color: black;
            font-size: 28px;
            font-weight: bold;
        }
        .status-box {
            padding: 20px;
            border-radius: 10px;
            font-size: 22px;
            font-weight: bold;
            text-align: center;
        }
        .eligible {
            background-color: #28a745;
            color: white;
        }
        .not-eligible {
            background-color: #dc3545;
            color: white;
        }
    </style>
""", unsafe_allow_html=True)


# Header
st.markdown('<div class="header">🏗️ Construction Site PPE Compliance Checker</div>', unsafe_allow_html=True)

st.write("Upload an image to verify whether the worker is eligible to enter the premises.")


# Load Model
@st.cache_resource
def load_ppe_model():
    device = torch.device("cpu")
    model_path = "checkpoints/ppe_detector_final.pth"
    model = load_model(model_path, device)
    return model, device


model, device = load_ppe_model()


# Upload Section
uploaded_file = st.file_uploader(" Upload Worker Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    temp_path = "temp_uploaded.jpg"
    image.save(temp_path)

    # Detection
    image, detections = detect(temp_path, model, device, score_thresh=0.6)
    evaluation = evaluate_image(detections)
    output_img = draw_detections(image, detections)

    st.image(output_img, caption="Detection Result", use_column_width=True)

    st.markdown("---")

    # Status 
    if evaluation["Eligible"] == "YES":
        st.markdown(
            '<div class="status-box eligible"> ACCESS GRANTED<br>All Required PPE Worn</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="status-box not-eligible"> ACCESS DENIED<br>{evaluation["Reason"]}</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Details Section
    st.subheader("🔍 Detection Details")
    st.write(f"Persons Detected: {evaluation['Persons Detected']}")
    st.write(f"Helmet Confidence: {evaluation['Helmet Confidence']}")
    st.write(f"No Helmet Confidence: {evaluation['No Helmet Confidence']}")
    st.write(f"Vest Confidence: {evaluation['Vest Confidence']}")
    st.write(f"No Vest Confidence: {evaluation['No Vest Confidence']}")