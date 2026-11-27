import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------
# Project path
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

from models.unet import UNet


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Heart Imaging DL POC",
    page_icon="🫀",
    layout="wide"
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
IMAGE_SIZE = 128
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------------------------------------------------
# Load trained model
# ---------------------------------------------------------
@st.cache_resource
def load_model():

    model = UNet().to(DEVICE)

    model_path = (
        PROJECT_ROOT
        / "models"
        / "unet_camus.pth"
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE
        )
    )

    model.eval()

    return model


model = load_model()


# ---------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------
def extract_features(mask):

    mask = mask.astype(np.uint8)

    height, width = mask.shape

    segmented_area = np.sum(mask)

    relative_area = (
        segmented_area
        / (height * width)
    )

    ys, xs = np.where(mask > 0)

    if len(xs) == 0:

        return {
            "Segmented Area": 0,
            "Relative Area": 0.0,
            "Bounding Width": 0,
            "Bounding Height": 0,
            "Aspect Ratio": 0.0
        }

    min_x = xs.min()
    max_x = xs.max()

    min_y = ys.min()
    max_y = ys.max()

    bounding_width = (
        max_x - min_x + 1
    )

    bounding_height = (
        max_y - min_y + 1
    )

    aspect_ratio = (
        bounding_width
        / bounding_height
    )

    return {
        "Segmented Area": int(segmented_area),
        "Relative Area": float(relative_area),
        "Bounding Width": int(bounding_width),
        "Bounding Height": int(bounding_height),
        "Aspect Ratio": float(aspect_ratio)
    }


# ---------------------------------------------------------
# Page title
# ---------------------------------------------------------
st.title("🫀 Heart Imaging Deep Learning POC")

st.write(
    "Upload an echocardiogram image to generate "
    "a cardiac segmentation and image-derived features."
)

st.divider()


# ---------------------------------------------------------
# Upload image
# ---------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Echocardiogram Image",
    type=["png", "jpg", "jpeg"]
)


# ---------------------------------------------------------
# Process uploaded image
# ---------------------------------------------------------
if uploaded_file is not None:

    # Load image
    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Input Image")

    st.image(
        image,
        caption="Uploaded Echocardiogram",
        width=500
    )


    # -----------------------------------------------------
    # Preprocess
    # -----------------------------------------------------
    transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        transforms.ToTensor()
    ])

    input_tensor = transform(image)

    input_tensor = (
        input_tensor
        .unsqueeze(0)
        .to(DEVICE)
    )


    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------
    with st.spinner(
        "Running U-Net inference..."
    ):

        with torch.no_grad():

            output = model(
                input_tensor
            )

            probability = torch.sigmoid(
                output
            )

            predicted_mask = (
                probability >= THRESHOLD
            ).float()


    # -----------------------------------------------------
    # Convert mask
    # -----------------------------------------------------
    predicted_mask = (
        predicted_mask
        .squeeze()
        .cpu()
        .numpy()
    )


    # -----------------------------------------------------
    # Extract features
    # -----------------------------------------------------
    features = extract_features(
        predicted_mask
    )


    # -----------------------------------------------------
    # Display segmentation
    # -----------------------------------------------------
    st.divider()

    st.subheader(
        "Predicted Cardiac Segmentation"
    )

    st.image(
        predicted_mask,
        caption="U-Net Predicted Segmentation",
        width=500
    )


    # -----------------------------------------------------
    # Display features
    # -----------------------------------------------------
    st.divider()

    st.subheader(
        "Image-Derived Features"
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Segmented Area",
        features["Segmented Area"]
    )

    col2.metric(
        "Relative Area",
        f"{features['Relative Area']:.4f}"
    )

    col3.metric(
        "Bounding Width",
        features["Bounding Width"]
    )

    col4.metric(
        "Bounding Height",
        features["Bounding Height"]
    )

    col5.metric(
        "Aspect Ratio",
        f"{features['Aspect Ratio']:.4f}"
    )


    # -----------------------------------------------------
    # Download features
    # -----------------------------------------------------
    st.divider()

    feature_text = (
        "Segmented Area,Relative Area,"
        "Bounding Width,Bounding Height,Aspect Ratio\n"
        f"{features['Segmented Area']},"
        f"{features['Relative Area']:.4f},"
        f"{features['Bounding Width']},"
        f"{features['Bounding Height']},"
        f"{features['Aspect Ratio']:.4f}"
    )

    st.download_button(
        label="Download Image Features",
        data=feature_text,
        file_name="image_features.csv",
        mime="text/csv"
    )


else:

    st.info(
        "Upload an echocardiogram image to begin."
    )


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.divider()

st.caption(
    "Deep Learning Image POC — U-Net segmentation. "
    "This is a research/academic prototype and not a "
    "clinical diagnostic system."
)