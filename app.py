"""Lab 4 - U-Net segmentation demo. Keith Chatodza (56910)."""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                       # fallback when run where TensorFlow is installed
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

ROOT = Path(__file__).parent
SIZE = 128
TASKS = {
    "Pedestrians (Penn-Fudan)": "pedestrian",
    "Liver ultrasound": "liver",
}

st.set_page_config(page_title="U-Net Segmentation - Keith Chatodza", layout="wide")
st.markdown(
    "<style>html, body, p, li, label, h1, h2, h3, .stMarkdown "
    "{font-family: Georgia, serif !important;} p, li, label {font-size: 1.12rem !important;} "
    "[data-testid=stMetricValue], [data-testid=stMetricValue] p {font-size: 2rem !important;}</style>",
    unsafe_allow_html=True,
)


@st.cache_data
def predict(task, pixels):
    """Return the 128 x 128 foreground probability map for one RGB uint8 image."""
    small = Image.fromarray(pixels).resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(small, np.float32)[None] / 255.0
    net = Interpreter(model_path=str(ROOT / "models" / f"{task}.tflite"))
    net.allocate_tensors()
    net.set_tensor(net.get_input_details()[0]["index"], x)
    net.invoke()
    return net.get_tensor(net.get_output_details()[0]["index"])[0, ..., 0]


def overlay(pixels, mask):
    out = pixels.astype(np.float32).copy()
    out[mask] = 0.5 * out[mask] + 0.5 * np.array([255, 60, 40], np.float32)
    return out.astype(np.uint8)


def dice_iou(truth, pred, eps=1e-7):
    inter = np.sum(truth & pred)
    total, union = truth.sum() + pred.sum(), np.sum(truth | pred)
    return (2 * inter + eps) / (total + eps), (inter + eps) / (union + eps)


st.title("U-Net Binary Semantic Segmentation")
st.write("**Keith Chatodza** | Student ID **56910** | Lab 4")

task = TASKS[st.sidebar.radio("Model", list(TASKS))]
threshold = st.sidebar.slider("Prediction threshold", 0.05, 0.95, 0.50, 0.05)
source = st.sidebar.radio("Image source", ["Sample test images", "Upload my own"])

test_tab, results_tab = st.tabs(["Test an image", "Training and test results"])

with test_tab:
    image, truth = None, None
    if source == "Sample test images":
        samples = sorted((ROOT / "samples" / task).glob("*_image.png"))
        if samples:
            pick = st.selectbox("Sample (from the held-out test set)", samples,
                                format_func=lambda p: p.stem.replace("_image", ""))
            image = Image.open(pick).convert("RGB")
            mask_file = pick.with_name(pick.name.replace("_image", "_mask"))
            truth = np.asarray(Image.open(mask_file).convert("L")) > 127
        else:
            st.warning("No sample images found in the samples folder.")
    else:
        upload = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
        if upload:
            image = Image.open(upload).convert("RGB")
            image.thumbnail((1024, 1024))

    if image is not None:
        pixels = np.asarray(image)
        prob = predict(task, pixels)
        prob_full = np.asarray(Image.fromarray(prob).resize(image.size, Image.BILINEAR))
        pred = prob_full >= threshold

        panels = [("Input image", pixels)]
        if truth is not None:
            panels.append(("Ground truth", truth.astype(np.uint8) * 255))
        panels += [("Predicted mask", pred.astype(np.uint8) * 255),
                   ("Overlay", overlay(pixels, pred))]
        for col, (title, picture) in zip(st.columns(len(panels)), panels):
            col.subheader(title)
            col.image(picture, width="stretch")

        cols = st.columns(3)
        cols[0].metric("Predicted foreground", f"{pred.mean():.1%}")
        if truth is not None:
            d, i = dice_iou(truth, pred)
            cols[1].metric("Dice (this image)", f"{d:.3f}")
            cols[2].metric("IoU (this image)", f"{i:.3f}")
    if task == "liver":
        st.info("Coursework demo only. Not for medical use.")

with results_tab:
    metrics_file = ROOT / "results" / "metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text())[task]
        for col, key in zip(st.columns(3), ["Dice", "IoU", "Pixel accuracy"]):
            col.metric(f"Test {key}", f"{m[key]:.3f}")
        st.caption(f"Mean over {m['Test images']} test images at threshold 0.5.")
    for name, caption in [("curves", "Training and validation loss"),
                          ("predictions", "Test images: input, ground truth, prediction")]:
        picture = ROOT / "results" / f"{task}_{name}.png"
        if picture.exists():
            st.image(str(picture), caption=caption, width="stretch")

st.divider()
st.caption(
    "Data: Penn-Fudan Pedestrian Database (University of Pennsylvania); Annotated Ultrasound Liver "
    "Images, Xu et al. 2022, doi.org/10.5281/zenodo.7272660, CC BY 4.0 (resized, masks drawn from outlines)."
)
