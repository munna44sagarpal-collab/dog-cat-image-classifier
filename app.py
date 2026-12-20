import os
import pickle

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# ----------------------------------------------------------------------
# Config (must match the notebook)
# ----------------------------------------------------------------------
MODEL_PKL = "model.pkl"      # your pickled Keras model
MODEL_KERAS = "model.keras"  # optional fallback (see convert_model.py)
IMG_SIZE = (256, 256)        # image_size used in image_dataset_from_directory
CLASS_NAMES = ["Cat", "Dog"]  # alphabetical folder order: cats=0, dogs=1
THRESHOLD = 0.5              # sigmoid output: < 0.5 -> Cat, >= 0.5 -> Dog

st.set_page_config(page_title="Cat vs Dog Classifier", page_icon="🐾", layout="centered")


# ----------------------------------------------------------------------
# Model loading (cached so it only loads once per server session)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if os.path.exists(MODEL_KERAS):
        import tensorflow as tf
        return tf.keras.models.load_model(MODEL_KERAS)
    if os.path.exists(MODEL_PKL):
        with open(MODEL_PKL, "rb") as f:
            return pickle.load(f)
    raise FileNotFoundError(
        f"Could not find '{MODEL_KERAS}' or '{MODEL_PKL}' next to app.py."
    )


def preprocess(image: Image.Image) -> np.ndarray:
    """Same pipeline as training: RGB -> resize 256x256 -> scale to [0, 1]."""
    image = ImageOps.exif_transpose(image)  # fix phone-photo rotation
    image = image.convert("RGB")            # drop alpha / handle grayscale
    image = image.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(image, dtype="float32") / 255.0
    return np.expand_dims(arr, axis=0)      # (1, 256, 256, 3)


def predict(model, image: Image.Image):
    x = preprocess(image)
    p_dog = float(np.squeeze(model.predict(x, verbose=0)))
    label = CLASS_NAMES[int(p_dog >= THRESHOLD)]
    confidence = p_dog if p_dog >= THRESHOLD else 1.0 - p_dog
    return label, confidence, p_dog


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("🐾 Cat vs Dog Classifier")
st.write("Upload a photo (or use your camera) and the CNN will tell you whether it's a cat or a dog.")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model failed to load: {e}")
    st.info("Check that model.pkl is in the same folder as app.py and that your "
            "TensorFlow/Keras versions match the ones used for training (see README).")
    st.stop()

tab_upload, tab_camera = st.tabs(["📁 Upload", "📷 Camera"])
with tab_upload:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    captured = st.camera_input("Take a picture")

source = uploaded or captured

if source is not None:
    img = Image.open(source)
    st.image(img, caption="Your image", use_container_width=True)

    with st.spinner("Classifying..."):
        label, confidence, p_dog = predict(model, img)

    emoji = "🐱" if label == "Cat" else "🐶"
    st.subheader(f"{emoji} It's a {label.upper()}!")
    st.progress(min(max(confidence, 0.0), 1.0), text=f"Confidence: {confidence:.1%}")

    with st.expander("Details"):
        st.write(f"Raw sigmoid output (P[dog]): `{p_dog:.4f}`")
        st.write(f"Decision threshold: `{THRESHOLD}`")
else:
    st.caption("Waiting for an image...")

with st.sidebar:
    st.header("About")
    st.write("Binary image classifier built with a 3-block CNN "
             "(Conv2D + BatchNorm + MaxPool) in TensorFlow/Keras.")
    st.write(f"Input size: {IMG_SIZE[0]}×{IMG_SIZE[1]} RGB")
