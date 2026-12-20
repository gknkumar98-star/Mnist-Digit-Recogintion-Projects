import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.title("Digit Predictor")
model = load_model("model.keras")

file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])
if file:
    img = Image.open(file).convert("L").resize((28, 28))
    arr = np.array(img, dtype="float32")
    if arr.mean() > 127:  # make background black like MNIST
        arr = 255 - arr
    st.image(img, width=150)
    pred = model.predict((arr / 255.0).reshape(1, 28, 28, 1))
    st.subheader(f"Predicted Digit: {np.argmax(pred)}")
