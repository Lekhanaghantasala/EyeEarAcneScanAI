import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

st.set_page_config(page_title="EyeEarAcneScanAI", page_icon="👁️")
st.title("EyeEarAcneScanAI")
st.write("Eye / Ear / Acne photo upload chesi result chudu.")
st.warning("Idhi student project matrame, doctor diagnosis kaadhu.")

@st.cache_resource
def load_model(TYPE):
    classes = json.load(open(f"model/{TYPE}_classes.json"))
    base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    model = models.Sequential([
        layers.Input((224, 224, 3)), base,
        layers.GlobalAveragePooling2D(), layers.Dropout(0.3),
        layers.Dense(len(classes), activation="softmax")
    ])
    model.load_weights(f"model/{TYPE}_model.keras")
    return model, classes

TYPE = st.radio("Edhi check cheyali?", ["eye", "ear", "acne"], horizontal=True)
uploaded = st.file_uploader("Photo upload chey", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Nee Photo", use_container_width=True)
    if st.button("Check Chey"):
        with st.spinner("Model chusthundhi..."):
            model, classes = load_model(TYPE)
            arr = np.array(img.resize((224, 224)), dtype=np.float32)
            arr = np.expand_dims(arr, axis=0)
            pred = model.predict(arr)[0]
        st.subheader("Result")
        for i in np.argsort(pred)[::-1]:
            st.write(f"**{classes[i]}** - {pred[i]*100:.2f}%")
            st.progress(float(pred[i]))
