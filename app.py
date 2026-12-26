import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

st.set_page_config(page_title="EyeEarAcneScanAI", page_icon="👁️", layout="centered")

st.markdown("""
<style>
.main { background-color: #f8f9fa; }
h1 { color: #0a3d62; text-align: center; font-size: 38px; }
</style>
""", unsafe_allow_html=True)

st.title("EyeEarAcneScanAI")
st.markdown("<p style='text-align:center; color:grey;'>Early Screening for Eye, Ear & Skin Conditions</p>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Upload a photo and get an early risk indication in seconds.</p>", unsafe_allow_html=True)
st.info("Disclaimer: This tool is for early screening and awareness only. It is not a medical diagnosis. Please consult a qualified doctor.")
GUIDANCE = {
    "eye": "Please consult an eye doctor. Do not rub your eyes.",
    "ear": "Please consult an ENT doctor. Do not put anything inside ear.",
    "acne": "Please consult a dermatologist. Do not pinch pimples, drink more water."
}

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

# PAGE 1 - HOME
if "page" not in st.session_state:
    st.session_state.page = "home"

if st.session_state.page == "home":
    st.subheader("What do you want to check?")
    c1, c2, c3 = st.columns(3)
    if c1.button("👁️ Check Eye", use_container_width=True):
        st.session_state.TYPE = "eye"; st.session_state.page = "upload"; st.rerun()
    if c2.button("👂 Check Ear", use_container_width=True):
        st.session_state.TYPE = "ear"; st.session_state.page = "upload"; st.rerun()
    if c3.button("😊 Check Acne", use_container_width=True):
        st.session_state.TYPE = "acne"; st.session_state.page = "upload"; st.rerun()

# PAGE 2 - UPLOAD
elif st.session_state.page == "upload":
    TYPE = st.session_state.TYPE
    st.subheader(f"Upload {TYPE.capitalize()} Photo")
    st.info("Please upload a clear close-up photo in good light. Blur photos will give wrong result.")
    if st.button("⬅️ Back to Home"):
        st.session_state.page = "home"; st.rerun()
    uploaded = st.file_uploader("Take photo or upload from gallery", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Your Photo", use_container_width=True)
        if st.button("✅ Predict", type="primary"):
            st.session_state.img = img
            st.session_state.page = "result"; st.rerun()

# PAGE 3 - RESULT
elif st.session_state.page == "result":
    TYPE = st.session_state.TYPE
    img = st.session_state.img
    st.subheader("Result")
    st.image(img, caption="Your Photo", width=250)
    with st.spinner("Checking..."):
        model, classes = load_model(TYPE)
        arr = np.array(img.resize((224, 224)), dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        pred = model.predict(arr)[0]
    idx = int(np.argmax(pred))
    conf = float(pred[idx]) * 100
    if conf >= 70:
        st.error(f"🔴 HIGH - {classes[idx]} - {conf:.2f}%")
    elif conf >= 50:
        st.warning(f"🟡 MEDIUM - {classes[idx]} - {conf:.2f}%")
    else:
        st.success(f"🟢 LOW CONFIDENCE - {classes[idx]} - {conf:.2f}%")
        st.write("Model is not sure. Please retake a clear, close-up photo.")
    st.write("**All possibilities:**")
    for i in np.argsort(pred)[::-1]:
        st.write(f"{classes[i]} - {pred[i]*100:.2f}%")
        st.progress(float(pred[i]))
    st.info(GUIDANCE[TYPE])
    st.warning("This is not a diagnosis. Please consult a doctor.")
    if st.button("🔄 Check Again"):
        st.session_state.page = "upload"; st.rerun()
    if st.button("🏠 Go to Home"):
        st.session_state.page = "home"; st.rerun()
