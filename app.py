import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

st.set_page_config(page_title="EyeEarAcneScanAI", page_icon="👁️", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #0F172A; color: white; }
h1, h2, h3, p { color: white !important; }
.card { background: linear-gradient(135deg, #1E293B, #0F172A); padding: 25px 15px; border-radius: 20px; text-align: center; border: 1px solid #334155; }
.card h2 { font-size: 48px; margin: 0; }
.card h3 { margin: 8px 0; color: white; font-size: 22px; }
.card p { color: #94A3B8; font-size: 14px; margin: 0; }
</style>
""", unsafe_allow_html=True)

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

if "page" not in st.session_state:
    st.session_state.page = "home"

# PAGE 1 - HOME
if st.session_state.page == "home":
    st.title("EyeEarAcneScanAI")
    st.write("Check your Eye, Ear or Skin in 10 seconds. Upload a photo and get an early risk indication.")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='card'><h2>👁️</h2><h3>Eye</h3><p>Redness, Infection, Irritation</p></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='card'><h2>👂</h2><h3>Ear</h3><p>Infection, Swelling, Pain</p></div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='card'><h2>😊</h2><h3>Skin / Acne</h3><p>Acne, Pimples, Skin Condition</p></div>", unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns(3)
    if c1.button("Check Eye", use_container_width=True):
        st.session_state.TYPE = "eye"; st.session_state.page = "upload"; st.rerun()
    if c2.button("Check Ear", use_container_width=True):
        st.session_state.TYPE = "ear"; st.session_state.page = "upload"; st.rerun()
    if c3.button("Check Acne", use_container_width=True):
        st.session_state.TYPE = "acne"; st.session_state.page = "upload"; st.rerun()
    st.write("")
    st.info("For early screening and awareness only. Please consult a doctor for diagnosis.")

# PAGE 2 - UPLOAD + EAR QUESTIONS
elif st.session_state.page == "upload":
    TYPE = st.session_state.TYPE
    st.subheader(f"Upload {TYPE.capitalize()} Photo")
    st.info("Please upload a clear close-up photo in good light. Blur photos will give wrong result.")
    if st.button("Back to Home"):
        st.session_state.page = "home"; st.rerun()
    if TYPE == "ear":
        st.write("**Answer these 5 questions:**")
        q1 = st.radio("1. Do you have ear pain?", ["No", "Yes"])
        q2 = st.radio("2. Is there water / discharge from ear?", ["No", "Yes"])
        q3 = st.radio("3. Is hearing reduced?", ["No", "Yes"])
        q4 = st.radio("4. Do you have fever?", ["No", "Yes"])
        q5 = st.radio("5. Do you have itching in ear?", ["No", "Yes"])
        st.session_state.ear_yes = [q1, q2, q3, q4, q5].count("Yes")
    uploaded = st.file_uploader("Take photo or upload from gallery", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Your Photo", use_container_width=True)
        if st.button("Predict", type="primary"):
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
        st.error(f"HIGH - {classes[idx]} - {conf:.2f}%")
    elif conf >= 50:
        st.warning(f"MEDIUM - {classes[idx]} - {conf:.2f}%")
    else:
        st.success(f"LOW CONFIDENCE - {classes[idx]} - {conf:.2f}%")
        st.write("Model is not sure. Please retake a clear, close-up photo.")
    if TYPE == "ear":
        yes = st.session_state.get("ear_yes", 0)
        st.write(f"**Symptoms: {yes} / 5 Yes**")
        if yes >= 3:
            st.error("Many ear symptoms present. Please consult an ENT doctor soon.")
        elif yes >= 1:
            st.warning("Some symptoms present. Please consult a doctor.")
        else:
            st.success("No symptoms. Please also check the photo result.")
    st.write("**All possibilities:**")
    for i in np.argsort(pred)[::-1]:
        st.write(f"{classes[i]} - {pred[i]*100:.2f}%")
        st.progress(float(pred[i]))
    st.info(GUIDANCE[TYPE])
    st.warning("This is not a diagnosis. Please consult a doctor.")
    if st.button("Check Again"):
        st.session_state.page = "upload"; st.rerun()
    if st.button("Go to Home"):
        st.session_state.page = "home"; st.rerun()
