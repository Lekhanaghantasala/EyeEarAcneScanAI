import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

# --- Page Config ---
st.set_page_config(page_title="EyeEarAcne Scan AI", page_icon="🩺", layout="centered")

st.title("🩺 EyeEarAcne Scan AI")
st.caption("AI-Powered Early Screening System | Eye • Ear • Acne")
st.divider()

# --- 1. Patient Details ---
st.subheader("👤 Patient Information")
col1, col2, col3 = st.columns(3)
with col1:
    name = st.text_input("Full Name", placeholder="Enter name")
with col2:
    age = st.number_input("Age", min_value=1, max_value=120, value=20)
with col3:
    sex = st.selectbox("Sex", ["Male", "Female", "Other"])

# --- 2. Scan Type ---
st.subheader("📸 Scan Selection")
choice = st.radio("Select Scan Type", ["Eye", "Ear", "Acne"], horizontal=True)

# Model & Classes Mapping
MODELS = {
    "Eye": ("/content/drive/MyDrive/EyeEarAcneScanAI/model/eye_model.keras", ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"], 224),
    "Ear": ("/content/drive/MyDrive/EyeEarAcneScanAI/model/ear_model.keras", ["Cholesteatoma", "Normal", "Otitis Media"], 224),
    "Acne": ("/content/drive/MyDrive/EyeEarAcneScanAI/model/acne_model.keras", ["Acne", "Normal"], 224),
}

file = st.file_uploader(f"Upload {choice} Image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, caption=f"{choice} Image Preview", width=350)

    if st.button("🔍 Analyze Scan", use_container_width=True, type="primary"):
        if not name:
            st.warning("Please enter Patient Name.")
        else:
            with st.spinner("AI is analyzing... Please wait"):
                # Preprocess
                model_path, classes, size = MODELS[choice]
                model = tf.keras.models.load_model(model_path)
                img = image.resize((size, size))
                arr = np.expand_dims(np.array(img) / 255.0, axis=0)
                pred = model.predict(arr, verbose=0)[0]
                idx = np.argmax(pred)
                confidence = float(pred[idx]) * 100

                # --- 3. Result Card ---
                st.divider()
                st.subheader("📋 Diagnostic Report")
                
                c1, c2 = st.columns(2)
                c1.metric("Patient Name", name)
                c2.metric("Age / Sex", f"{age} / {sex}")

                st.markdown(f"**Scan Type:** {choice}")
                st.markdown(f"**Detected Condition:** **{classes[idx]}**")
                st.markdown(f"**Confidence / Accuracy:** **{confidence:.2f}%**")
                st.progress(confidence / 100)

                if classes[idx].lower() == "normal":
                    st.success("✅ No abnormality detected. Condition appears Normal.")
                else:
                    st.warning(f"⚠️ {classes[idx]} detected. Please consult a specialist for confirmation.")

                st.caption("Disclaimer: This is an AI screening tool, not a final medical diagnosis.")
