import streamlit as st
import numpy as np
import json
from PIL import Image
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

st.set_page_config(page_title="Early Disease Identification", page_icon="👁️", layout="wide")

# PPT STYLE - Dark Navy + Teal + Yellow + Purple
st.markdown("""
<style>
.stApp { background-color: #13233F; color: white; }
h1, h2, h3, p, label { color: white !important; }
.card-eye { background-color: #1B335E; padding: 25px; border-radius: 18px; text-align: center; border-left: 6px solid #2DD4BF; }
.card-ear { background-color: #1B335E; padding: 25px; border-radius: 18px; text-align: center; border-left: 6px solid #FBBF24; }
.card-skin { background-color: #1B335E; padding: 25px; border-radius: 18px; text-align: center; border-left: 6px solid #C084FC; }
.card h2 { font-size: 42px; margin: 0; }
.card h3 { margin: 8px 0; font-size: 22px; }
.card p { color: #CBD5E1; font-size: 14px; margin: 0; }
</style>
""", unsafe_allow_html=True)

GUIDANCE = {
    "eye": "Please consult a qualified healthcare professional. Do not rub your eyes.",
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

# PAGE 1 - HOME - Same as PPT Slide 1
if st.session_state.page == "home":
    st.markdown("<p style='color:#2DD4BF !important;'>TEAM OF 4 | PROJECT PRESENTATION</p>", unsafe_allow_html=True)
    st.title("EARLY DISEASE IDENTIFICATION")
    st.markdown("<h3 style='color:#2DD4BF !important;'>Eye • Ear • Acne</h3>", unsafe_allow_html=True)
    st.write("Image-based risk awareness using Machine Learning with EfficientNetB0")
    st.write("Lekhana | Revathi | Jahnavi | Sahithi")
    st.write("")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='card-eye'><h2>👁️</h2><h3>EYE</h3><p>Redness, Infection, Irritation</p></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='card-ear'><h2>👂</h2><h3>EAR</h3><p>Infection, Swelling, Pain</p></div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='card-skin'><h2>😊</h2><h3>SKIN</h3><p>Acne, Pimples, Skin Condition</p></div>", unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns(3)
    if c1.button("Check Eye", use_container_width=True):
        st.session_state.TYPE = "eye"; st.session_state.page = "upload"; st.rerun()
    if c2.button("Check Ear", use_container_width=True):
        st.session_state.TYPE = "ear"; st.session_state.page = "upload"; st.rerun()
    if c3.button("Check Acne", use_container_width=True):
        st.session_state.TYPE = "acne"; st.session_state.page = "upload"; st.rerun()
    st.write("")
    st.info("This result is an awareness indicator and should be confirmed by a qualified healthcare professional.")

# PAGE 2 - UPLOAD - Same as PPT Slide 9
elif st.session_state.page == "upload":
    TYPE = st.session_state.TYPE
    st.subheader(f"Upload {TYPE.capitalize()} Photo")
    st.write("Upload a clear photo. For Ear, use an external ear photo only.")
    st.info("Please upload a clear close-up photo in good light. Blur photos will give wrong result.")
    if st.button("Back to Home"):
        st.session_state.page = "home"; st.rerun()
    if TYPE == "ear":
        st.write("**Symptom Input - Answer these 5 questions:**")
        q1 = st.radio("1. Pain?", ["No", "Yes"])
        q2 = st.radio("2. Discharge?", ["No", "Yes"])
        q3 = st.radio("3. Reduced hearing?", ["No", "Yes"])
        q4 = st.radio("4. Fever?", ["No", "Yes"])
        q5 = st.radio("5. Itching?", ["No", "Yes"])
        st.session_state.ear_yes = [q1, q2, q3, q4, q5].count("Yes")
    uploaded = st.file_uploader("Take photo or upload from gallery", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Your Photo", use_container_width=True)
        if st.button("Predict", type="primary"):
            st.session_state.img = img
            st.session_state.page = "result"; st.rerun()

# PAGE 3 - RESULT - Same as PPT Slide 9 - Normal / Mild / High
elif st.session_state.page == "result":
    TYPE = st.session_state.TYPE
    img = st.session_state.img
    st.subheader("Result")
    st.image(img, caption="Your Photo", width=250)
    with st.spinner("Analysing..."):
        model, classes = load_model(TYPE)
        arr = np.array(img.resize((224, 224)), dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        pred = model.predict(arr)[0]
    idx = int(np.argmax(pred))
    conf = float(pred[idx]) * 100
    # PPT categories
    if conf >= 70:
        st.error(f"HIGH RISK - {classes[idx]} - {conf:.2f}%")
    elif conf >= 50:
        st.warning(f"MILD RISK - {classes[idx]} - {conf:.2f}%")
    else:
        st.success(f"NORMAL - {classes[idx]} - {conf:.2f}%")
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
    st.warning("Categories are indicative only and must not be interpreted as a diagnosis.")
    if st.button("Check Again"):
        st.session_state.page = "upload"; st.rerun()
    if st.button("Go to Home"):
        st.session_state.page = "home"; st.rerun()
