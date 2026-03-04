import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

st.set_page_config(page_title="Brain Tumor Detector", page_icon="🧠")

st.title("🧠 Brain Tumor Detection App")
st.write("Upload a Brain MRI image to detect tumor")

# Load model
@st.cache_resource
def load_my_model():
    model = load_model("brain_tumor_model.keras")
    return model

model = load_my_model()

uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img = img.resize((128,128))
    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)

    if class_index == 0:
        st.error("Tumor Detected ❌")
    else:
        st.success("No Tumor Detected ✅")