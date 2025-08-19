import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# --------------------
# Config
# --------------------
st.set_page_config(page_title="Garbage Classification App", layout="wide")

MODEL_PATH = "garbage_model.h5"
IMG_SIZE = (224, 224)
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CONFIDENCE_THRESHOLD = 0.80  # High-confidence threshold

# --------------------
# Load model
# --------------------
@st.cache_resource
def load_garbage_model():
    model = load_model(MODEL_PATH)
    return model

model = load_garbage_model()
st.write("✅ Model loaded successfully!")

# --------------------
# Page Layout
# --------------------
st.title("🖼️ Garbage Classification App")
st.write("Upload a garbage image and the model will predict its category (Top-3 predictions).")

# --------------------
# File Upload
# --------------------
uploaded_file = st.file_uploader("📤 Upload a garbage image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Use columns for neat layout
    col1, col2 = st.columns([1, 2])

    # Display uploaded image smaller
    with col1:
        st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    # Preprocess image for model
    img = load_img(uploaded_file, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)

    # Predict
    preds = model.predict(img_array)[0]
    preds = np.array(preds)  # Convert EagerTensor to NumPy
    top_indices = preds.argsort()[-3:][::-1]  # Top-3 indices
    top_classes = [(CLASSES[i], preds[i]) for i in top_indices]

    # Display predictions in right column
    with col2:
        st.subheader("🔮 Prediction Results (Top-3)")
        for cls, prob in top_classes:
            st.write(f"**{cls}** : {prob:.2f}")

        # Best prediction
        best_class, best_conf = top_classes[0]

        # Confidence-based message
        if best_conf >= CONFIDENCE_THRESHOLD:
            st.success(f"✅ Final Prediction: **{best_class}** ({best_conf:.2f})")
        else:
            st.warning(f"⚠️ Low confidence. The image may not belong to any known class. Best guess: **{best_class}** ({best_conf:.2f})")

        # Confidence progress bar
        st.write("### 📊 Confidence Level")
        st.progress(int(best_conf * 100))

else:
    st.info("📌 Please upload an image to get predictions.")
