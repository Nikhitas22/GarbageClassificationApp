import streamlit as st
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# ------------------
# Config
# ------------------
MODEL_PATH = "garbage_model.h5"
DATA_DIR = "processed_data/test"
IMG_SIZE = (224, 224)
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

st.set_page_config(page_title="Model Evaluation", layout="wide")

@st.cache_resource
def load_garbage_model():
    return load_model(MODEL_PATH)

model = load_garbage_model()
st.write("✅ Model loaded successfully!")

st.title("📊 Model Evaluation Dashboard")
st.write("Evaluate the trained model on the **test dataset**.")

# ------------------
# Test Data Generator
# ------------------
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# ------------------
# Evaluate Model
# ------------------
loss, acc = model.evaluate(test_generator, verbose=0)
col1, col2 = st.columns(2)
col1.success(f"✅ **Test Accuracy:** {acc*100:.2f}%")
col2.info(f"📉 Test Loss: {loss:.4f}")

# ------------------
# Predictions
# ------------------
steps = test_generator.samples // test_generator.batch_size + 1
preds = model.predict(test_generator, steps=steps)
preds = np.array(preds)
y_pred = np.argmax(preds, axis=1)
y_true = test_generator.classes[:len(y_pred)]

# ------------------
# Classification Report
# ------------------
with st.expander("📑 Classification Report"):
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.background_gradient(cmap="Blues"), use_container_width=True)

# ------------------
# Confusion Matrix
# ------------------
with st.expander("🔀 Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig)
