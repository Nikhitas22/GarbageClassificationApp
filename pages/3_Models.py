import streamlit as st

# ==========================
# PAGE 3: MODELS TRAINED
# ==========================

st.title("🤖 Deep Learning Models Trained & Evaluated")

st.markdown("""
### 📌 Models Implemented

We trained and compared **multiple deep learning models** to classify waste into categories:

1. **Convolutional Neural Network (CNN)**
   - Custom CNN built from scratch
   - Learns spatial features directly from images

2. **VGG16 (Transfer Learning)**
   - Pretrained on ImageNet dataset
   - Fine-tuned for garbage classification

3. **ResNet50 (Transfer Learning)**
   - Residual connections for deeper learning
   - Better generalization on complex images

---

### 📊 Model Evaluation Metrics
Each model was evaluated using:
- ✅ Accuracy
- ✅ Precision
- ✅ Recall
- ✅ F1-Score
- ✅ Confusion Matrix

---

📈 **Final Model Selected**
After evaluation, the best-performing model was chosen for deployment in the final app.
""")
