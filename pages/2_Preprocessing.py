import streamlit as st

# ==========================
# PAGE 2: DATA PREPROCESSING
# ==========================

st.title("🛠️ Data Preprocessing & Augmentation")

st.markdown("""
### 📂 Preprocessing Steps
Before training, the dataset was **cleaned and organized** into three sets:
- **Train Set** (70%)
- **Validation Set** (20%)
- **Test Set** (10%)

Each image was:
- Resized to **224×224 pixels**
- Normalized to range **[0, 1]**
- Converted to **NumPy arrays**

---

### 🔄 Data Augmentation
To improve model generalization, the following augmentations were applied:
- 🔄 Rotation
- 📦 Zoom
- ↔️ Horizontal Flip
- 📐 Shear Transformations

This ensured that the model **learned robust features** even with limited training data.

---

✅ With preprocessing and augmentation, the dataset became **ready for deep learning models**.
""")
