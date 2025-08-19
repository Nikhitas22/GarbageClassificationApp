import streamlit as st

st.title("📘 Project Introduction")
st.markdown("---")

st.markdown("""
### 🌍 Why This Project?
Waste management is a global challenge. Effective **segregation of garbage** helps in **recycling and sustainability**.
This project applies **Deep Learning** to automatically classify images of garbage into **6 categories**.

### 📊 Dataset
- Source: Kaggle Garbage Classification Dataset
- Categories: **Cardboard, Glass, Metal, Paper, Plastic, Trash**
- Size: ~2500+ labeled images

### 🎯 Project Goals
1. Preprocess and augment dataset
2. Train and evaluate multiple deep learning models
3. Deploy final high-accuracy model
4. Provide an accessible **Streamlit-based UI**
""")
