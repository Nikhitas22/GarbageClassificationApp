import streamlit as st

# Main page configuration
st.set_page_config(
    page_title="Garbage Classification Project",
    layout="wide"
)

st.title("🗑️ Garbage Classification Using Deep Learning")
st.markdown("---")

st.markdown("""
Welcome to the **Garbage Image Classification App**!
This project classifies waste into categories like **cardboard, glass, metal, paper, plastic, and trash** using Deep Learning models.

Use the sidebar to navigate through different sections:
- 📘 Introduction
- 🛠️ Preprocessing & Augmentation
- 🤖 Models Training & Evaluation
- 🧪 Final App: Try Predictions
- 📞 Contact Info
""")
