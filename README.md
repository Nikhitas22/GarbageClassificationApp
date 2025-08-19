# Garbage Classification & Food Waste Management App

A **Streamlit-based application** to classify garbage images and manage food waste.  
It includes model evaluation, Top-3 predictions, and a dashboard for insights.

---

## **Features**

### 1️⃣ Garbage Classification
- Upload an image of garbage.
- Model predicts the category: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.
- Shows **Top-3 predictions** with confidence.
- Low-confidence images are flagged.

### 2️⃣ Model Evaluation
- Evaluate the trained model on a test dataset.
- Displays **accuracy, loss, classification report, and confusion matrix**.
- Heatmaps and metrics are shown with Streamlit charts.

### 3️⃣ Food Waste Management (Optional)
- Includes modules for CRUD operations for providers, receivers, food listings, and claims.
- SQL queries and data visualizations integrated in Streamlit.

---

## **Installation**

1. Clone the repository:

```bash
git clone https://github.com/YourUsername/GarbageClassificationApp.git
cd GarbageClassificationApp
