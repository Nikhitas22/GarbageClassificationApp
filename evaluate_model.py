# evaluate_model.py
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths
MODEL_PATH = "garbage_model.h5"
DATA_DIR = "processed_data/test"
IMG_SIZE = (224, 224)

# Load model
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Data generator for test set
test_datagen = ImageDataGenerator(rescale=1.0/255.0)
test_generator = test_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# Evaluate model
loss, acc = model.evaluate(test_generator)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")
print(f"📉 Test Loss: {loss:.4f}")

# Predictions
y_pred = np.argmax(model.predict(test_generator), axis=1)
y_true = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# Classification Report
print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_labels))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# --- SAMPLE PREDICTIONS ---
def predict_image(img_path):
    img = load_img(img_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    label = class_labels[class_idx]
    confidence = np.max(prediction)

    plt.imshow(load_img(img_path))
    plt.title(f"Predicted: {label} ({confidence*100:.2f}%)")
    plt.axis("off")
    plt.show()

# Pick 3 random test images for prediction
sample_images = []
for cls in class_labels:
    folder = os.path.join(DATA_DIR, cls)
    if os.path.exists(folder):
        files = os.listdir(folder)
        if files:
            sample_images.append(os.path.join(folder, files[0]))

print("\n🔍 Sample Predictions:")
for img_path in sample_images:
    predict_image(img_path)
