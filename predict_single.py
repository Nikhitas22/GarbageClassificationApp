import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# Constants
IMG_SIZE = (224, 224)   # Must match what you used in training
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Load the trained model
MODEL_PATH = "garbage_model.h5"
print("✅ Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

def predict_image(image_path):
    # Load and preprocess image
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0   # normalize
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

    # Predict
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction, axis=1)[0]
    confidence = np.max(prediction)

    print(f"🖼️ Image: {image_path}")
    print(f"🔮 Predicted Class: {CLASS_NAMES[class_index]} (Confidence: {confidence:.2f})")

if __name__ == "__main__":
    # Make sure 'sample.jpg' is in your project folder
    image_path = "sample.jpg"

    if os.path.exists(image_path):
        predict_image(image_path)
    else:
        print("⚠️ sample.jpg not found! Please place an image in the project folder and rename it to 'sample.jpg'.")
