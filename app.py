import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page setup
st.set_page_config(
    page_title="🌸 Flower Classifier",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Flower Classification using CNN")
st.write("Upload a flower image and the model will predict the type.")

# Load local model
model = tf.keras.models.load_model("flower_cnn_model.h5")

# Class names (must match training order)
class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# Upload image
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_resized = image.resize((180, 180))

    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = np.array(image_resized)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)

    # Apply softmax (important because trained with from_logits=True)
    score = tf.nn.softmax(predictions[0]).numpy()

    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)

    st.subheader("Prediction Result")
    st.success(f"Predicted: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}%")
