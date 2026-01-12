import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image


st.set_page_config(
    page_title="Facial Emotion Recognition",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Facial Emotion Recognition")
st.markdown("Upload a face image to detect the **emotion**")


@st.cache_resource
def load_emotion_model():
    return tf.keras.models.load_model("emotion_model.h5")

model = load_emotion_model()

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']


uploaded_file = st.file_uploader(
    "Upload a facial image",
    type=["jpg", "jpeg", "png"]
)


def preprocess_image(img):
    img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (48, 48))
    img = img / 255.0
    img = img.reshape(1, 48, 48, 1)
    return img


if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    processed_img = preprocess_image(image)

    if st.button("Detect Emotion"):
        prediction = model.predict(processed_img)
        emotion_index = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.success(f"### 😃 Emotion: **{emotion_labels[emotion_index]}**")
        st.info(f"Confidence: **{confidence:.2f}%**")


st.markdown("---")
st.caption("Built with ❤️ using Streamlit & TensorFlow")
