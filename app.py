import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import time

# Page configuration
st.set_page_config(
    page_title="Fish Species Detection",
    page_icon="🐟",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .title {
        text-align: center;
        color: #2c3e50;
    }
    .stButton>button {
        width: 100%;
        margin-top: 10px;
    }
    .detection-box {
        background-color:black;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
        border: 1px solid #dee2e6;
    }
    </style>
""", unsafe_allow_html=True)

# Load MobileNetV2 model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(r"C:\Users\Puspanjali\Desktop\mobilenetv2\my_model.keras")  # Update with correct path

# Define class labels (Adjust according to your dataset)
fish_classes = ['Black Sea Sprat', 'Gilt-Head Bream', 'Hourse Mackerel', 'Red Mullet', 'Sea Bass','Shrimp','Striped Red Mullet','Trout']

# Preprocess image for MobileNetV2
def preprocess_image(img):
    img = img.resize((224, 224))  # Resize for MobileNetV2
    img_array = np.array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# Predict fish species
def predict_species(img, model):
    processed_img = preprocess_image(img)
    predictions = model.predict(processed_img)
    predicted_class = np.argmax(predictions)  # Get highest confidence index
    confidence = np.max(predictions)
    return fish_classes[predicted_class], confidence

# Main Streamlit App
def main():
    st.markdown("<h1 class='title'>🐟 Fish Species Detection System</h1>", unsafe_allow_html=True)

    # Load model
    with st.spinner("Loading MobileNetV2 model..."):
        model = load_model()

    # Sidebar options
    st.sidebar.title("Settings")
    detection_mode = st.sidebar.radio("Choose Detection Mode", ["Image Upload", "Live Camera"])
    conf_thres = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)

    if detection_mode == "Image Upload":
        st.subheader("Image Detection")
        uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png'])

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)

            if st.button("Detect Fish"):
                with st.spinner("Processing..."):
                    species, confidence = predict_species(image, model)

                    if confidence >= conf_thres:
                        st.success(f"Detected: {species} ({confidence:.2%} confidence)")
                    else:
                        st.warning("No fish species detected with high confidence.")

    elif detection_mode == "Live Camera":
        st.subheader("Live Camera Detection")
        frame_placeholder = st.empty()
        info_placeholder = st.empty()

        start_camera = st.button("Start Camera")
        stop_camera = st.button("Stop Camera")

        if start_camera:
            cap = cv2.VideoCapture(0)

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to access camera!")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)

                species, confidence = predict_species(img, model)

                if confidence >= conf_thres:
                    label = f"{species}: {confidence:.2%}"
                    cv2.putText(frame, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                frame_placeholder.image(frame, channels="BGR")
                info_placeholder.write(f"Detected: {species} ({confidence:.2%} confidence)")

                if stop_camera:
                    break

                time.sleep(0.1)

            cap.release()

if __name__ == "__main__":
    main()
##python -m streamlit run app.py