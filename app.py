
import streamlit as st
from transformers import pipeline
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Image Recognition",
    page_icon="🖼️",
    layout="centered"
)

# Application title
st.title("🖼️ AI Image Recognition System")

st.write(
    "Upload an image and let Artificial Intelligence "
    "identify the objects present in it."
)

st.divider()

# Load pretrained image classification model
@st.cache_resource
def load_model():
    classifier = pipeline(
        "image-classification",
        model="google/vit-base-patch16-224"
    )
    return classifier


# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    # Display image
    st.subheader("Uploaded Image")
    st.image(image, caption="Your Uploaded Image",
             use_container_width=True)

    # Recognition button
    if st.button("🔍 Recognize Image", type="primary"):

        try:
            with st.spinner("AI is analyzing your image..."):

                # Load model
                classifier = load_model()

                # Predict image contents
                results = classifier(image, top_k=5)

            st.success("Image recognition completed!")

            st.subheader("Recognition Results")

            # Display top 5 predictions
            for index, result in enumerate(results, start=1):

                label = result["label"]
                confidence = result["score"] * 100

                st.write(f"**{index}. {label}**")

                st.progress(float(result["score"]))

                st.write(
                    f"Confidence: {confidence:.2f}%"
                )

                st.divider()

        except Exception as e:
            st.error(f"An error occurred: {e}")

else:
    st.info("Please upload an image to start recognition.")

st.caption("Developed using Python, Streamlit, Transformers and PyTorch.")
