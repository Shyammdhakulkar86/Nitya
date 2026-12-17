import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="AI Tur Doctor",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 AI Tur Doctor")
st.subheader("तूर पिकासाठी AI आधारित प्राथमिक रोग ओळख")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("tur_model.keras")

@st.cache_data
def load_classes():
    with open("tur_classes.json", "r") as f:
        return json.load(f)

marathi_names = {
    "Healthy": "निरोगी तूर पीक",
    "Leaf_Spot": "पानावरील ठिपके (Leaf Spot)",
    "Leaf_webber": "लीफ वेबर",
    "Sterilic_mosaic": "स्टेरिलिटी मोजॅक (वांझ रोग)"
}

try:
    model = load_model()
    classes = load_classes()

    st.success("AI Model तयार आहे!")

    uploaded_file = st.file_uploader(
        "तुरीच्या पानाचा स्पष्ट फोटो अपलोड करा",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="अपलोड केलेला फोटो",
                 use_container_width=True)

        if st.button("🔍 फोटो तपासा"):
            img = image.resize((224, 224))
            arr = np.array(img, dtype=np.float32)
            arr = np.expand_dims(arr, axis=0)

            prediction = model.predict(arr, verbose=0)[0]

            index = int(np.argmax(prediction))
            confidence = float(prediction[index])
            disease = classes[index]

            st.write(
                "AI अंदाज:",
                marathi_names.get(disease, disease)
            )

            st.write(
                "Model Score:",
                round(confidence * 100, 2), "%"
            )

            if confidence < 0.60:
                st.warning(
                    "निकालाबद्दल खात्री कमी आहे. "
                    "कृषी तज्ज्ञांचा सल्ला घ्या."
                )
            else:
                st.info(
                    "हा संभाव्य वर्ग आहे. "
                    "प्रत्यक्ष तपासणी आवश्यक आहे."
                )

            st.caption(
                "सूचना: हा प्राथमिक AI अंदाज आहे, "
                "अंतिम रोगनिदान नाही. फक्त या निकालावरून "
                "औषध फवारणी करू नका."
            )

except Exception as e:
    st.error("App सुरू करताना समस्या आली.")
    st.write(str(e))
