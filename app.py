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
    return tf.keras.models.load_model("PPLD_zip.keras")

@st.cache_data
def load_classes():
    with open("tur_classes.json", "r") as f:
        return json.load(f)

disease_info = {
    "Healthy": {
        "name": "निरोगी तूर पीक",
        "details": "AI ला दिलेल्या फोटोमध्ये निरोगी वर्गाशी अधिक साम्य आढळले.",
        "advice": "पिकाचे नियमित निरीक्षण सुरू ठेवा."
    },
    "Leaf_Spot": {
        "name": "पानावरील ठिपके (Leaf Spot)",
        "details": "या वर्गात पानांवरील ठिपक्यांशी संबंधित फोटो आहेत.",
        "advice": "पानांवरील ठिपक्यांची प्रत्यक्ष तपासणी कृषी तज्ज्ञांकडून करून घ्या."
    },
    "Leaf_webber": {
        "name": "लीफ वेबर",
        "details": "या वर्गात पाने गुंडाळण्याशी संबंधित फोटो आहेत.",
        "advice": "पाने आणि झाडावरील किडींची चिन्हे तपासून घ्या."
    },
    "Sterilic_mosaic": {
        "name": "स्टेरिलिटी मोजॅक (वांझ रोग)",
        "details": "या वर्गात स्टेरिलिटी मोजॅकशी संबंधित फोटो आहेत.",
        "advice": "संपूर्ण झाडाची तपासणी कृषी तज्ज्ञांकडून करून घ्या."
    }
}

try:
    model = load_model()
    classes = load_classes()

    st.success("AI Model तयार आहे!")

    uploaded_file = st.file_uploader(
        "तुरीच्या पानाचा स्पष्ट फोटो अपलोड करा",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="अपलोड केलेला फोटो",
            use_container_width=True
        )

        if st.button("🔍 फोटो तपासा"):
            img = image.resize((224, 224))
            arr = np.array(img, dtype=np.float32)
            arr = np.expand_dims(arr, axis=0)

            predictions = model.predict(arr, verbose=0)[0]

            index = int(np.argmax(predictions))
            disease = classes[index]
            score = float(predictions[index])

            info = disease_info.get(disease, {
                "name": disease,
                "details": "या वर्गाची माहिती उपलब्ध नाही.",
                "advice": "कृषी तज्ज्ञांचा सल्ला घ्या."
            })

            st.subheader("🌿 AI चा प्राथमिक अंदाज")
            st.write("**संभाव्य वर्ग:**", info["name"])
            st.metric(
                "सर्वाधिक Prediction Score",
                f"{score * 100:.2f}%"
            )

            if score < 0.60:
                st.warning(
                    "AI चा अंदाज कमी विश्वासार्ह आहे. "
                    "स्पष्ट फोटो घेऊन पुन्हा तपासा."
                )
            else:
                st.info(info["details"])
                st.write("**पुढील निरीक्षण:**", info["advice"])

            st.subheader("चारही वर्गांचे Prediction Scores")

            for i, class_name in enumerate(classes):
                name = disease_info.get(
                    class_name, {}
                ).get("name", class_name)

                st.write(
                    f"{name}: {predictions[i] * 100:.2f}%"
                )

                st.progress(float(predictions[i]))

            st.warning(
                "महत्त्वाची सूचना: हा प्रयोगात्मक AI नमुना आहे. "
                "Prediction Score म्हणजे रोगनिदानाची खात्री नाही. "
                "फक्त या निकालावरून औषध फवारणी करू नका. "
                "कृषी तज्ज्ञांचा सल्ला घ्या."
            )

except Exception as e:
    st.error("App सुरू करताना समस्या आली.")
    st.write(str(e))
