import json
import random
import threading
import io

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SignLearn AI",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets" / "asl_examples"

MODEL_FILES = {
    "Custom CNN": "cnn_model.keras",
    "ResNet50": "resnet50_model.keras",
    "MobileNetV2": "mobilenetv2_model.keras",
    "VGG16": "vgg16_model.keras"
}

MODEL_IDS = {
    "Custom CNN": "cnn",
    "ResNet50": "resnet50",
    "MobileNetV2": "mobilenetv2",
    "VGG16": "vgg16"
}

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

STATIC_LETTERS = [
    letter for letter in ALPHABET
    if letter not in ["J", "Z"]
]

CONFIDENCE_THRESHOLD = 0.70

# ==========================================
# LOAD PROJECT INFORMATION
# ==========================================

try:
    with open(MODELS_DIR / "class_names.json") as file:
        CLASSES = json.load(file)

    with open(RESULTS_DIR / "best_model.json") as file:
        BEST_MODEL = json.load(file)

    comparison_df = pd.read_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

except FileNotFoundError as error:
    st.error(f"Project file not found: {error}")
    st.stop()

DEFAULT_MODEL = BEST_MODEL["model"]

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.block-container {
    max-width: 1240px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F2ECFF 0%, #EEE8FF 100%);
    border-right: 1px solid #E6DDF8;
}

[data-testid="stSidebar"] * {
    font-family: 'Poppins', sans-serif !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #251B43;
    letter-spacing: -0.02em;
}

h1 {
    font-size: 2.5rem !important;
    font-weight: 700 !important;
}

h2 {
    font-size: 2rem !important;
    font-weight: 700 !important;
}

h3 {
    font-size: 1.45rem !important;
    font-weight: 700 !important;
}

p, li, label, div, span {
    font-size: 0.98rem;
    color: #4B5563;
}

.hero {
    background: linear-gradient(135deg, #4C1D95 0%, #7C3AED 50%, #A78BFA 100%);
    color: white;
    padding: 52px 38px;
    border-radius: 28px;
    margin-bottom: 28px;
    box-shadow: 0 18px 45px rgba(124, 58, 237, 0.18);
}

.hero h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: white !important;
    font-size: 3rem !important;
    font-weight: 700 !important;
    margin-bottom: 14px;
    line-height: 1.08;
}

.hero p {
    color: #F5ECFF !important;
    font-size: 1.02rem;
    max-width: 690px;
    line-height: 1.8;
}

.eyebrow {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.28em;
    text-transform: uppercase;
    color: #E9D5FF;
    margin-bottom: 14px;
}

.feature-card {
    background: rgba(255, 255, 255, 0.96);
    border: 1px solid #E9DFF8;
    border-radius: 22px;
    padding: 24px;
    min-height: 185px;
    margin-bottom: 16px;
    box-shadow: 0 10px 25px rgba(107, 70, 193, 0.06);
    transition: 0.25s ease;
}

.feature-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 18px 30px rgba(107, 70, 193, 0.11);
}

.feature-card h3 {
    color: #4C1D95 !important;
    margin-top: 10px;
    margin-bottom: 8px;
    font-size: 1.2rem !important;
}

.feature-card p {
    color: #6B7280 !important;
    font-size: 0.92rem;
    line-height: 1.75;
}

.feature-icon {
    font-size: 1.9rem;
}

.prediction-card {
    background: linear-gradient(135deg, #F5F3FF 0%, #EFE9FF 100%);
    border: 1px solid #DDD6FE;
    border-radius: 24px;
    padding: 28px 24px;
    text-align: center;
    margin-bottom: 15px;
    box-shadow: 0 10px 25px rgba(124, 58, 237, 0.08);
}

.prediction-letter {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 6rem;
    font-weight: 700;
    line-height: 1.1;
    color: #7C3AED;
    letter-spacing: -0.03em;
}

.prediction-label {
    color: #7C6F98 !important;
    font-size: 0.88rem;
    letter-spacing: 0.24em;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 12px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E9DFF8;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 8px 22px rgba(124, 58, 237, 0.05);
}

[data-testid="stMetricLabel"] {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 600 !important;
    color: #6D5F8C !important;
}

[data-testid="stMetricValue"] {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #251B43 !important;
    font-weight: 700 !important;
}

.stButton > button {
    border-radius: 14px;
    font-weight: 600;
    min-height: 44px;
    font-family: 'Poppins', sans-serif !important;
    border: 1px solid #D8CCFF;
    box-shadow: 0 6px 16px rgba(124, 58, 237, 0.06);
}

.stButton > button:hover {
    border-color: #A78BFA;
    color: #4C1D95;
}

.stDownloadButton > button {
    border-radius: 14px;
    font-weight: 600;
}

.stSelectbox label,
.stRadio label,
.stFileUploader label,
.stCameraInput label {
    font-weight: 600 !important;
    color: #3E2F66 !important;
}

.stTextInput label,
.stNumberInput label {
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div {
    border-radius: 14px !important;
    border-color: #D9D1F2 !important;
    background-color: #F6F2FF !important;
    min-height: 48px;
}

div[data-baseweb="select"] span {
    font-family: 'Poppins', sans-serif !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 12px 12px 0 0;
    padding: 10px 18px;
    font-weight: 600;
    color: #5D4A87;
}

.stTabs [aria-selected="true"] {
    background: #F1EBFF;
    color: #4C1D95 !important;
}

.footer {
    text-align: center;
    color: #8C84A1;
    font-size: 0.88rem;
    margin-top: 40px;
    padding: 20px;
    border-top: 1px solid #E5E7EB;
    line-height: 1.8;
}

.custom-section-title {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #2F2459;
    font-size: 1.6rem;
    font-weight: 700;
    margin-top: 8px;
    margin-bottom: 6px;
}

.custom-subtext {
    color: #736B87;
    font-size: 0.95rem;
    line-height: 1.8;
}

.info-chip {
    display: inline-block;
    background: #F3EDFF;
    color: #5D3FD3;
    border: 1px solid #DDD6FE;
    padding: 8px 14px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-right: 8px;
    margin-bottom: 8px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource(max_entries=1)
def load_model(model_name):
    model_path = MODELS_DIR / MODEL_FILES[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path.name}"
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model, threading.Lock()

# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = tf.image.resize(
        image_array,
        (224, 224)
    )

    image_array = tf.expand_dims(
        image_array,
        axis=0
    )

    return image_array

# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_image(image, model_name):
    model, lock = load_model(model_name)
    processed_image = preprocess_image(image)

    with lock:
        predictions = model(
            processed_image,
            training=False
        ).numpy()[0]

    if len(predictions) != len(CLASSES):
        raise ValueError(
            "Model output and class names do not match."
        )

    top_indices = np.argsort(predictions)[::-1][:5]
    predicted_index = int(top_indices[0])
    predicted_class = CLASSES[predicted_index]
    confidence = float(predictions[predicted_index])

    probabilities = pd.DataFrame({
        "Class": [CLASSES[i] for i in top_indices],
        "Confidence": [float(predictions[i]) for i in top_indices]
    })

    return predicted_class, confidence, probabilities

# ==========================================
# IMAGE INPUT
# ==========================================

def get_image_input(key):
    input_method = st.radio(
        "Choose input method",
        ["Upload Image", "Camera"],
        horizontal=True,
        key=f"{key}_method"
    )

    if input_method == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload a hand gesture image",
            type=["jpg", "jpeg", "png"],
            key=f"{key}_upload"
        )
    else:
        uploaded_file = st.camera_input(
            "Capture your hand gesture",
            key=f"{key}_camera"
        )

    if uploaded_file is not None:
        try:
            with Image.open(
                io.BytesIO(uploaded_file.getvalue())
            ) as image:
                return ImageOps.exif_transpose(
                    image
                ).convert("RGB")
        except Exception:
            st.error("The image could not be opened.")

    return None

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:
    st.markdown("""
    <div style="padding-top: 4px; padding-bottom: 10px;">
        <div style="
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: #2F2459;
            margin-bottom: 6px;
        ">
            🤟 SignLearn AI
        </div>
        <div style="
            color: #6E6685;
            font-size: 1rem;
            line-height: 1.7;
        ">
            Learn. Recognize. Connect.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Home",
            "Recognition",
            "Learn ASL",
            "Practice Quiz",
            "Model Analytics",
            "About"
        ]
    )

    st.divider()

    st.caption("DEFAULT AI MODEL")
    st.success(DEFAULT_MODEL)

    st.caption(
        f"Validation accuracy: "
        f"{BEST_MODEL['validation_accuracy']:.2%}"
    )

    st.divider()

    st.markdown("**Developed by Nur Aini**")
    st.caption("202410370110381")
    st.caption("Machine Learning — Final Project")

    st.link_button(
        "GitHub Repository",
        "https://github.com/nahira08/signlearn-ai"
    )

# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">
            AI-POWERED LEARNING PLATFORM
        </div>

        <h1>
            Small gestures,<br>
            meaningful connections.
        </h1>

        <p>
            Explore American Sign Language through
            artificial intelligence, interactive
            recognition, and hands-on practice.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Training Dataset", "87,000")
    col2.metric("Gesture Classes", len(CLASSES))
    col3.metric("Deep Learning Models", len(MODEL_FILES))
    col4.metric(
        "Best Model Test Accuracy",
        f"{BEST_MODEL['test_accuracy']:.2%}"
    )

    st.caption(
        "Accuracy measured on the held-out "
        "ASL Alphabet test dataset."
    )

    st.write("")

    st.header("Explore SignLearn AI")

    features = [
        (
            "📸",
            "AI Recognition",
            "Recognize hand gestures using uploaded "
            "images or your camera."
        ),
        (
            "📖",
            "Learn ASL",
            "Explore visual examples of the "
            "American Sign Language alphabet."
        ),
        (
            "🎯",
            "Practice Quiz",
            "Practice your hand gestures and receive "
            "AI-generated feedback."
        ),
        (
            "📊",
            "Model Analytics",
            "Compare the performance of four "
            "deep learning architectures."
        )
    ]

    columns = st.columns(2)

    for index, (icon, title, description) in enumerate(features):
        with columns[index % 2]:
            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <h3>{title}</h3>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

    st.header("Powered by Deep Learning")

    st.bar_chart(
        comparison_df.set_index("Model")["Accuracy"] * 100,
        color="#8B5CF6"
    )

    st.caption("Testing accuracy (%)")

    st.info(
        "SignLearn AI is an educational prototype "
        "for ASL alphabet recognition, not a complete "
        "sign language translation system."
    )

# ==========================================
# RECOGNITION PAGE
# ==========================================

elif page == "Recognition":
    st.title("AI Gesture Recognition")
    st.caption(
        "Upload an image or capture your hand gesture."
    )

    selected_model = st.selectbox(
        "Select AI Model",
        list(MODEL_FILES.keys()),
        index=list(MODEL_FILES.keys()).index(
            DEFAULT_MODEL
        )
    )

    model_info = comparison_df[
        comparison_df["Model"] == selected_model
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Test Accuracy",
        f"{model_info['Accuracy']:.2%}"
    )
    col2.metric(
        "F1-Score",
        f"{model_info['F1-Score']:.2%}"
    )
    col3.metric(
        "Model Size",
        f"{model_info['Model Size (MB)']:.2f} MiB"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Gesture Input")

        image = get_image_input("recognition")

        if image is not None:
            st.image(
                image,
                caption="Input Image",
                width=320
            )

        recognize = st.button(
            "✨ Recognize Gesture",
            type="primary",
            disabled=image is None
        )

    with right:
        st.subheader("AI Prediction")

        if recognize and image is not None:
            try:
                with st.spinner("Analyzing gesture..."):
                    label, confidence, probabilities = (
                        predict_image(
                            image,
                            selected_model
                        )
                    )

                display_label = {
                    "del": "Delete",
                    "nothing": "Nothing",
                    "space": "Space"
                }.get(label, label)

                st.markdown(f"""
                <div class="prediction-card">
                    <div class="prediction-label">
                        Predicted Class
                    </div>
                    <div class="prediction-letter">
                        {display_label}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.metric("Confidence", f"{confidence:.2%}")
                st.progress(confidence)
                st.caption(f"AI Model: {selected_model}")

                if confidence < CONFIDENCE_THRESHOLD:
                    st.warning(
                        "Low model confidence. Try a "
                        "clearer image and better lighting."
                    )

                if label in ["J", "Z"]:
                    st.info(
                        "J and Z require motion in ASL. "
                        "A still image cannot verify "
                        "the complete movement."
                    )

                st.subheader("Top 5 Predictions")

                chart_data = probabilities.copy()
                chart_data["Confidence"] *= 100

                st.bar_chart(
                    chart_data.set_index("Class"),
                    color="#8B5CF6"
                )

                st.caption(
                    "Model probabilities are not "
                    "guaranteed measures of correctness."
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

        else:
            st.info(
                "Provide an image and click "
                "Recognize Gesture to begin."
            )

# ==========================================
# LEARN ASL PAGE
# ==========================================

elif page == "Learn ASL":
    st.title("Learn ASL Alphabet")
    st.caption(
        "Discover the 26 letters of the "
        "American Sign Language alphabet."
    )

    selected_letter = st.selectbox(
        "Choose a letter",
        ALPHABET
    )

    left, right = st.columns([1, 1.2])

    with left:
        image_path = ASSETS_DIR / f"{selected_letter}.jpg"

        if image_path.exists():
            st.image(
                str(image_path),
                caption=f"Dataset example: {selected_letter}",
                width="stretch"
            )
        else:
            st.info(
                "Learning image is not available."
            )

    with right:
        st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-label">
                Letter of the Alphabet
            </div>
            <div class="prediction-letter">
                {selected_letter}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="custom-section-title">Practice Letter ' + selected_letter + '</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="custom-subtext">
            Observe the hand position and finger configuration shown in the example.<br><br>
            Try reproducing the gesture using the Recognition or Practice Quiz page.
        </div>
        """, unsafe_allow_html=True)

        if selected_letter in ["J", "Z"]:
            st.warning(
                "This letter requires movement. "
                "The image only shows a static example."
            )

    st.write("")
    st.link_button(
        "Explore ASL Learning Resources",
        "https://www.lifeprint.com/"
    )

    st.divider()
    st.subheader("Alphabet Gallery")

    for start in range(0, len(ALPHABET), 6):
        columns = st.columns(6)

        for column, letter in zip(
            columns,
            ALPHABET[start:start + 6]
        ):
            with column:
                image_path = ASSETS_DIR / f"{letter}.jpg"

                if image_path.exists():
                    st.image(
                        str(image_path),
                        caption=letter,
                        width="stretch"
                    )
                else:
                    st.markdown(f"### {letter}")

    st.caption(
        "Sample images: ASL Alphabet dataset "
        "by Akash Nagaraj (grassknoted), Kaggle."
    )

# ==========================================
# PRACTICE QUIZ PAGE
# ==========================================

elif page == "Practice Quiz":
    st.title("Practice Your ASL Skills")
    st.caption(
        "Perform the requested hand gesture "
        "and let AI check your answer."
    )

    if "quiz_letter" not in st.session_state:
        st.session_state.quiz_letter = random.choice(
            STATIC_LETTERS
        )
        st.session_state.quiz_score = 0
        st.session_state.quiz_total = 0
        st.session_state.quiz_round = 0
        st.session_state.quiz_feedback = None

    def next_question():
        previous = st.session_state.quiz_letter

        available = [
            letter for letter in STATIC_LETTERS
            if letter != previous
        ]

        st.session_state.quiz_letter = random.choice(
            available
        )
        st.session_state.quiz_round += 1
        st.session_state.quiz_feedback = None

    def reset_quiz():
        st.session_state.quiz_score = 0
        st.session_state.quiz_total = 0
        next_question()

    score = st.session_state.quiz_score
    total = st.session_state.quiz_total
    success_rate = score / total if total else 0

    col1, col2, col3 = st.columns(3)

    col1.metric("Correct Answers", score)
    col2.metric("Questions Answered", total)
    col3.metric("Success Rate", f"{success_rate:.0%}")

    st.divider()

    target = st.session_state.quiz_letter

    st.markdown(f"""
    <div class="prediction-card">
        <div class="prediction-label">
            Show This Letter
        </div>
        <div class="prediction-letter">
            {target}
        </div>
        <p>Perform the corresponding ASL gesture.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Need a hint?"):
        hint_path = ASSETS_DIR / f"{target}.jpg"

        if hint_path.exists():
            st.image(
                str(hint_path),
                caption=f"Example: {target}",
                width=220
            )
        else:
            st.write(
                "Visit the Learn ASL page."
            )

    left, right = st.columns(2)

    with left:
        image = get_image_input(
            f"quiz_{st.session_state.quiz_round}"
        )

        check_answer = st.button(
            "Check Answer",
            type="primary",
            disabled=(
                image is None
                or st.session_state.quiz_feedback
                is not None
            )
        )

    with right:
        st.subheader("AI Feedback")

        if (
            check_answer
            and image is not None
            and st.session_state.quiz_feedback is None
        ):
            try:
                with st.spinner("Checking gesture..."):
                    label, confidence, _ = predict_image(
                        image,
                        DEFAULT_MODEL
                    )

                if confidence < CONFIDENCE_THRESHOLD:
                    st.warning(
                        "The AI is uncertain. "
                        "Please try another image. "
                        "Your score has not changed."
                    )

                else:
                    correct = label == target
                    st.session_state.quiz_total += 1

                    if correct:
                        st.session_state.quiz_score += 1

                    st.session_state.quiz_feedback = {
                        "correct": correct,
                        "label": label,
                        "confidence": confidence
                    }

                    st.rerun()

            except Exception as error:
                st.error(f"Prediction failed: {error}")

        feedback = st.session_state.quiz_feedback

        if feedback is not None:
            if feedback["correct"]:
                st.success("Correct! Well done.")
            else:
                st.warning(
                    f"Expected: {target} | "
                    f"AI prediction: {feedback['label']}"
                )

            st.metric(
                "Confidence",
                f"{feedback['confidence']:.2%}"
            )
            st.progress(feedback["confidence"])

        else:
            st.info(
                "Submit your gesture to receive feedback."
            )

    st.divider()

    col1, col2 = st.columns(2)

    col1.button(
        "Next Question →",
        on_click=next_question
    )

    col2.button(
        "Reset Quiz",
        on_click=reset_quiz
    )

    st.caption(
        "The quiz uses static gestures only. "
        "J and Z are excluded because they require motion. "
        "AI feedback is an approximate learning aid."
    )

# ==========================================
# MODEL ANALYTICS PAGE
# ==========================================

elif page == "Model Analytics":
    st.title("Model Performance Analytics")
    st.caption(
        "Evaluation of four deep learning architectures "
        "on 8,700 held-out testing images."
    )

    best_accuracy = comparison_df.loc[
        comparison_df["Accuracy"].idxmax()
    ]

    fastest_model = comparison_df.loc[
        comparison_df["Inference (ms/image)"].idxmin()
    ]

    smallest_model = comparison_df.loc[
        comparison_df["Model Size (MB)"].idxmin()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        f"Best Accuracy — {best_accuracy['Model']}",
        f"{best_accuracy['Accuracy']:.2%}"
    )

    col2.metric(
        f"Fastest — {fastest_model['Model']}",
        f"{fastest_model['Inference (ms/image)']:.2f} ms"
    )

    col3.metric(
        f"Smallest — {smallest_model['Model']}",
        f"{smallest_model['Model Size (MB)']:.2f} MiB"
    )

    st.header("Model Comparison")

    display_df = comparison_df.copy()

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Best Validation Accuracy"
    ]

    for column in metric_columns:
        display_df[column] = display_df[column].map(
            lambda value: f"{value:.2%}"
        )

    display_df = display_df.rename(
        columns={"Model Size (MB)": "Model Size (MiB)"}
    )

    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch"
    )

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "Performance",
        "Efficiency",
        "Individual Models"
    ])

    with tab1:
        performance_path = (
            RESULTS_DIR
            / "model_performance_comparison.png"
        )

        if performance_path.exists():
            st.image(str(performance_path))
        else:
            st.bar_chart(
                comparison_df.set_index("Model")[
                    metric_columns[:4]
                ]
            )

    with tab2:
        efficiency_path = (
            RESULTS_DIR
            / "model_efficiency_comparison.png"
        )

        if efficiency_path.exists():
            st.image(str(efficiency_path))
        else:
            st.bar_chart(
                comparison_df.set_index("Model")[
                    "Inference (ms/image)"
                ]
            )

    with tab3:
        selected_model = st.selectbox(
            "Explore model",
            list(MODEL_FILES.keys())
        )

        model_id = MODEL_IDS[selected_model]

        st.subheader("Training History")

        history_path = (
            RESULTS_DIR
            / f"{model_id}_accuracy_loss.png"
        )

        if history_path.exists():
            st.image(str(history_path))

        st.subheader("Confusion Matrix")

        matrix_path = (
            RESULTS_DIR
            / f"{model_id}_confusion_matrix.png"
        )

        if matrix_path.exists():
            st.image(str(matrix_path))

        st.subheader("Classification Report")

        report_path = (
            RESULTS_DIR
            / f"{model_id}_classification_report.csv"
        )

        if report_path.exists():
            report_df = pd.read_csv(
                report_path,
                index_col=0
            )

            st.dataframe(
                report_df.round(4),
                width="stretch"
            )

    st.warning(
        "The evaluation uses a random held-out split. "
        "Performance may decrease for new users, "
        "backgrounds, and lighting conditions. "
        "Inference time represents average "
        "batched processing time."
    )

# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "About":
    st.title("About SignLearn AI")

    st.markdown("""
    <div class="info-chip">Deep Learning</div>
    <div class="info-chip">ASL Alphabet</div>
    <div class="info-chip">Interactive Learning</div>
    <div class="info-chip">Computer Vision</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### Project Overview

    SignLearn AI is an educational web application
    designed to assist users in learning the
    American Sign Language alphabet through
    deep learning-based image classification.

    The project compares four deep learning models:

    - Custom CNN
    - ResNet50
    - MobileNetV2
    - VGG16

    ### Dataset

    - ASL Alphabet Dataset
    - 87,000 training-source images
    - 29 gesture classes
    - RGB image format
    - Original resolution: 200 × 200 pixels

    ### Data Splitting

    - Training: 69,600 images
    - Validation: 8,700 images
    - Testing: 8,700 images

    ### Technologies

    Python, TensorFlow, Keras, Streamlit,
    Pandas, NumPy, Scikit-learn, Matplotlib,
    Seaborn, and KaggleHub.

    ### Developer

    **Nur Aini**  
    Student ID: 202410370110381  
    Course: Machine Learning  
    Universitas Muhammadiyah Malang
    """)

    st.link_button(
        "View Kaggle Dataset",
        "https://www.kaggle.com/datasets/grassknoted/asl-alphabet"
    )

    st.link_button(
        "View GitHub Repository",
        "https://github.com/nahira08/signlearn-ai"
    )

    st.caption(
        "This project is developed for educational "
        "purposes and is not a complete ASL interpreter."
    )

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    SignLearn AI © 2026 · Developed by Nur Aini<br>
    Machine Learning Final Project
</div>
""", unsafe_allow_html=True)