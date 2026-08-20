"""
app.py
------
SafeFall AI - Elderly Fall Detection Monitoring Dashboard
FA-2: Model Deployment using Streamlit

Run locally with:
    streamlit run app.py

Deploy on Streamlit Cloud by pointing it at this file in your GitHub repo.
"""

import json
import time
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import joblib
import altair as alt

from utils import (
    get_pose_model,
    extract_landmarks_from_frame,
    draw_landmarks_on_frame,
    DEFAULT_CLASSES,
)

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="SafeFall AI - Elderly Fall Detection",
    page_icon="\U0001F6A8",
    layout="wide",
)

MODEL_PATH = "model/fall_detection_model.h5"
SCALER_PATH = "model/scaler.pkl"
CLASSES_PATH = "model/classes.json"

FALL_LABEL = "fall"
ALERT_CONFIDENCE_THRESHOLD = 0.60


# --------------------------------------------------------------------------
# Cached resource loaders
# --------------------------------------------------------------------------
@st.cache_resource
def load_model_and_scaler():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    try:
        with open(CLASSES_PATH, "r") as f:
            classes = json.load(f)
    except FileNotFoundError:
        classes = DEFAULT_CLASSES
    return model, scaler, classes


@st.cache_resource
def load_pose_model():
    return get_pose_model(static_image_mode=False)


def predict(features, model, scaler, classes):
    """Scale a raw 132-length landmark vector and run the classifier."""
    scaled = scaler.transform(features.reshape(1, -1))
    probs = model.predict(scaled, verbose=0)[0]
    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx]), probs


# --------------------------------------------------------------------------
# Session state - running counters for the dashboard
# --------------------------------------------------------------------------
if "activity_counts" not in st.session_state:
    st.session_state.activity_counts = Counter()
if "alert_log" not in st.session_state:
    st.session_state.alert_log = []
if "total_frames_analyzed" not in st.session_state:
    st.session_state.total_frames_analyzed = 0


def reset_dashboard_state():
    st.session_state.activity_counts = Counter()
    st.session_state.alert_log = []
    st.session_state.total_frames_analyzed = 0


def register_prediction(label, confidence, source_label="frame"):
    st.session_state.activity_counts[label] += 1
    st.session_state.total_frames_analyzed += 1
    if label == FALL_LABEL and confidence >= ALERT_CONFIDENCE_THRESHOLD:
        st.session_state.alert_log.append(
            {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source": source_label,
                "confidence": round(confidence, 3),
            }
        )


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("SafeFall AI")
st.sidebar.caption("Elderly Fall Detection & Healthcare Monitoring")
st.sidebar.markdown("---")

mode = st.sidebar.radio(
    "Choose input type",
    ["Upload Image", "Upload Video", "Dashboard / Analytics"],
)

if st.sidebar.button("Reset session analytics"):
    reset_dashboard_state()
    st.sidebar.success("Session analytics cleared.")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Activities detected:**\n"
    "- Fall Detected\n- Walking\n- Sitting\n- Standing\n- Normal Activity"
)
st.sidebar.markdown(
    "Model: MediaPipe Pose landmarks + Dense Neural Network classifier."
)

# --------------------------------------------------------------------------
# Try loading model
# --------------------------------------------------------------------------
model_load_error = None
try:
    model, scaler, classes = load_model_and_scaler()
except Exception as e:  # noqa: BLE001
    model_load_error = str(e)

pose_model = load_pose_model()

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("\U0001F6A8 SafeFall AI - Elderly Fall Detection Dashboard")
st.write(
    "AI-powered computer vision system that monitors elderly activity, "
    "classifies posture, and raises emergency alerts when a fall is detected."
)

if model_load_error:
    st.error(
        "Could not load the trained model. Make sure "
        "`model/fall_detection_model.h5`, `model/scaler.pkl` and "
        "`model/classes.json` exist in your repo (produced by the Colab "
        f"training notebook).\n\nDetails: {model_load_error}"
    )
    st.stop()

# --------------------------------------------------------------------------
# MODE 1: Upload Image
# --------------------------------------------------------------------------
if mode == "Upload Image":
    st.subheader("Upload an image for activity classification")
    uploaded_file = st.file_uploader(
        "Choose an image (jpg/png)", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        features, results = extract_landmarks_from_frame(frame_bgr, pose_model)
        annotated = draw_landmarks_on_frame(frame_bgr, results)

        col1, col2 = st.columns(2)
        with col1:
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption="Pose detection output",
                use_container_width=True,
            )

        with col2:
            if features is None:
                st.warning("No person detected in this image.")
            else:
                label, confidence, probs = predict(features, model, scaler, classes)
                register_prediction(label, confidence, source_label=uploaded_file.name)

                if label == FALL_LABEL:
                    st.error(f"\U0001F6A8 FALL DETECTED  (confidence: {confidence:.1%})")
                else:
                    st.success(f"Activity: **{label.upper()}**  (confidence: {confidence:.1%})")

                prob_df = pd.DataFrame({"activity": classes, "probability": probs})
                st.altair_chart(
                    alt.Chart(prob_df)
                    .mark_bar()
                    .encode(x="activity", y="probability", color="activity"),
                    use_container_width=True,
                )

# --------------------------------------------------------------------------
# MODE 2: Upload Video
# --------------------------------------------------------------------------
elif mode == "Upload Video":
    st.subheader("Upload a video for activity monitoring")
    st.caption(
        "The video is processed frame-by-frame (every Nth frame, for speed). "
        "A running alert log and analytics are shown below."
    )

    frame_skip = st.slider("Process every Nth frame", 1, 10, 5)
    uploaded_video = st.file_uploader("Choose a video (mp4/avi)", type=["mp4", "avi", "mov"])

    if uploaded_video is not None:
        temp_path = f"/tmp/{uploaded_video.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_video.read())

        cap = cv2.VideoCapture(temp_path)
        frame_placeholder = st.empty()
        metrics_placeholder = st.empty()
        alert_placeholder = st.empty()

        frame_idx = 0
        progress = st.progress(0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        while cap.isOpened():
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip == 0:
                features, results = extract_landmarks_from_frame(frame_bgr, pose_model)
                annotated = draw_landmarks_on_frame(frame_bgr, results)

                if features is not None:
                    label, confidence, _ = predict(features, model, scaler, classes)
                    register_prediction(label, confidence, source_label=uploaded_video.name)

                    color = (0, 0, 255) if label == FALL_LABEL else (0, 200, 0)
                    cv2.putText(
                        annotated,
                        f"{label.upper()} ({confidence:.0%})",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        color,
                        2,
                    )
                    if label == FALL_LABEL and confidence >= ALERT_CONFIDENCE_THRESHOLD:
                        alert_placeholder.error(
                            f"\U0001F6A8 EMERGENCY ALERT: Fall detected at frame {frame_idx} "
                            f"(confidence {confidence:.1%})"
                        )

                frame_placeholder.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True,
                )

                counts = st.session_state.activity_counts
                metrics_placeholder.write(
                    " | ".join(f"**{k}**: {v}" for k, v in counts.items())
                )

            frame_idx += 1
            progress.progress(min(frame_idx / total_frames, 1.0))

        cap.release()
        st.success("Video processing complete. See Dashboard / Analytics for full summary.")

# --------------------------------------------------------------------------
# MODE 3: Dashboard / Analytics
# --------------------------------------------------------------------------
else:
    st.subheader("Monitoring Analytics")

    counts = st.session_state.activity_counts
    total = st.session_state.total_frames_analyzed
    fall_count = counts.get(FALL_LABEL, 0)
    normal_count = sum(v for k, v in counts.items() if k != FALL_LABEL)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total activities analyzed", total)
    c2.metric("Falls detected", fall_count)
    c3.metric("Normal / other activities", normal_count)
    c4.metric(
        "Fall rate",
        f"{(fall_count / total * 100):.1f}%" if total else "0.0%",
    )

    if counts:
        dist_df = pd.DataFrame(
            {"activity": list(counts.keys()), "count": list(counts.values())}
        )
        col1, col2 = st.columns(2)
        with col1:
            st.altair_chart(
                alt.Chart(dist_df)
                .mark_arc()
                .encode(theta="count", color="activity", tooltip=["activity", "count"]),
                use_container_width=True,
            )
        with col2:
            st.altair_chart(
                alt.Chart(dist_df).mark_bar().encode(x="activity", y="count", color="activity"),
                use_container_width=True,
            )
    else:
        st.info("No activity has been analyzed yet. Upload an image or video to begin.")

    st.markdown("### Emergency Alert Log")
    if st.session_state.alert_log:
        st.table(pd.DataFrame(st.session_state.alert_log))
    else:
        st.info("No fall alerts recorded in this session.")

st.markdown("---")
st.caption(
    "SafeFall AI - built for CareVision HealthTech Pvt. Ltd. | "
    "MediaPipe Pose + Deep Learning activity classifier | Streamlit Cloud deployment"
)
