"""
utils.py
--------
Shared helper functions for the SafeFall AI elderly fall detection system.

IMPORTANT: This exact file is used both in the Colab training notebook
(to build the training feature set) and in the Streamlit app (to run
inference). Keeping the feature extraction logic identical in both places
is what makes the trained model compatible with the deployed app.

Feature representation
-----------------------
We use Google MediaPipe Pose to detect 33 body landmarks per frame.
Each landmark has (x, y, z, visibility) -> 33 * 4 = 132 values.
This 132-length vector is our feature vector for activity classification.

Why landmarks instead of raw pixels?
- Much smaller input (132 numbers vs 224*224*3 pixels) -> trains fast,
  even on CPU, and runs in real time inside Streamlit Cloud.
- Pose landmarks are naturally invariant to background, clothing color,
  and (to some extent) lighting - which are exactly the real-world
  deployment challenges called out in the assignment brief.
"""

import numpy as np
import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

NUM_LANDMARKS = 33
FEATURES_PER_LANDMARK = 4  # x, y, z, visibility
FEATURE_LENGTH = NUM_LANDMARKS * FEATURES_PER_LANDMARK  # 132

# Class order MUST match the order used when the model was trained.
# This list is also saved as classes.json by the training notebook -
# always prefer loading classes.json at runtime; this is just a fallback.
DEFAULT_CLASSES = ["fall", "normal", "sitting", "standing", "walking"]


def get_pose_model(static_image_mode=False, model_complexity=1,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5):
    """Create and return a MediaPipe Pose instance."""
    return mp_pose.Pose(
        static_image_mode=static_image_mode,
        model_complexity=model_complexity,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


def extract_landmarks_from_frame(frame_bgr, pose_model):
    """
    Run pose estimation on a single BGR frame (as read by cv2).

    Returns
    -------
    features : np.ndarray of shape (132,) or None if no person detected
    results  : the raw MediaPipe results object (used for drawing the skeleton)
    """
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    results = pose_model.process(image_rgb)

    if not results.pose_landmarks:
        return None, results

    row = []
    for lm in results.pose_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z, lm.visibility])

    return np.array(row, dtype=np.float32), results


def draw_landmarks_on_frame(frame_bgr, results):
    """Draw the detected skeleton on top of a copy of the frame."""
    annotated = frame_bgr.copy()
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            annotated,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
        )
    return annotated


def preprocess_image(frame_bgr, target_size=(224, 224)):
    """Resize + normalize a frame. Used during dataset preprocessing (EDA/FA-1)."""
    resized = cv2.resize(frame_bgr, target_size)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def is_blurry(frame_bgr, threshold=100.0):
    """
    Simple blur detector using the variance of the Laplacian.
    Frames with variance below `threshold` are considered blurry/corrupted
    and should be dropped during preprocessing (FA-1, Step 2).
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold
