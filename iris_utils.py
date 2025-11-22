import cv2
import numpy as np
import mediapipe as mp
from PIL import Image
import tensorflow as tf

# Load MobileNetV2 (for feature extraction)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    pooling="avg",
    weights="imagenet"
)

# MediaPipe FaceMesh for eye/iris detection
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,  # needed for iris landmarks
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def L2_normalize(v):
    norm = np.linalg.norm(v) + 1e-10
    return v / norm

def get_iris_embedding_from_pil(pil_img):
    """
    Takes a PIL image, extracts one eye region, 
    and returns a 128-d normalized embedding vector.
    """
    # Convert to OpenCV
    img = np.array(pil_img)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    h, w, _ = img.shape
    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not results.multi_face_landmarks:
        return None

    # Left iris landmarks (468–471) from FaceMesh
    iris_landmarks = results.multi_face_landmarks[0].landmark[468:472]

    # Get bounding box around iris
    xs = [int(l.x * w) for l in iris_landmarks]
    ys = [int(l.y * h) for l in iris_landmarks]

    x_min, x_max = max(min(xs) - 5, 0), min(max(xs) + 5, w)
    y_min, y_max = max(min(ys) - 5, 0), min(max(ys) + 5, h)

    eye_crop = img[y_min:y_max, x_min:x_max]

    if eye_crop.size == 0:
        return None

    # Resize for MobileNetV2
    eye_crop = cv2.resize(eye_crop, (96, 96))
    eye_crop = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
    eye_crop = eye_crop.astype(np.float32) / 255.0
    eye_crop = np.expand_dims(eye_crop, axis=0)

    # Extract embedding
    embedding = base_model.predict(eye_crop)
    embedding = embedding.flatten()

    # Reduce to 128 dims (optional)
    if embedding.shape[0] > 128:
        embedding = embedding[:128]

    return L2_normalize(embedding)
