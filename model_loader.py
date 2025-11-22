import tensorflow as tf
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, Model
from PIL import Image

IMG_SIZE = (224,224)
EMBED_DIM = 128

_base_model = None
_emb_model = None

def build_embedding_model():
    global _base_model, _emb_model
    if _emb_model is not None:
        return _emb_model
    _base_model = MobileNetV2(include_top=False, weights='imagenet', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = _base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(EMBED_DIM)(x)
    x = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(x)
    _emb_model = Model(inputs=_base_model.input, outputs=x)
    return _emb_model

def preprocess_pil(img):
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype('float32')
    arr = preprocess_input(arr)
    return arr

def get_embedding_from_pil(pil_img):
    model = build_embedding_model()
    arr = preprocess_pil(pil_img)
    arr = np.expand_dims(arr, axis=0)
    emb = model.predict(arr)
    return emb[0]

def L2_normalize(vec):
    v = np.array(vec, dtype='float32')
    n = np.linalg.norm(v) + 1e-10
    return v / n
