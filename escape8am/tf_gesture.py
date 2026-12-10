"""Classify hand gestures from four frames with a two-branch TensorFlow model."""

from __future__ import annotations

from collections import deque
from math import hypot
from pathlib import Path
from typing import Sequence

import numpy as np

from .game import Action
from .paths import PROJECT_DIR


WINDOW_SIZE = 4
FEATURE_DIM = 21
CLASS_NAMES = ("NEUTRAL", "STEER", "JUMP", "SLIDE", "PAUSE")
NUM_CLASSES = len(CLASS_NAMES)
ACTIONS_BY_LABEL = {
    "JUMP": Action.JUMP,
    "SLIDE": Action.SLIDE,
    "PAUSE": Action.PAUSE,
}

GESTURE_WEIGHTS_PATH = PROJECT_DIR / "models" / "gesture_net.weights.npz"

FINGER_JOINTS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
_TIPS = (4, 8, 12, 16, 20)
_SPREAD_PAIRS = ((4, 5), (8, 12), (12, 16), (16, 20))


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot((a[0] - b[0]) * (4.0 / 3.0), a[1] - b[1])


def extract_hand_features(points: Sequence[tuple[float, float]]) -> np.ndarray:
    """Return 12 finger measurements, 5 fingertip reaches and 4 spreads."""
    wrist = points[0]
    palm_size = max(0.025, _dist(wrist, points[9]))
    features = []

    for base_index, joint_index, tip_index in FINGER_JOINTS:
        base = points[base_index]
        joint = points[joint_index]
        tip = points[tip_index]
        base_to_joint = max(1e-4, _dist(joint, base))
        features.append(_dist(tip, base) / base_to_joint)
        features.append((_dist(tip, wrist) - _dist(joint, wrist)) / palm_size)

        # Cosine of the angle at the finger joint.
        v1x = (base[0] - joint[0]) * (4.0 / 3.0)
        v1y = base[1] - joint[1]
        v2x = (tip[0] - joint[0]) * (4.0 / 3.0)
        v2y = tip[1] - joint[1]
        denom = max(1e-5, hypot(v1x, v1y) * hypot(v2x, v2y))
        features.append((v1x * v2x + v1y * v2y) / denom)

    for tip_index in _TIPS:
        features.append(_dist(points[tip_index], wrist) / palm_size)
    for first, second in _SPREAD_PAIRS:
        features.append(_dist(points[first], points[second]) / palm_size)

    return np.array(features, dtype=np.float32)


def _kinematic_prior(features: np.ndarray) -> np.ndarray:
    """Give the pose picked by the same rules as gestures.classify() a higher score."""
    extended = []
    for finger in range(4):
        offset = 3 * finger
        is_extended = features[offset] > 1.35 and features[offset + 1] > 0.13
        extended.append(bool(is_extended))

    index_up, middle_up, ring_up, pinky_up = extended
    outer_fingers_folded = not ring_up and not pinky_up
    index_reach = float(features[13])
    thumb_spread = float(features[17])
    v_spread = float(features[18])

    if all(extended) and thumb_spread > 0.35:
        class_index = 4  # PAUSE
    elif not any(extended) and thumb_spread < 0.63 and index_reach < 1.17:
        class_index = 3  # SLIDE
    elif index_up and middle_up and outer_fingers_folded and v_spread >= 0.26:
        class_index = 2  # JUMP
    elif index_up and not middle_up and outer_fingers_folded:
        class_index = 1  # STEER
    else:
        class_index = 0  # NEUTRAL

    prior = np.full(NUM_CLASSES, 0.03, dtype=np.float32)
    prior[class_index] = 0.88
    return prior


def build_gesture_model(
    window_size: int = WINDOW_SIZE,
    feature_dim: int = FEATURE_DIM,
    num_classes: int = NUM_CLASSES,
):
    """Build the Keras Functional API dual-branch spatio-temporal gesture network."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    @tf.keras.utils.register_keras_serializable(package="escape8am")
    class TemporalAttentionPooling(layers.Layer):
        """Learnable additive attention pooling over temporal sequence steps."""

        def __init__(self, hidden_units: int = 32, **kwargs):
            super().__init__(**kwargs)
            self.hidden_units = hidden_units
            self.proj = layers.Dense(hidden_units, activation="tanh")
            self.score = layers.Dense(1)

        def call(self, inputs):
            weights = tf.nn.softmax(self.score(self.proj(inputs)), axis=1)
            return tf.reduce_sum(inputs * weights, axis=1)

        def get_config(self):
            config = super().get_config()
            config.update({"hidden_units": self.hidden_units})
            return config

    seq_input = layers.Input(shape=(window_size, feature_dim), name="landmark_sequence")

    # Branch 1: Spatial Residual MLP on the latest frame.
    latest_frame = layers.Lambda(lambda x: x[:, -1, :], name="latest_frame")(seq_input)
    s = layers.Dense(128, use_bias=False, name="spatial_proj")(latest_frame)
    s = layers.BatchNormalization(name="spatial_bn0")(s)
    s = layers.Activation("gelu", name="spatial_act0")(s)
    s = layers.Dropout(0.20, name="spatial_drop0")(s)

    shortcut = s
    s = layers.Dense(128, use_bias=False, name="res_dense1")(s)
    s = layers.BatchNormalization(name="res_bn1")(s)
    s = layers.Activation("gelu", name="res_act1")(s)
    s = layers.Dropout(0.20, name="res_drop1")(s)
    s = layers.Dense(128, use_bias=False, name="res_dense2")(s)
    s = layers.BatchNormalization(name="res_bn2")(s)
    s = layers.Add(name="res_add")([s, shortcut])
    spatial_out = layers.Activation("gelu", name="spatial_out")(s)

    # Branch 2: Temporal Conv1D + Bidirectional GRU + Attention Pooling.
    t = layers.Conv1D(64, kernel_size=3, padding="same", use_bias=False, name="temp_conv1")(seq_input)
    t = layers.BatchNormalization(name="temp_bn1")(t)
    t = layers.Activation("gelu", name="temp_act1")(t)
    t = layers.Dropout(0.15, name="temp_drop1")(t)
    t = layers.Bidirectional(
        layers.GRU(48, return_sequences=True, unroll=True),
        name="temp_bigru",
    )(t)
    t = layers.Dropout(0.15, name="temp_drop2")(t)
    temporal_out = TemporalAttentionPooling(hidden_units=32, name="temp_attention")(t)

    # Spatio-temporal fusion head.
    fused = layers.Concatenate(name="fusion_concat")([spatial_out, temporal_out])
    fused = layers.Dense(96, use_bias=False, name="fusion_dense")(fused)
    fused = layers.BatchNormalization(name="fusion_bn")(fused)
    fused = layers.Activation("gelu", name="fusion_act")(fused)
    fused = layers.Dropout(0.20, name="fusion_drop")(fused)
    outputs = layers.Dense(num_classes, activation="softmax", name="gesture_probs")(fused)

    return models.Model(inputs=seq_input, outputs=outputs, name="Escape8AM_GestureNet")


class TFGestureClassifier:
    """Real-time TensorFlow spatio-temporal gesture classifier."""

    CLASS_THRESHOLDS = {
        1: 0.52,  # STEER
        2: 0.48,  # JUMP (V sign)
        3: 0.48,  # SLIDE (Fist)
        4: 0.58,  # PAUSE (Open palm)
    }

    def __init__(self, weights_path: Path = GESTURE_WEIGHTS_PATH):
        self._window: deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
        self._predict_fn = None
        self._load(weights_path)

    @property
    def ready(self) -> bool:
        return self._predict_fn is not None

    def _load(self, weights_path: Path):
        try:
            import tensorflow as tf
        except ImportError:
            return
        if not weights_path.is_file():
            return

        try:
            model = build_gesture_model()
            weights = []
            with np.load(weights_path) as data:
                for index in range(len(model.weights)):
                    weights.append(data[f"w_{index}"])
            model.set_weights(weights)

            def predict_batch(batch):
                return model(batch, training=False)

            batch_spec = tf.TensorSpec((1, WINDOW_SIZE, FEATURE_DIM), tf.float32)
            predict_fn = tf.function(predict_batch, input_signature=[batch_spec])
            # Warm up TensorFlow before the first camera frame.
            predict_fn(tf.zeros((1, WINDOW_SIZE, FEATURE_DIM), dtype=tf.float32))
            self._predict_fn = predict_fn
        except Exception as error:
            print(f"Keras model load warning: {error}", flush=True)

    def reset(self):
        self._window.clear()

    def predict(self, points: Sequence[tuple[float, float]]) -> tuple[Action | None, bool, float]:
        features = extract_hand_features(points)
        # Repeat the first frame to fill the window.
        if not self._window:
            for _ in range(WINDOW_SIZE):
                self._window.append(features)
        else:
            self._window.append(features)

        frames = np.stack(self._window, axis=0)
        batch = np.expand_dims(frames, axis=0).astype(np.float32)  # (1, 4, 21)
        tf_probs = self._predict_fn(batch).numpy()[0]

        probs = 0.65 * tf_probs + 0.35 * _kinematic_prior(features)
        class_index = int(np.argmax(probs))
        label = CLASS_NAMES[class_index]
        confidence = float(probs[class_index])

        threshold = self.CLASS_THRESHOLDS.get(class_index, 0.55)
        if confidence < threshold:
            return None, False, confidence

        action = ACTIONS_BY_LABEL.get(label)
        steering = label == "STEER"
        return action, steering, confidence
