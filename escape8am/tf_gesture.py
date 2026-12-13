# ZhuJunyu DSC2509069
from math import hypot
import numpy as np
from .game import Action
from .paths import PROJECT_DIR


# ZhuJunyu DSC2509069
WINDOW_SIZE = 4
FEATURE_DIM = 21
CLASS_NAMES = ("NEUTRAL", "STEER", "JUMP", "SLIDE", "PAUSE")
NUM_CLASSES = len(CLASS_NAMES)
ACTIONS_BY_LABEL = {
    "JUMP": Action.JUMP,
    "SLIDE": Action.SLIDE,
    "PAUSE": Action.PAUSE,
}

# ZhuJunyu DSC2509069
GESTURE_WEIGHTS_PATH = PROJECT_DIR / "models" / "gesture_net.weights.npz"

# ZhuJunyu DSC2509069
FINGER_JOINTS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
FINGERTIPS = (4, 8, 12, 16, 20)
FINGER_SPREAD_PAIRS = ((4, 5), (8, 12), (12, 16), (16, 20))


# ZhuJunyu DSC2509069
def _distance(point_a, point_b):
    return hypot((point_a[0] - point_b[0]) * (4.0 / 3.0), point_a[1] - point_b[1])


# ZhuJunyu DSC2509069
def extract_hand_features(points):
    """Return 12 finger measurements, 5 fingertip reaches and 4 spreads."""
    # ZhuJunyu DSC2509069
    wrist = points[0]
    palm_size = max(0.025, _distance(wrist, points[9]))
    features = []

    # AI help
    for base_index, joint_index, tip_index in FINGER_JOINTS:
        base = points[base_index]
        joint = points[joint_index]
        tip = points[tip_index]
        base_to_joint = max(1e-4, _distance(joint, base))
        features.append(_distance(tip, base) / base_to_joint)
        features.append((_distance(tip, wrist) - _distance(joint, wrist)) / palm_size)

        # Cosine of the angle at the finger joint.
        # AI help
        base_dx = (base[0] - joint[0]) * (4.0 / 3.0)
        base_dy = base[1] - joint[1]
        tip_dx = (tip[0] - joint[0]) * (4.0 / 3.0)
        tip_dy = tip[1] - joint[1]
        length_product = max(1e-5, hypot(base_dx, base_dy) * hypot(tip_dx, tip_dy))
        features.append((base_dx * tip_dx + base_dy * tip_dy) / length_product)

    # ZhuJunyu DSC2509069
    for tip_index in FINGERTIPS:
        features.append(_distance(points[tip_index], wrist) / palm_size)
    for first, second in FINGER_SPREAD_PAIRS:
        features.append(_distance(points[first], points[second]) / palm_size)

    # ZhuJunyu DSC2509069
    return np.array(features, dtype=np.float32)


# ZhuJunyu DSC2509069
def _hand_rule_scores(features):
    """Give the pose picked by the same rules as gestures.classify() a higher score."""
    # ZhuJunyu DSC2509069
    extended = []
    for finger in range(4):
        feature_index = 3 * finger
        is_extended = features[feature_index] > 1.35 and features[feature_index + 1] > 0.13
        extended.append(bool(is_extended))

    # ZhuJunyu DSC2509069
    index_up, middle_up, ring_up, pinky_up = extended
    outer_fingers_folded = not ring_up and not pinky_up
    index_reach = float(features[13])
    thumb_spread = float(features[17])
    v_spread = float(features[18])

    # AI help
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

    # ZhuJunyu DSC2509069
    rule_scores = np.full(NUM_CLASSES, 0.03, dtype=np.float32)
    rule_scores[class_index] = 0.88
    return rule_scores


# AI help
def build_gesture_model(
    window_size=WINDOW_SIZE,
    feature_dim=FEATURE_DIM,
    num_classes=NUM_CLASSES,
):
    """AI-assisted: build the dual-branch Keras gesture model."""
    # AI help
    import tensorflow as tf
    from tensorflow.keras import layers, models

    # AI help
    @tf.keras.utils.register_keras_serializable(package="escape8am")
    class TemporalAttentionPooling(layers.Layer):
        """Learnable additive attention pooling over temporal sequence steps."""

        # AI help
        def __init__(self, hidden_units=32, **kwargs):
            super().__init__(**kwargs)
            self.hidden_units = hidden_units
            self.proj = layers.Dense(hidden_units, activation="tanh")
            self.score = layers.Dense(1)

        # AI help
        def call(self, inputs):
            weights = tf.nn.softmax(self.score(self.proj(inputs)), axis=1)
            return tf.reduce_sum(inputs * weights, axis=1)

        # AI help
        def get_config(self):
            config = super().get_config()
            config.update({"hidden_units": self.hidden_units})
            return config

    # AI help
    sequence_input = layers.Input(shape=(window_size, feature_dim), name="landmark_sequence")

    # Branch 1: Spatial Residual MLP on the latest frame.
    # AI help
    latest_frame = layers.Lambda(lambda x: x[:, -1, :], name="latest_frame")(sequence_input)
    spatial = layers.Dense(128, use_bias=False, name="spatial_proj")(latest_frame)
    spatial = layers.BatchNormalization(name="spatial_bn0")(spatial)
    spatial = layers.Activation("gelu", name="spatial_act0")(spatial)
    spatial = layers.Dropout(0.20, name="spatial_drop0")(spatial)

    # AI help
    shortcut = spatial
    spatial = layers.Dense(128, use_bias=False, name="res_dense1")(spatial)
    spatial = layers.BatchNormalization(name="res_bn1")(spatial)
    spatial = layers.Activation("gelu", name="res_act1")(spatial)
    spatial = layers.Dropout(0.20, name="res_drop1")(spatial)
    spatial = layers.Dense(128, use_bias=False, name="res_dense2")(spatial)
    spatial = layers.BatchNormalization(name="res_bn2")(spatial)
    spatial = layers.Add(name="res_add")([spatial, shortcut])
    spatial_output = layers.Activation("gelu", name="spatial_out")(spatial)

    # Branch 2: Temporal Conv1D + Bidirectional GRU + Attention Pooling.
    # AI help
    temporal = layers.Conv1D(64, kernel_size=3, padding="same", use_bias=False, name="temp_conv1")(sequence_input)
    temporal = layers.BatchNormalization(name="temp_bn1")(temporal)
    temporal = layers.Activation("gelu", name="temp_act1")(temporal)
    temporal = layers.Dropout(0.15, name="temp_drop1")(temporal)
    temporal = layers.Bidirectional(
        layers.GRU(48, return_sequences=True, unroll=True),
        name="temp_bigru",
    )(temporal)
    temporal = layers.Dropout(0.15, name="temp_drop2")(temporal)
    temporal_output = TemporalAttentionPooling(hidden_units=32, name="temp_attention")(temporal)

    # Spatio-temporal fusion head.
    # AI help
    fused = layers.Concatenate(name="fusion_concat")([spatial_output, temporal_output])
    fused = layers.Dense(96, use_bias=False, name="fusion_dense")(fused)
    fused = layers.BatchNormalization(name="fusion_bn")(fused)
    fused = layers.Activation("gelu", name="fusion_act")(fused)
    fused = layers.Dropout(0.20, name="fusion_drop")(fused)
    outputs = layers.Dense(num_classes, activation="softmax", name="gesture_probs")(fused)

    # AI help
    return models.Model(inputs=sequence_input, outputs=outputs, name="Escape8AM_GestureNet")


# ZhuJunyu DSC2509069
class TFGestureClassifier:
    """Real-time TensorFlow spatio-temporal gesture classifier."""

    # ZhuJunyu DSC2509069
    CLASS_THRESHOLDS = {
        1: 0.52,  # STEER
        2: 0.48,  # JUMP (V sign)
        3: 0.48,  # SLIDE (Fist)
        4: 0.58,  # PAUSE (Open palm)
    }

    # ZhuJunyu DSC2509069
    def __init__(self, weights_path=GESTURE_WEIGHTS_PATH):
        self.recent_frames = []
        self.run_model = None
        self.ready = False
        self._load_weights(weights_path)

    # ZhuJunyu DSC2509069
    def _load_weights(self, weights_path):
        try:
            import tensorflow as tf
        except ImportError:
            return
        if not weights_path.is_file():
            return

        # ZhuJunyu DSC2509069
        try:
            model = build_gesture_model()
            weights = []
            with np.load(weights_path) as data:
                for index in range(len(model.weights)):
                    weights.append(data[f"w_{index}"])
            model.set_weights(weights)

            # ZhuJunyu DSC2509069
            def predict_batch(batch):
                return model(batch, training=False)

            # AI help
            input_spec = tf.TensorSpec((1, WINDOW_SIZE, FEATURE_DIM), tf.float32)
            compiled_predict = tf.function(predict_batch, input_signature=[input_spec])
            # Warm up TensorFlow before the first camera frame.
            compiled_predict(tf.zeros((1, WINDOW_SIZE, FEATURE_DIM), dtype=tf.float32))
            self.run_model = compiled_predict
            self.ready = True
        except Exception as error:
            print(f"Keras model load warning: {error}", flush=True)

    # ZhuJunyu DSC2509069
    def reset(self):
        self.recent_frames.clear()

    # AI help
    def predict(self, points):
        features = extract_hand_features(points)
        # Repeat the first frame to fill the window.
        if len(self.recent_frames) == 0:
            for _ in range(WINDOW_SIZE):
                self.recent_frames.append(features)
        else:
            self.recent_frames.append(features)
            if len(self.recent_frames) > WINDOW_SIZE:
                self.recent_frames.pop(0)

        # ZhuJunyu DSC2509069
        frames = np.stack(self.recent_frames, axis=0)
        model_input = np.expand_dims(frames, axis=0)
        model_input = model_input.astype(np.float32)  # (1, 4, 21)
        model_scores = self.run_model(model_input).numpy()[0]

        # ZhuJunyu DSC2509069
        rule_scores = _hand_rule_scores(features)
        final_scores = 0.65 * model_scores + 0.35 * rule_scores
        best_index = int(np.argmax(final_scores))
        label = CLASS_NAMES[best_index]
        confidence = float(final_scores[best_index])

        # ZhuJunyu DSC2509069
        threshold = self.CLASS_THRESHOLDS.get(best_index, 0.55)
        if confidence < threshold:
            return None, False, confidence

        # ZhuJunyu DSC2509069
        action = ACTIONS_BY_LABEL.get(label)
        steering = label == "STEER"
        return action, steering, confidence
