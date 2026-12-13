# ZhuJunyu DSC2509069
import json
import math
from pathlib import PurePosixPath
from zipfile import ZipFile
# ZhuJunyu DSC2509069
import cv2
import matplotlib
import mediapipe as mp
import numpy as np
import tensorflow as tf
# ZhuJunyu DSC2509069
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# ZhuJunyu DSC2509069
from escape8am.paths import MODEL_PATH, PROJECT_DIR
from escape8am.tf_gesture import (
    CLASS_NAMES,
    GESTURE_WEIGHTS_PATH,
    NUM_CLASSES,
    WINDOW_SIZE,
    build_gesture_model,
    extract_hand_features,
)
# ZhuJunyu DSC2509069
CACHE_DIR = PROJECT_DIR / ".cache"
DATASET_PATH = CACHE_DIR / "hagrid-sample-30k-384p.zip"
LANDMARK_CACHE = CACHE_DIR / "hagrid_30k_landmarks_v1.npz"
# ZhuJunyu DSC2509069
REPORTS_DIR = PROJECT_DIR / "reports"
LABELS = {"no_gesture": "NEUTRAL", "one": "STEER", "peace": "JUMP", "fist": "SLIDE", "palm": "PAUSE"}
SPLIT_NAMES = ("train", "validation", "test")
SEED = 42


# ZhuJunyu DSC2509069
def read_samples(archive):
    images_by_folder = {}
    for name in sorted(archive.namelist()):
        if name.endswith(".jpg"):
            path = PurePosixPath(name)
            images_by_folder.setdefault(path.parent, []).append(path)

    # AI help
    samples = []
    for folder, images in images_by_folder.items():
        category = folder.name.removeprefix("train_val_")
        annotation_path = folder.parent.parent / "ann_train_val" / f"{category}.json"
        annotations = json.loads(archive.read(annotation_path.as_posix()))
        for image in images:
            row = annotations[image.stem]
            boxes = []
            for label, box in zip(row["labels"], row["bboxes"], strict=True):
                if label in LABELS:
                    boxes.append((CLASS_NAMES.index(LABELS[label]), box))
            if boxes:
                samples.append((image.as_posix(), row["user_id"], boxes))
    return samples


# AI help
def split_by_person(samples):
    people = sorted({person for _, person, _ in samples})
    np.random.default_rng(SEED).shuffle(people)
    train_end = int(0.70 * len(people))
    val_end = int(0.85 * len(people))
    split_by_id = {}
    for split, group in enumerate((people[:train_end], people[train_end:val_end], people[val_end:])):
        for person in group:
            split_by_id[person] = split
    return split_by_id


# AI help
def detect_hand(detector, image, box):
    height, width = image.shape[:2]
    x, y, box_width, box_height = box
    left = max(0, int((x - 0.2 * box_width) * width))
    top = max(0, int((y - 0.2 * box_height) * height))
    right = min(width, math.ceil((x + 1.2 * box_width) * width))
    bottom = min(height, math.ceil((y + 1.2 * box_height) * height))
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return None

    # ZhuJunyu DSC2509069
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    hands = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).hand_landmarks
    if not hands or len(hands[0]) != 21:
        return None

    # Check that the detected hand is the one inside the annotated box.
    # AI help
    hand = hands[0]
    center_x = (left + hand[9].x * crop.shape[1]) / width
    center_y = (top + hand[9].y * crop.shape[0]) / height
    if not (x <= center_x <= x + box_width and y <= center_y <= y + box_height):
        return None

    # Match the 4:3 coordinate scale expected by extract_hand_features.
    # ZhuJunyu DSC2509069
    points = []
    for landmark in hand:
        px = left + landmark.x * crop.shape[1]
        py = top + landmark.y * crop.shape[0]
        points.append((px / (height * 4 / 3), py / height))
    return points


# ZhuJunyu DSC2509069
def load_landmarks(dataset_path):
    if LANDMARK_CACHE.is_file():
        print(f"Loading landmark cache: {LANDMARK_CACHE}", flush=True)
        with np.load(LANDMARK_CACHE) as data:
            return dict(data)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Download the HaGRID ZIP from the README and put it here: {dataset_path}")

    # AI help
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        num_hands=1,
        min_hand_detection_confidence=0.50,
        min_hand_presence_confidence=0.48,
    )
    points, labels, splits, image_ids, person_ids = [], [], [], [], []
    candidates = np.zeros((len(SPLIT_NAMES), NUM_CLASSES), dtype=int)
    with ZipFile(dataset_path) as archive, vision.HandLandmarker.create_from_options(options) as detector:
        samples = read_samples(archive)
        split_by_id = split_by_person(samples)
        print(f"Checking hand boxes in {len(samples)} photos from {len(split_by_id)} people.", flush=True)
        for index, (image_name, person, boxes) in enumerate(samples, start=1):
            split = split_by_id[person]
            jpeg = np.frombuffer(archive.read(image_name), dtype=np.uint8)
            image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            for label, box in boxes:
                candidates[split, label] += 1
                hand = detect_hand(detector, image, box) if image is not None else None
                if hand is not None:
                    points.append(hand)
                    labels.append(label)
                    splits.append(split)
                    image_ids.append(PurePosixPath(image_name).stem)
                    person_ids.append(person)
            if index % 1000 == 0 or index == len(samples):
                print(f"  Photos: {index}/{len(samples)} | Detected hands: {len(points)}", flush=True)

    # ZhuJunyu DSC2509069
    data = {
        "points": np.array(points, dtype=np.float32), "labels": np.array(labels),
        "splits": np.array(splits), "images": np.array(image_ids), "people": np.array(person_ids),
        "candidates": candidates,
    }
    LANDMARK_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pending = LANDMARK_CACHE.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **data)
    pending.replace(LANDMARK_CACHE)
    return data


# ZhuJunyu DSC2509069
def make_sequences(landmarks, augment=False):
    """Build four-frame sequences from still photos."""
    # AI help
    rng = np.random.default_rng(SEED)
    sequences = []
    for points in landmarks:
        if augment:
            palm_size = np.linalg.norm(points[9] - points[0])
            noise = rng.normal(0, 0.01 * palm_size, size=(WINDOW_SIZE, 21, 2))
            frames = points + noise
            sequence = []
            for frame in frames:
                sequence.append(extract_hand_features(frame))
        else:
            features = extract_hand_features(points)
            sequence = [features] * WINDOW_SIZE
        sequences.append(sequence)
    return np.array(sequences, dtype=np.float32)


# AI help
def save_plots(history, cm):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        ax.plot(epochs, history[metric], label="Train", linewidth=2)
        ax.plot(epochs, history[f"val_{metric}"], label="Validation", linewidth=2)
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("GestureNet training on HaGRID photo sequences")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png")
    plt.close(fig)

    # AI help
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=140)
    heatmap = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=25)
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
    ax.set(xlabel="Predicted gesture", ylabel="Annotated gesture", title="HaGRID held-out photos (model only)")
    for row in range(NUM_CLASSES):
        for col in range(NUM_CLASSES):
            count = cm[row, col]
            color = "white" if count > cm.max() / 2 else "black"
            ax.text(col, row, str(count), ha="center", va="center", color=color)
    fig.colorbar(heatmap, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png")
    plt.close(fig)


# AI help
def train_model(data, epochs):
    tf.keras.utils.set_random_seed(SEED)
    datasets = []
    for split, name in enumerate(SPLIT_NAMES):
        selected = data["splits"] == split
        points, labels = data["points"][selected], data["labels"][selected]
        counts = np.bincount(labels, minlength=NUM_CLASSES)
        if not counts.all():
            raise ValueError(f"{name} is missing a gesture class.")
        image_count = len(set(data["images"][selected]))
        people_count = len(set(data["people"][selected]))
        print(f"{name}: {len(labels)} hands in {image_count} photos from {people_count} people", flush=True)
        print(f"  Detected per class: {counts.tolist()} of {data['candidates'][split].tolist()}", flush=True)
        datasets.append((make_sequences(points), tf.keras.utils.to_categorical(labels, NUM_CLASSES)))

    # ZhuJunyu DSC2509069
    X_train, y_train = datasets[0]
    X_val, y_val = datasets[1]
    X_test, y_test = datasets[2]
    augmented = make_sequences(data["points"][data["splits"] == 0], augment=True)
    X_fit = np.concatenate((X_train, augmented))
    y_fit = np.concatenate((y_train, y_train))
    print(f"Fit uses {len(X_fit)} sequences, including {len(augmented)} jittered copies.", flush=True)

    # AI help
    model = build_gesture_model()
    batch_size = 64
    lr = tf.keras.optimizers.schedules.CosineDecay(
        2.2e-3, decay_steps=epochs * math.ceil(len(X_fit) / batch_size), alpha=0.05,
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    # Balance the loss because HaGRID contains more idle hands.
    class_weights = {}
    for label in range(NUM_CLASSES):
        class_weights[label] = len(y_fit) / (NUM_CLASSES * float(y_fit[:, label].sum()))
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    history = model.fit(
        X_fit, y_fit, validation_data=(X_val, y_val), batch_size=batch_size,
        epochs=epochs, class_weight=class_weights, callbacks=[stop], verbose=2,
    )

    # ZhuJunyu DSC2509069
    for name, (X, y) in zip(SPLIT_NAMES, datasets):
        loss, accuracy = model.evaluate(X, y, batch_size=batch_size, verbose=0)
        print(f"{name}: loss={loss:.4f}, accuracy={accuracy:.4%} on {len(X)} unaugmented sequences", flush=True)
    predicted = model.predict(X_test, batch_size=batch_size, verbose=0).argmax(axis=1)
    cm = tf.math.confusion_matrix(y_test.argmax(axis=1), predicted, num_classes=NUM_CLASSES).numpy()
    print(f"Test matrix in {CLASS_NAMES} order:\n{cm}", flush=True)

    # ZhuJunyu DSC2509069
    weights = {}
    for index, value in enumerate(model.get_weights()):
        weights[f"w_{index}"] = value
    pending = GESTURE_WEIGHTS_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **weights)
    save_plots(history.history, cm)
    pending.replace(GESTURE_WEIGHTS_PATH)


# ZhuJunyu DSC2509069
def main():
    train_model(load_landmarks(DATASET_PATH), epochs=26)


# ZhuJunyu DSC2509069
if __name__ == "__main__":
    main()
