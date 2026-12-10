# Escape the 8 AM Class

A webcam-controlled 2D endless runner set on the **Xiamen University Malaysia (XMUM)** campus, powered by **MediaPipe Hand Landmarker** and a custom **TensorFlow / Keras dual-branch spatio-temporal neural network** for real-time hand gesture recognition.

---

## Storyline & Gameplay

1. **Opening Cutscene (`Scene.INTRO`)** — At `07:59`, Nai Wa sneaks up to the **A1-203** 8 AM classroom check-in kiosk, scans in, flashes the **Signed-in** attendance screen on the left, spins around, and sprints onto the XMUM red-brick walkway.
2. **Campus Run (`Scene.RUN`)** — Reach **Ling Yun 8 (凌云 8)** Dorm within **60 seconds** while the pace continuously accelerates up to `2.7x`:
   - **XMUM Herringbone Red-Brick Walkway** with clean stone curbs.
   - **30%–40% Red Bridge over the Lake** — seamlessly transitions onto a weathered dark-wood bridge with red railings over flowing muted-teal lake water, then reconnects back to the red-brick path.
   - **Obstacles & Campus Cats** — Dodge XMUM buildings (`A1`, `A2`, `A3` Library, `A4`, `A5`), jump over pop quiz papers, slide under 8 AM attendance banners, and pause for a 3-second petting scene whenever you encounter one of the eight campus cats.
3. **Crash Cutscene (`Scene.CRASH`)** — Tripping on an obstacle plays a packaged cartoonized tumble cutscene with synced BGM before transitioning to the attendance screen.
4. **Dorm Arrival & Twist Ending (`Scene.DORM_ARRIVAL` → `SUCCESS` → `ROLL_CALL` → `ABSENT`)** — Crossing the finish line plays an illustrated cutscene of Nai Wa running straight into **Ling Yun 8** Dorm. Just as the **Signed-in** card rises, the teacher calls roll (*"Where is Nai Wa?"*), flipping the card to **Absent** alongside a campus notice card and spoken voice warning:
   > **"Skip class now, fall behind somehow." (今日旷课，日后落伍)**

---

## TensorFlow / Keras Gesture Recognition Architecture

Instead of relying solely on hand-coded rules, live gesture classification is powered by **`Escape8AM_GestureNet`** ([escape8am/tf_gesture.py](escape8am/tf_gesture.py)), a **99,622-parameter** Keras Functional API model trained via [train_gesture_tf.py](train_gesture_tf.py):

- **21-D Domain-Invariant Kinematic Features**: Per-finger extension ratios, fingertip outward deltas, PIP joint bend cosines, normalized fingertip-to-wrist reaches, and inter-finger spread ratios (invariant to camera distance, hand scale, 2D rotation, and left/right mirroring).
- **4-Frame Temporal Sliding Window `(4, 21)`**:
  - **Spatial Branch**: `Dense(128) → BatchNorm → GELU → Dropout` + **Residual Skip Block** on the newest frame.
  - **Temporal Branch**: `Conv1D(64) → BatchNorm → GELU → Bidirectional(GRU(48))` + custom **`TemporalAttentionPooling`** layer.
  - **Fusion Head**: Concatenates spatial & temporal embeddings → `Dense(96) → Softmax(5)` (`NEUTRAL`, `STEER`, `JUMP`, `SLIDE`, `PAUSE`).
- **Real-Time Neuro-Symbolic Inference & Measured Overhead**:
  - Compiled `@tf.function` graph fused with a domain-invariant kinematic prior (`0.65 * TF + 0.35 * Prior`, with automatic rule fallback if TensorFlow or warmup fails).
  - **Inference benchmark before HaGRID retraining (macOS 15.7.3, Apple Silicon arm64, Python 3.11.15, TF 2.16.2, post-warmup)**:
    - Model forward pass (500 calls): **mean `0.23 ms/frame`** (`p95 = 0.38 ms`).
    - Headless render + gesture loop (300 frames, `1120×720` bridge scene): **`0.75 ms/frame`** with TensorFlow vs **`0.47 ms/frame`** with rule fallback (`+0.28 ms/frame`, well under the `16.67 ms` 60 FPS frame budget).
  - **End-to-end player response**: Actual hand-to-screen latency additionally includes webcam capture, MediaPipe Hand Landmarker tracking (capped at `35 Hz`), and the `60 FPS` display loop. `JUMP` and `SLIDE` trigger on the first confident classified frame (`HOLD_SECONDS = 0.0`), while `PAUSE` intentionally requires `0.22 s` continuous open-palm hold to prevent accidental pauses.

### Training Data

The training script uses labeled hands from [Christian Mills's HaGRID Sample 30k 384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p), a 31,833-photo subset of [HaGRID](https://github.com/hukenovs/hagrid) listed as CC BY-SA 4.0. It reads the ZIP's JPEGs and JSON annotations, including the hand bounding boxes and the anonymized `user_id`.

| HaGRID hand label | GestureNet class |
| --- | --- |
| `no_gesture` | `NEUTRAL` |
| `one` | `STEER` |
| `peace` | `JUMP` |
| `fist` | `SLIDE` |
| `palm` | `PAUSE` |

`no_gesture` marks a visible idle hand, usually next to a different hand performing a labeled gesture. The script crops the box for each target hand and uses the game's MediaPipe Hand Landmarker model to find its 21 landmarks. It keeps a detection only when it matches the annotated box. A missing hand is handled by the game's tracking logic.

The split is 70% training, 15% validation and 15% test by `user_id` (seed 42), before augmentation. All hands from the same photo stay together. Each detected hand goes through `extract_hand_features()`, and its feature vector is repeated four times. Each training hand also gets one sequence with small landmark jitter per frame. Validation and test use repeated frames from the original photos.

### Model Evaluation

Training used the existing Keras model with AdamW, early stopping and class weights to balance the more numerous idle-hand samples. The fit used 12,602 sequences: 6,301 repeated-frame originals and 6,301 jittered copies. Early stopping ran for 9 epochs and restored epoch 3, which had the lowest validation loss.

| Split | People retained | Photos retained | Hand sequences evaluated | Model accuracy |
| --- | ---: | ---: | ---: | ---: |
| Training | 2,423 | 5,832 | 6,301 | 97.03% |
| Validation | 519 | 1,346 | 1,447 | 95.99% |
| Test | 533 | 1,226 | 1,296 | 96.06% (1,245/1,296) |

The table and confusion matrix use unaugmented photo sequences and the model's top class. With the game's rule blend and confidence thresholds applied, the new weights classified 1,244/1,296 (95.99%) correctly on the same held-out hands. The previous weights trained on synthetic data scored 781/1,296 (60.26%) under the same replay conditions.

These four-frame sequences come from real still photos. They do not measure live video, motion between poses or webcam accuracy. MediaPipe retained 9,044 of 14,103 labeled boxes, including 896 of 1,734 fist boxes and 3,640 of 7,052 idle-hand boxes. The scores therefore apply to successfully extracted hands. On the test split, the model misclassified 18 of 496 detected idle hands as `SLIDE`.

| Training & Validation Curves | Held-Out Test Confusion Matrix |
| :---: | :---: |
| ![Training Curves](reports/training_curves.png) | ![Confusion Matrix](reports/confusion_matrix.png) |

---

## Hand Controls

| Gesture | Action |
| --- | --- |
| **Index finger** | Hold to start from title screen / steer smoothly left & right |
| **V sign (index + middle)** | Jump over pop quiz papers |
| **Closed fist** | Slide under 8 AM attendance banners |
| **Open palm** | Pause, resume, or restart from the ending screen |

---

## Quick Start

### macOS (macOS 13+, Apple Silicon or Intel)
Install [64-bit Python 3.11](https://www.python.org/downloads/macos/), open Terminal in the project folder, and run:

```bash
bash Play.command
```

On the first run, the launcher sets up `.venv-macos`, installs `requirements.txt`, and launches the game. Allow camera access when prompted (or enable Terminal under **System Settings → Privacy & Security → Camera**).

### Windows (64-bit Windows 10 / 11)

1. **Download the project**: Click **Code → Download ZIP** on GitHub and extract the folder (or run `git clone https://github.com/WWWwww-HHHhhh/Escape_8_a.m._classes.git`).
2. **One-click setup**: Make sure you are connected to the internet, then double-click **`Install.cmd`**.
   - It automatically checks for **64-bit Python 3.11** (and installs Python 3.11.9 for your user if missing), creates a local `.venv` environment, installs all packages in `requirements.txt` (including `tensorflow==2.16.2`, ~300 MB — please allow 1–2 minutes on the first run), and verifies the hand model.
3. **Play the game**: Once `Install.cmd` prints `Installation complete.`, double-click **`Play.cmd`** to launch the game.
4. **Camera access**: Allow webcam access if Windows prompts you. If the camera does not open, enable desktop app camera access under **Settings → Privacy & security → Camera**, then relaunch `Play.cmd`.

### Retraining the TensorFlow Model
Place the [HaGRID ZIP from the dataset revision used here](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/40b00da827c57b98efb5bc73f5abf49307c713d4/hagrid-sample-30k-384p.zip) in `.cache/hagrid-sample-30k-384p.zip`. Leave the ZIP intact. The first run caches the detected landmarks and splits in `.cache/hagrid_30k_landmarks_v1.npz`. Later runs can use that cache without the ZIP. The script saves `models/gesture_net.weights.npz` and the plots in `reports/`.

- **macOS**:
  ```bash
  .venv-macos/bin/python train_gesture_tf.py
  ```
- **Windows** (Command Prompt / PowerShell in the project folder):
  ```bat
  .venv\Scripts\python.exe train_gesture_tf.py
  ```

---

## Project Structure

```text
Escape_8_a.m._classes/
├── main.py                      # Game window, main loop, and camera/gesture integration
├── train_gesture_tf.py          # TensorFlow/Keras training, evaluation, and plot generation
├── Play.command                 # macOS launcher & environment bootstrap
├── Install.cmd / Play.cmd       # Windows installer & launcher
├── requirements.txt             # Python 3.11 dependencies (Pygame, OpenCV, MediaPipe, TensorFlow)
├── escape8am/
│   ├── tf_gesture.py            # Dual-branch Residual MLP + Conv1D-BiGRU-Attention model & inference
│   ├── gestures.py              # Gesture state machine, steering smoothing, and TF classifier wrapper
│   ├── hand_tracking.py         # Threaded webcam capture and MediaPipe Hand Landmarker
│   ├── game.py                  # Core game loop state machine, bridge coordinates, collisions, timers
│   ├── presentation.py          # XMUM road, red bridge + lake, intro/crash/dorm cutscenes, HUD
│   ├── character.py             # High-res BackRig (arm-swing run, 3-phase jump, slide) & turn sprites
│   ├── attendance_art.py        # Signed-in / Absent attendance card rendering
│   ├── campus_cats.py           # Campus cat definitions and encounter deck
│   ├── cat_art.py               # Cat sprites and petting animation
│   ├── sound.py                 # Sound effects, roll-call voice, crash BGM, and warning voice
│   └── paths.py                 # Project asset and model path resolution
├── models/
│   ├── hand_landmarker.task     # MediaPipe pretrained Hand Landmarker
│   └── gesture_net.weights.npz  # Trained Escape8AM_GestureNet TensorFlow weights
├── reports/
│   ├── training_curves.png      # Loss & Accuracy training curves
│   └── confusion_matrix.png     # Test-set confusion matrix
└── assets/                      # Campus art, road/bridge tiles, dorm illustration, crash frames, audio
```
