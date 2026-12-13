# ZhuJunyu DSC2509069
from math import exp, hypot

# ZhuJunyu DSC2509069
from .game import Action, PLAYER_LEFT, PLAYER_RIGHT
from .tf_gesture import FINGER_JOINTS, TFGestureClassifier


# ZhuJunyu DSC2509069
START_HOLD_SECONDS = 0.9
HOLD_SECONDS = {Action.JUMP: 0.0, Action.SLIDE: 0.0, Action.PAUSE: 0.22}
NEUTRAL_RELEASE = 0.065
MAX_FRAME_GAP = 0.18


# ZhuJunyu DSC2509069
def distance(a, b):
    # The tracker supplies coordinates normalized by image width and height.
    return hypot((a[0] - b[0]) * (4 / 3), a[1] - b[1])


# AI help
def classify(points):
    wrist = points[0]
    palm_size = max(0.025, distance(wrist, points[9]))
    extended = []
    for base, joint, tip in FINGER_JOINTS:
        straight = distance(points[tip], points[base]) > 1.35 * distance(points[joint], points[base])
        outward = distance(points[tip], wrist) > distance(points[joint], wrist) + 0.13 * palm_size
        extended.append(straight and outward)

    # AI help
    index_up, middle_up, ring_up, pinky_up = extended
    outer_fingers_folded = not ring_up and not pinky_up
    index_reach = distance(points[8], wrist) / palm_size
    thumb_spread = distance(points[4], points[5]) / palm_size
    thumb_tucked = thumb_spread < 0.63
    if all(extended) and thumb_spread > 0.35:
        return Action.PAUSE, False
    if not any(extended) and thumb_tucked and index_reach < 1.17:
        return Action.SLIDE, False
    is_v_sign = index_up and middle_up and outer_fingers_folded
    if is_v_sign and distance(points[8], points[12]) >= 0.26 * palm_size:
        return Action.JUMP, False
    steering = index_up and not middle_up and outer_fingers_folded
    return None, steering


# ZhuJunyu DSC2509069
class GestureInput:
    # ZhuJunyu DSC2509069
    def __init__(self, left=0.31, right=0.69):
        self.left = left
        self.right = right
        self.candidate = None
        self.candidate_since = 0.0
        self.latched = None
        self.neutral_since = None
        self.steering = False
        self.target = None
        self.last_seen = 0.0
        self.confidence = 0.0
        self.classifier = TFGestureClassifier()

    # ZhuJunyu DSC2509069
    def feed(self, points, now):
        self.steering = False
        if len(points) != 21:
            self.candidate = None
            if now - self.last_seen > 0.35:
                self.latched = None
                self.neutral_since = None
                self.classifier.reset()
            return None

        # AI help
        gap = now - self.last_seen
        if gap > MAX_FRAME_GAP:
            self.candidate = None
            self.neutral_since = None
            self.classifier.reset()
        self.last_seen = now
        if self.classifier.ready:
            action, self.steering, self.confidence = self.classifier.predict(points)
        else:
            action, self.steering = classify(points)
            self.confidence = 0.0
            if action is not None or self.steering:
                self.confidence = 1.0

        # ZhuJunyu DSC2509069
        if self.steering:
            self._update_target(points[8][0], gap)

        # ZhuJunyu DSC2509069
        if action is None:
            self.candidate = None
            if self.neutral_since is None:
                self.neutral_since = now
            # A brief release lets the same action trigger again.
            if now - self.neutral_since >= NEUTRAL_RELEASE:
                self.latched = None
            return None

        # ZhuJunyu DSC2509069
        self.neutral_since = None
        if action != self.candidate:
            self.candidate = action
            self.candidate_since = now
        held_for = now - self.candidate_since
        if action != self.latched and held_for >= HOLD_SECONDS[action]:
            self.latched = action
            return action
        return None

    # AI help
    def _update_target(self, finger_x, gap):
        fraction = (finger_x - self.left) / (self.right - self.left)
        fraction = max(0.0, min(1.0, fraction))
        position = PLAYER_LEFT + (PLAYER_RIGHT - PLAYER_LEFT) * fraction
        if self.target is None or gap > MAX_FRAME_GAP:
            self.target = position
            return

        # AI help
        delta = position - self.target
        if abs(delta) > 1.5:
            # Ignore small changes from tracking jitter.
            if abs(delta) < 22:
                smoothing = 0.032
            else:
                smoothing = 0.009
            self.target += delta * (1 - exp(-max(gap, 0.001) / smoothing))
