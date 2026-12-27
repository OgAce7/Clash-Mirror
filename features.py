"""MediaPipe features, including face_missing and a short window for motion."""

import time
import urllib.request
from collections import deque

import numpy as np

from config import ROOT

WINDOW_SIZE = 20  # frames, under 1 s at 25+ FPS
N_BLEND = 52
N_HAND = 21 * 3
# Per hand: shape, position relative to face, motion, missing flag, face-relative flag
HAND_SIZE = N_HAND + 2 + 4 + 2
SIDES = ("Left", "Right")
FEATURE_SIZE = N_BLEND + 1 + len(SIDES) * HAND_SIZE
BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "face_landmarker.task": BASE + "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": BASE + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}


def normalize_hand(hand):
    """Wrist at the origin, farthest landmark at distance 1."""
    rel = hand - hand[0]
    return (rel / max(np.linalg.norm(rel, axis=1).max(), 1e-6)).ravel()


def assign_hands(hands, sides):
    """Put up to two hands into fixed [Left, Right] slots."""
    slots = [None, None]
    for hand, side in zip(hands[:2], sides[:2]):
        index = SIDES.index(side) if side in SIDES else 0
        if slots[index] is not None:  # both reported as the same side
            index = 1 - index
        slots[index] = hand
    return slots


def motion_features(history):
    """Wrist movement over the window, in hand-size units."""
    points = np.array([p for p in history if p is not None])
    if len(points) < 3:
        return np.zeros(4)
    xy = points[:, :2] / np.median(points[:, 2])
    dx = np.diff(xy[:, 0])
    signs = np.sign(dx[np.abs(dx) > 0.05])  # ignore jitter
    turns = np.count_nonzero(np.diff(signs))
    return np.array([xy[:, 0].std(), xy[:, 1].std(),
                     np.abs(dx).mean(), turns / history.maxlen])


def hand_features(hand, face_center, face_width, history):
    """One hand slot. All zeros except hand_missing=1 if there is no hand."""
    if hand is None:
        history.append(None)
        out = np.zeros(HAND_SIZE)
        out[-2] = 1.0
        return out
    scale = max(np.linalg.norm(hand[9] - hand[0]), 1e-6)
    history.append((hand[0, 0], hand[0, 1], scale))
    relative, has_face = np.zeros(2), 0.0
    if face_center is not None:
        relative = (hand[9, :2] - face_center) / max(face_width, 1e-6)
        has_face = 1.0
    return np.concatenate([normalize_hand(hand), relative,
                           motion_features(history), [0.0, has_face]])


def build_vector(blend, hands, face_center, face_width, histories):
    """Fixed-length vector for one frame; updates both motion histories.

    blend: 52 scores or None. hands: [left, right], each a (21, 3) array in
    width-scaled image coordinates or None. face_center: (x, y) or None.
    """
    face = np.zeros(N_BLEND) if blend is None else np.asarray(blend)
    parts = [face, [float(blend is None)]]
    parts += [hand_features(h, face_center, face_width, hist)
              for h, hist in zip(hands, histories)]
    return np.concatenate(parts).astype(np.float32)


class Extractor:
    """Runs both landmarkers. Raises RuntimeError if models are unavailable."""

    def __init__(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            folder = ROOT / "models"
            folder.mkdir(exist_ok=True)
            for name, url in MODELS.items():
                if not (folder / name).exists():
                    print(f"Downloading {name}...")
                    part = folder / (name + ".part")
                    urllib.request.urlretrieve(url, part)
                    part.replace(folder / name)

            def options(name):
                return BaseOptions(model_asset_path=str(folder / name))

            self.face = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=options("face_landmarker.task"),
                    output_face_blendshapes=True,
                    running_mode=vision.RunningMode.VIDEO))
            self.hand = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=options("hand_landmarker.task"),
                    num_hands=2,
                    running_mode=vision.RunningMode.VIDEO))
            self.mp = mp
        except Exception as err:
            raise RuntimeError(f"Could not start MediaPipe: {err}") from err
        self.histories = [deque(maxlen=WINDOW_SIZE) for _ in SIDES]
        self.last_ms = -1

    def reset(self):
        for history in self.histories:
            history.clear()

    def __call__(self, frame):
        """Return (features, face_missing, any_hand_present) for a BGR frame."""
        height, width = frame.shape[:2]
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(frame[:, :, ::-1]))
        self.last_ms = max(int(time.monotonic() * 1000), self.last_ms + 1)
        face = self.face.detect_for_video(image, self.last_ms)
        hands = self.hand.detect_for_video(image, self.last_ms)

        # Scale y and x to the same units (multiples of frame width).
        scale = np.array([1.0, height / width, 1.0])

        def to_array(landmarks):
            return np.array([(p.x, p.y, p.z) for p in landmarks]) * scale

        blend = center = None
        face_width = 0.0
        if face.face_blendshapes and face.face_landmarks:
            blend = [c.score for c in face.face_blendshapes[0]]
            points = to_array(face.face_landmarks[0])[:, :2]
            center = points.mean(axis=0)
            face_width = np.ptp(points[:, 0])
        slots = assign_hands([to_array(h) for h in hands.hand_landmarks],
                             [c[0].category_name for c in hands.handedness])
        vector = build_vector(blend, slots, center, face_width, self.histories)
        return vector, blend is None, any(h is not None for h in slots)
