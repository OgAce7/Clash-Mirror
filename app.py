"""Live emote display. Press q or Esc to quit."""

import argparse
import sys

import joblib

import camera
from config import ROOT, load_emotes
from display import Animations, Smoother, SoundPlayer, overlay
from features import FEATURE_SIZE, Extractor


def load_model():
    try:
        model = joblib.load(ROOT / "models" / "classifier.joblib")
        if model.n_features_in_ != FEATURE_SIZE:
            raise ValueError("old feature format")
        return model
    except Exception as err:
        print(f"No classifier ({err}). Run collect.py, then train.py.")
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Live emote display.")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="below this confidence, show neutral")
    parser.add_argument("--min-show", type=float, default=1.0,
                        help="seconds an emote stays before it can change")
    args = parser.parse_args()
    emotes = load_emotes()
    known = {e.label for e in emotes}
    animations = Animations(emotes)
    player = SoundPlayer(emotes)
    model = load_model()
    smoother = Smoother(threshold=args.threshold, min_show=args.min_show)
    try:
        extract = Extractor()
    except RuntimeError as err:
        print(f"{err}\nShowing the webcam only.", file=sys.stderr)
        extract = None

    def on_frame(frame, _key):
        if extract is None:
            camera.text(frame, "MediaPipe unavailable", 1)
            return frame
        vector, face_missing, hand = extract(frame)
        if face_missing:
            camera.text(frame, "face missing", 2)
        if model is None:
            camera.text(frame, "no classifier", 1)
            return frame
        if face_missing and not hand:
            label = smoother.nothing_seen()
        else:
            label = smoother.update(model.classes_, model.predict_proba([vector])[0])
        if label not in known:  # class since removed from emotes.yaml
            label = "neutral"
        player.update(label)
        camera.text(frame, label, 1)
        image = animations.frame(label)
        if image is not None:
            overlay(frame, image)
        return frame

    return camera.run(on_frame)


if __name__ == "__main__":
    sys.exit(main())
