"""Record short bursts of features (never images).

Usage: python collect.py [person_id]     (default: me)
Press a class key to record one burst. q or Esc quits.
"""

import argparse
import re
import sys
import time

import numpy as np

import camera
from config import ROOT, load_emotes
from features import WINDOW_SIZE, Extractor

KEYS = "1234567890abcdefghijklmnoprstuvwxyz"  # no q: it quits
COUNTDOWN = 1.5  # seconds to get into the pose
BURST_FRAMES = 30


def person_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise argparse.ArgumentTypeError("use letters, digits, - or _")
    return value


class Recorder:
    """Burst state and storage. Each finished burst is saved immediately."""

    def __init__(self, person, folder, clock=time.monotonic):
        self.person, self.folder, self.clock = person, folder, clock
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 10**6:06d}"
        self.path = folder / f"{person}_{stamp}.npz"
        self.prefix = f"{person}-{stamp}"
        self.x, self.y, self.burst = [], [], []
        self.label, self.count = None, 0

    def start(self, label):
        """Begin a burst. Return False if one is already running."""
        if self.label:
            return False
        self.label, self.started = label, self.clock()
        self.waited, self.frames = 0, []
        self.seen = 0
        return True

    def add(self, vector, visible):
        """Feed one frame; frames with no face and no hand are not kept."""
        if not self.label:
            return
        self.waited += 1
        # The countdown also fills the motion window.
        if self.waited <= WINDOW_SIZE or self.clock() - self.started < COUNTDOWN:
            return
        self.seen += 1
        if visible:
            self.frames.append(vector)
        if self.seen >= BURST_FRAMES:
            self._finish()

    def _finish(self):
        if self.frames:
            self.count += 1
            n = len(self.frames)
            self.x += self.frames
            self.y += [self.label] * n
            self.burst += [f"{self.prefix}-{self.count}"] * n
            self.folder.mkdir(exist_ok=True)
            np.savez_compressed(
                self.path, x=np.stack(self.x), y=np.array(self.y),
                person=np.array([self.person] * len(self.y)),
                burst=np.array(self.burst))
        self.label = None

    def bursts(self, label):
        return len({b for b, y in zip(self.burst, self.y) if y == label})


def main() -> int:
    parser = argparse.ArgumentParser(description="Record emote samples.")
    parser.add_argument("person", nargs="?", default="me", type=person_id)
    args = parser.parse_args()
    labels = [e.label for e in load_emotes()]
    keys = dict(zip(KEYS, labels))
    if len(labels) > len(keys):
        print("Too many classes for the keyboard.", file=sys.stderr)
        return 1
    try:
        extract = Extractor()
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return 1
    recorder = Recorder(args.person, ROOT / "data")

    def on_frame(frame, key):
        label = keys.get(chr(key)) if 0 <= key < 128 else None
        if label and recorder.start(label):
            extract.reset()
        vector, face_missing, hand = extract(frame)
        recorder.add(vector, not face_missing or hand)
        for i, (k, name) in enumerate(keys.items()):
            camera.text(frame, f"{k}: {name} ({recorder.bursts(name)})", i + 2)
        if recorder.label:
            waiting = recorder.seen == 0
            camera.text(frame, f"{'get ready' if waiting else 'REC'}: {recorder.label}", 1)
        elif face_missing:
            camera.text(frame, "face missing", 1)
        return frame

    result = camera.run(on_frame)
    if recorder.x:
        print(f"Saved {len(recorder.x)} samples to {recorder.path}")
    return result


if __name__ == "__main__":
    sys.exit(main())
