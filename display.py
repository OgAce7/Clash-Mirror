"""Smoothing, emote images and sounds. Missing files are tolerated."""

import time
from PIL import Image, ImageSequence
import cv2
import numpy as np


class Smoother:
    """Smooth probabilities, fall back when unsure, and debounce changes."""

    def __init__(self, alpha=0.3, threshold=0.6, hold=4, fallback="neutral", min_show=0.0):
        self.min_show, self.changed_at = min_show, float("-inf")
        self.alpha, self.threshold, self.hold = alpha, threshold, hold
        self.fallback = fallback
        self.average, self.current = None, fallback
        self.candidate, self.count = fallback, 0

    def update(self, labels, probabilities):
        """Feed one frame's probabilities and return the emote to show."""
        p = np.asarray(probabilities, float)
        if self.average is None:
            self.average = np.zeros_like(p)
        self.average = (1 - self.alpha) * self.average + self.alpha * p
        best = int(self.average.argmax())
        sure = self.average[best] >= self.threshold
        return self._propose(str(labels[best]) if sure else self.fallback)

    def nothing_seen(self):
        """No face and no hand: forget old probabilities, head to fallback."""
        self.average = None
        return self._propose(self.fallback)

    def _propose(self, label):
    # A new emote must win `hold` frames in a row before it is shown.
        if label != self.candidate:
            self.candidate, self.count = label, 0
        self.count += 1
        if self.count >= self.hold and label != self.current:
            now = time.monotonic()
            if now - self.changed_at >= self.min_show:
                self.current, self.changed_at = label, now
        return self.current


class SoundPlayer:
    """Play once when the emote changes, respecting each cooldown."""

    def __init__(self, emotes, clock=time.monotonic):
        self.emotes = {e.label: e for e in emotes}
        self.clock = clock
        self.current, self.played_at, self.sounds = None, {}, {}
        try:
            import pygame
            pygame.mixer.init()
        except Exception as err:
            print(f"Sound disabled: {err}")
            return
        for e in emotes:
            if e.sound and e.sound.is_file():
                try:
                    self.sounds[e.label] = pygame.mixer.Sound(str(e.sound))
                except Exception as err:
                    print(f"Cannot load {e.sound.name}: {err}")

    def update(self, label):
        """Return True if this is a change that should make a sound."""
        if label == self.current:
            return False
        self.current = label
        if label not in self.emotes:
            return False
        now = self.clock()
        last = self.played_at.get(label)
        if last is not None and now - last < self.emotes[label].cooldown:
            return False
        self.played_at[label] = now
        if label in self.sounds:
            self.sounds[label].play()
        return True


class Animations:
    """GIF or still images per emote. Missing or broken files are skipped."""

    def __init__(self, emotes, size=200, clock=time.monotonic):
        self.clock = clock
        self.label, self.started = None, 0.0
        self.clips = {}
        for e in emotes:
            if not (e.image and e.image.is_file()):
                continue
            try:
                frames, ends, total = [], [], 0.0
                with Image.open(e.image) as image:
                    for part in ImageSequence.Iterator(image):
                        rgba = part.convert("RGBA").resize((size, size))
                        frames.append(cv2.cvtColor(np.array(rgba), cv2.COLOR_RGBA2BGRA))
                        total += (part.info.get("duration") or 100) / 1000
                        ends.append(total)
                self.clips[e.label] = (frames, ends)
            except Exception as err:
                print(f"Cannot load {e.image.name}: {err}")

    def frame(self, label):
        """Current frame for label, or None. Restarts when the label changes."""
        now = self.clock()
        if label != self.label:
            self.label, self.started = label, now
        if label not in self.clips:
            return None
        frames, ends = self.clips[label]
        elapsed = (now - self.started) % ends[-1]
        return frames[int(np.searchsorted(ends, elapsed, side="right"))]


def overlay(frame, image):
    """Blend a BGRA image into the bottom-right corner."""
    h = min(image.shape[0], frame.shape[0])
    w = min(image.shape[1], frame.shape[1])
    part = image[:h, :w]
    alpha = part[:, :, 3:] / 255.0
    frame[-h:, -w:] = (part[:, :, :3] * alpha + frame[-h:, -w:] * (1 - alpha)).astype(np.uint8)