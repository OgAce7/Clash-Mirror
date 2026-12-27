"""Shared webcam loop."""

import sys
import time

import cv2

WINDOW = "clash-mirror"


def text(frame, message, line=0):
    origin = (10, 30 + 30 * line)
    cv2.putText(frame, message, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, message, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def run(on_frame) -> int:
    """Call on_frame(frame, key) per frame; it returns the image to show."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam.", file=sys.stderr)
        cap.release()
        return 1
    fps, latency, last, key = 0.0, None, time.perf_counter(), -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame.", file=sys.stderr)
                return 1
            captured = time.perf_counter()
            view = on_frame(cv2.flip(frame, 1), key)
            now = time.perf_counter()
            instant = 1.0 / max(now - last, 1e-6)
            last = now
            fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant
            ms = (now - captured) * 1000
            latency = ms if latency is None else 0.9 * latency + 0.1 * ms
            text(view, f"FPS: {fps:.1f}  latency: {latency:.0f} ms")
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()
