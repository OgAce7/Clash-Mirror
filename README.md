# Clash Mirror

Shows an emote and plays a sound that matches your face or hand gesture, live
from a webcam.

Classes: neutral, laugh, cry, angry, yawn, thumbs_up, wow, wink, thinking, wave.

## Setup

Needs a webcam and Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the two MediaPipe model files into `models/`, so it
needs internet. Optionally put `<label>.png` and `<label>.wav` in `assets/`.

```
python collect.py                  # one key per class records a burst
python train.py --within-person    # one person; plain train.py for two or more
python app.py                      # --threshold 0.6 by default
```

Record at least two bursts of every class (4-5 is better). `q` or Esc quits.

## Pipeline

1. **Webcam**: OpenCV capture, mirrored.
2. **Features**: MediaPipe face blendshapes and both hands' landmarks, plus hand
   position relative to the face, wrist motion over 20 frames, and flags for a
   missing face or hand. No images are saved.
3. **Classifier**: logistic regression and a small MLP are compared by macro-F1;
   the better one is saved.
4. **Smoothing**: averaged probabilities, a confidence threshold that falls back
   to neutral, and a new emote must win 4 frames in a row.
5. **Output**: emote image, a sound when the emote changes, FPS and latency.

## Results

**Not measured yet.** No real webcam data has been recorded, so there is no
macro-F1, confusion matrix, FPS or latency to report. The automated tests use
synthetic data and say nothing about accuracy.

After running `train.py`, paste its output here and note the number of people
and bursts, and whether it was leave-one-person-out or `--within-person`.

## Limitations

- Not yet run with a real camera or the real MediaPipe models.
- Training on one person will probably not carry over to other people.
- `--within-person` holds out bursts, not people, so it likely overstates
  accuracy. Without it, one person gets a model but no score.
- Possible confusions: laugh, yawn and wow; acted cry and angry.
- One face is used, and lighting, camera angle and occlusion may affect results.
- The latency shown excludes camera and screen delay and smoothing lag.
- No landmark debug overlay yet.
- Only load classifier files you trained yourself: joblib files can run code.

## Tests

```
pip install -r requirements-dev.txt
pytest
```

## Credits

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Google): face and
  hand landmark models
- [OpenCV](https://opencv.org), [NumPy](https://numpy.org),
  [scikit-learn](https://scikit-learn.org), [joblib](https://joblib.readthedocs.io),
  [PyYAML](https://pyyaml.org), [pygame-ce](https://pyga.me)
- Inspired by Clash Royale emotes. This is an unofficial fan project, not
  affiliated with or endorsed by Supercell. 
