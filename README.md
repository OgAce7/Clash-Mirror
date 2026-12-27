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
needs internet. Put images/gifs and the audio files in `<label>.png`/`<label>.gif` and `<label>.wav` format in `assets/`.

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

## Results

Measured with `python train.py --within-person`: one person, holding out whole
bursts, 2118 test frames. This is not leave-one-person-out and likely
overstates live accuracy.

| Model | Macro-F1 |
|---|---|
| Logistic regression (saved) | 0.668 |
| Small MLP (did not converge in 500 iterations) | 0.647 |

Share of each class's frames predicted correctly (logistic regression):

| Class | Correct | Most often mistaken for |
|---|---|---|
| laugh | 84% | thumbs_up |
| thumbs_up | 84% | wave |
| wow | 81% | wink |
| angry | 77% | yawn |
| yawn | 72% | angry |
| ashamed | 69% | cry |
| thinking | 63% | cry |
| wave | 60% | thumbs_up |
| cry | 59% | ashamed |
| wink | 27% | angry |

Wink is the weakest class: it is recognised less than a third of the time.

## Screenshots

| Thinking | Thumbs up | Wave |
|---|---|---|
| ![thinking](results/thinking.png) | ![Thumbs up](results/thumbs_up.png) | ![Wave](results/wave.png) |

## Limitations

- Trained and evaluated on one person only. Accuracy on other people has not
  been measured.
- The evaluation holds out bursts, not people, so live accuracy is likely lower.
- Wink is unreliable (27% correct) and is often mistaken for angry, among
  other classes.
- Other common mix-ups: cry with ashamed, thinking with cry, and wave with
  thumbs_up.
- Changes in lighting, camera angle or distance may reduce accuracy.
- Only one face is used.
- Smoothing and the minimum display time reduce flicker but delay changes.
- Model files downloaded on first run need an internet connection.
- No landmark debug overlay.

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
