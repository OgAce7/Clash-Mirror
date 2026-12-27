from collections import deque
from types import SimpleNamespace as NS

import numpy as np
import pytest

import features as f


def histories():
    return [deque(maxlen=f.WINDOW_SIZE) for _ in f.SIDES]


def make_hand(seed=0):
    return np.random.default_rng(seed).random((21, 3)) * 0.2


def slot(vector, i):
    start = f.N_BLEND + 1 + i * f.HAND_SIZE
    return vector[start:start + f.HAND_SIZE]


@pytest.mark.parametrize("blend", [None, np.ones(f.N_BLEND)])
@pytest.mark.parametrize("hands", [[None, None], [make_hand(), None],
                                   [None, make_hand()], [make_hand(), make_hand(1)]])
def test_fixed_length_and_flags(blend, hands):
    v = f.build_vector(blend, hands, None, 0, histories())
    assert v.shape == (f.FEATURE_SIZE,) and np.isfinite(v).all()
    assert v[f.N_BLEND] == (blend is None)
    for i, hand in enumerate(hands):
        assert slot(v, i)[-2] == (hand is None)
        if hand is None:
            assert np.count_nonzero(slot(v, i)) == 1  # only the flag


def test_position_and_scale_invariance():
    def run(scale, shift):
        hist = histories()
        for step in range(10):
            hand = make_hand() + [0.02 * (step % 3), 0, 0]
            center = np.array([0.5, 0.3]) * scale + shift[:2]
            v = f.build_vector(None, [hand * scale + shift, None],
                               center, 0.2 * scale, hist)
        return v

    np.testing.assert_allclose(run(1.0, np.zeros(3)),
                               run(2.5, np.array([0.3, -0.1, 0.0])), atol=1e-5)


def test_assign_hands():
    a, b = make_hand(), make_hand(1)
    assert f.assign_hands([], []) == [None, None]
    left, right = f.assign_hands([a, b], ["Right", "Left"])
    assert left is b and right is a
    left, right = f.assign_hands([a, b], ["Right", "Right"])
    assert left is b and right is a


def test_wave_motion():
    hist = histories()
    for step in range(f.WINDOW_SIZE):
        hand = make_hand() + [0.1 * (step % 4 < 2), 0, 0]
        v = f.build_vector(None, [hand, None], None, 0, hist)
    motion = slot(v, 0)[f.N_HAND + 2:f.N_HAND + 6]
    assert motion[0] > 0 and motion[3] > 0


def test_extractor_with_fake_detectors():
    """Checks the MediaPipe result handling without model files."""
    points = [NS(x=x, y=y, z=z) for x, y, z in make_hand()]
    face = NS(face_blendshapes=[[NS(score=0.5)] * f.N_BLEND], face_landmarks=[points])
    hands = NS(hand_landmarks=[points, points],
               handedness=[[NS(category_name="Left")], [NS(category_name="Right")]])
    extract = f.Extractor.__new__(f.Extractor)
    extract.mp = NS(Image=lambda **kw: None, ImageFormat=NS(SRGB=0))
    extract.face = NS(detect_for_video=lambda *a: face)
    extract.hand = NS(detect_for_video=lambda *a: hands)
    extract.histories, extract.last_ms = histories(), -1
    v, face_missing, any_hand = extract(np.zeros((480, 640, 3), np.uint8))
    assert v.shape == (f.FEATURE_SIZE,) and not face_missing and any_hand
    assert slot(v, 0)[-2] == 0 and slot(v, 1)[-2] == 0
