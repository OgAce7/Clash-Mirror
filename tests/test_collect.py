import numpy as np

import collect


def record(recorder, label, now, visible=True):
    assert recorder.start(label)
    assert not recorder.start(label)  # one burst at a time
    while recorder.label:
        now[0] += 0.1
        recorder.add(np.zeros(3, np.float32), visible)


def test_bursts_save_features_and_ids_only(tmp_path):
    now = [0.0]
    recorder = collect.Recorder("me", tmp_path, lambda: now[0])
    record(recorder, "laugh", now)
    record(recorder, "laugh", now)
    record(recorder, "cry", now, visible=False)
    with np.load(recorder.path) as data:
        assert set(data.files) == {"x", "y", "person", "burst"}
        assert len(data["x"]) == 2 * collect.BURST_FRAMES
        assert set(data["person"]) == {"me"}
        assert len(set(data["burst"])) == 2
    assert recorder.bursts("laugh") == 2 and recorder.bursts("cry") == 0
