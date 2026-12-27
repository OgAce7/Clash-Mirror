import joblib
import numpy as np
import pytest

import train
from features import FEATURE_SIZE


def write_person(root, name, seed):
    rng = np.random.default_rng(seed)
    y = np.repeat(["neutral", "laugh"], 40)
    x = rng.normal(size=(80, FEATURE_SIZE)).astype(np.float32)
    x[:, 0] += (y == "laugh") * 8
    burst = np.array([f"{name}-{c}-{i // 10}" for c in ("n", "l") for i in range(40)])
    (root / "data").mkdir(exist_ok=True)
    np.savez(root / "data" / f"{name}.npz", x=x, y=y,
             person=np.array([name] * 80), burst=burst)


def test_folds_never_split_a_person():
    person = np.array(["a", "a", "b", "c", "c"])
    for test in train.person_folds(person):
        assert not set(person[test]) & set(person[~test])


@pytest.mark.parametrize("people, flags, scored", [
    (["a", "b"], [], True),
    (["a"], [], False),
    (["a"], ["--within-person"], True),
])
def test_main(tmp_path, capsys, people, flags, scored):
    for seed, name in enumerate(people):
        write_person(tmp_path, name, seed)
    assert train.main(flags, tmp_path) == 0
    assert ("macro-F1" in capsys.readouterr().out) == scored
    model = joblib.load(tmp_path / "models" / "classifier.joblib")
    assert model.n_features_in_ == FEATURE_SIZE
