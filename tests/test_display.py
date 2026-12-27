from display import Smoother

LABELS = ["laugh", "neutral"]


def feed(smoother, p, n=20):
    return [smoother.update(LABELS, p) for _ in range(n)][-1]


def test_confident_then_unsure_falls_back():
    s = Smoother()
    assert s.update(LABELS, [1, 0]) == "neutral"  # one frame is not enough
    assert feed(s, [0.9, 0.1]) == "laugh"
    assert feed(s, [0.55, 0.45]) == "neutral"


def test_brief_spike_and_alternation_do_not_flicker():
    s = Smoother()
    feed(s, [0.9, 0.1])
    seen = {s.update(LABELS, p) for p in [[0, 1]] + [[1, 0]] * 5}
    seen |= {s.update(LABELS, [i % 2, 1 - i % 2]) for i in range(20)}
    assert "laugh" in seen and len(seen) <= 2
    changes = [s.update(LABELS, [i % 2, 1 - i % 2]) for i in range(20)]
    assert len(set(changes)) == 1


def test_nothing_seen_returns_to_neutral():
    s = Smoother()
    feed(s, [1, 0])
    assert [s.nothing_seen() for _ in range(4)] == ["laugh"] * 3 + ["neutral"]
