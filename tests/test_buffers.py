import numpy as np

from nfsp_deepcfr.buffers import ReplayBuffer, ReservoirBuffer

FIELDS = {"x": ((), np.int64), "v": ((2,), np.float32)}


def test_replay_overwrites_oldest():
    buf = ReplayBuffer(3, FIELDS)
    for i in range(5):
        buf.add(x=i, v=[i, i])
    assert len(buf) == 3
    assert sorted(buf.all()["x"].tolist()) == [2, 3, 4]


def test_storage_grows_with_use_not_capacity():
    buf = ReplayBuffer(10_000_000, FIELDS)
    assert len(buf.data["x"]) == ReplayBuffer.INITIAL_ROWS
    for i in range(3000):
        buf.add(x=i, v=[i, i])
    assert ReplayBuffer.INITIAL_ROWS < len(buf.data["x"]) < 10_000
    assert buf.all()["x"].tolist() == list(range(3000))  # nothing lost while growing


def test_growth_stops_at_capacity_and_wraps():
    buf = ReplayBuffer(1500, FIELDS)
    for i in range(4000):
        buf.add(x=i, v=[i, i])
    assert len(buf.data["x"]) == 1500
    assert sorted(buf.all()["x"].tolist()) == list(range(2500, 4000))


def test_sample_shapes():
    buf = ReplayBuffer(10, FIELDS)
    for i in range(4):
        buf.add(x=i, v=[i, -i])
    batch = buf.sample(7, np.random.default_rng(0))
    assert batch["x"].shape == (7,) and batch["v"].shape == (7, 2)
    assert set(batch["x"].tolist()) <= {0, 1, 2, 3}


def test_reservoir_is_uniform_over_stream():
    # Each of N items should survive with probability capacity / N.
    n, cap, trials = 200, 20, 2000
    counts = np.zeros(n)
    rng = np.random.default_rng(0)
    for _ in range(trials):
        buf = ReservoirBuffer(cap, FIELDS, rng)
        for i in range(n):
            buf.add(x=i, v=[0, 0])
        counts[buf.all()["x"]] += 1
    freq = counts / trials
    assert buf.seen == n and len(buf) == cap
    assert abs(freq.mean() - cap / n) < 1e-9
    # Early and late halves are kept equally often (no recency bias).
    assert abs(freq[: n // 2].mean() - freq[n // 2:].mean()) < 0.01
