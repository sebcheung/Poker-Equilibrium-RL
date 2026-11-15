"""Fixed-capacity numpy buffers shared by NFSP and Deep CFR."""

import numpy as np


class ArrayBuffer:
    """Numpy columns that grow by doubling up to `capacity`; subclasses pick each item's slot.

    Growing on demand keeps memory proportional to what is stored (large capacities
    are often never reached, and Windows commits preallocated arrays in full).
    """

    INITIAL_ROWS = 1024

    def __init__(self, capacity: int, fields: dict[str, tuple[tuple, np.dtype]]):
        self.capacity = capacity
        rows = min(capacity, self.INITIAL_ROWS)
        self.data = {k: np.zeros((rows, *shape), dtype=dt) for k, (shape, dt) in fields.items()}
        self.size = 0

    def __len__(self):
        return self.size

    def _grow(self, slot: int):
        rows = len(next(iter(self.data.values())))
        if slot < rows:
            return
        new_rows = min(self.capacity, max(2 * rows, slot + 1))
        for k, v in self.data.items():
            grown = np.zeros((new_rows, *v.shape[1:]), dtype=v.dtype)
            grown[:rows] = v
            self.data[k] = grown

    def _write(self, slot: int, item: dict):
        self._grow(slot)
        for k, v in item.items():
            self.data[k][slot] = v

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch_size)
        return {k: v[idx] for k, v in self.data.items()}

    def all(self) -> dict[str, np.ndarray]:
        return {k: v[:self.size] for k, v in self.data.items()}


class ReplayBuffer(ArrayBuffer):
    """Circular buffer: once full, the oldest item is overwritten."""

    def __init__(self, capacity, fields):
        super().__init__(capacity, fields)
        self._next = 0

    def add(self, **item):
        self._write(self._next, item)
        self._next = (self._next + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)


class ReservoirBuffer(ArrayBuffer):
    """Reservoir sampling (Vitter's Algorithm R): a uniform sample of everything ever added."""

    def __init__(self, capacity, fields, rng: np.random.Generator):
        super().__init__(capacity, fields)
        self.seen = 0
        self._rng = rng

    def add(self, **item):
        if self.size < self.capacity:
            self._write(self.size, item)
            self.size += 1
        else:
            j = self._rng.integers(0, self.seen + 1)
            if j < self.capacity:
                self._write(j, item)
        self.seen += 1
