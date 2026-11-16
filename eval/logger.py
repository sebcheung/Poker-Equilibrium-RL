"""Per-run CSV logging of (iteration, wall-clock, exploitability) plus run metadata.

Layout: <root>/<method>/<game>/seed<k>/{curve.csv, meta.json}.
Wall-clock excludes time spent inside `logger.evaluating()`, so evaluation cost
does not distort the exploitability-vs-time curves.
"""

import contextlib
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CSV_COLUMNS = ["method", "game", "seed", "iteration", "wallclock_s", "exploitability", "config_hash"]
REPO_ROOT = Path(__file__).resolve().parent.parent


def config_hash(config: dict) -> str:
    return hashlib.sha1(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]


def git_commit() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    # Untracked source files change the code that ran; result files being written do not.
    dirty = bool(run("status", "--porcelain", "--", ".", ":(exclude)results"))
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": dirty}


def _versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "torch", "pyspiel"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            pass
    return out


class RunLogger:
    def __init__(self, root: str | Path, method: str, game: str, seed: int, config: dict):
        self.method, self.game, self.seed = method, game, seed
        self.hash = config_hash(config)
        self.dir = Path(root) / method / game / f"seed{seed}"
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "method": method, "game": game, "seed": seed, "config": config, "config_hash": self.hash,
            "git": git_commit(), "versions": _versions(),
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        self._file = open(self.dir / "curve.csv", "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_COLUMNS)
        self._start = time.perf_counter()
        self._paused = 0.0

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._start - self._paused

    @contextlib.contextmanager
    def evaluating(self):
        t = time.perf_counter()
        try:
            yield
        finally:
            self._paused += time.perf_counter() - t

    def log(self, iteration: int, exploitability: float, wallclock_s: float | None = None):
        wc = self.elapsed if wallclock_s is None else wallclock_s
        self._writer.writerow([self.method, self.game, self.seed, iteration, f"{wc:.4f}",
                               f"{exploitability:.8g}", self.hash])
        self._file.flush()

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
