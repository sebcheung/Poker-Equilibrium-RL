"""Train our CFR solvers, or OpenSpiel's Python versions of them, with one job per config and seed.

    python -m cfr.experiments.run_cfr --config cfr/configs/cfr_plus_leduc.yaml cfr/configs/mccfr_os_leduc.yaml \
        [--seeds 0 1] [--iterations 1000] [--implementation openspiel] [--cpus 2 8] [--low-priority]
"""

import argparse
import csv
import ctypes
import glob
import json
import os
import shutil
import signal
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np
import pyspiel
from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import cfr as os_cfr
from open_spiel.python.algorithms import external_sampling_mccfr as os_es
from open_spiel.python.algorithms import outcome_sampling_mccfr as os_os

from cfr.full_tree import CFRConfig, CFRSolver
from cfr.mccfr import ExternalSamplingSolver, OutcomeSamplingSolver
from eval.exploitability import exploitability
from eval.logger import RunLogger, config_hash
from eval.policy import to_tabular
from nfsp_deepcfr.common import checkpoints, load_config

KEYS = {"method", "game", "iterations", "num_evals", "seeds", "solver", "log_current"}
PARAMS = {
    "full_tree": {"regret_matching_plus", "alternating_updates", "linear_averaging"},
    "external_sampling": set(),
    "outcome_sampling": {"epsilon"},
}
DEFAULT_OUT = {"ours": "results/cfr/main", "openspiel": "results/cfr/verification"}
EXTRA_COLUMNS = ["iteration", "nodes_touched", "current_exploitability"]
BELOW_NORMAL_PRIORITY_CLASS = 0x4000
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x1
ES_DISPLAY_REQUIRED = 0x2


def load(path: str | Path) -> dict:
    cfg = load_config(path)
    kind = cfg["solver"]["type"]
    if set(cfg) - KEYS or set(cfg["solver"]) - {"type"} != PARAMS.get(kind):
        raise ValueError(f"{path}: keys must be among {sorted(KEYS)}, and a {kind} solver takes "
                         f"{sorted(PARAMS.get(kind, []))}")
    return cfg


class _OpenSpielSolver:
    """OpenSpiel's solver behind our solvers' interface. It doesn't count nodes."""

    nodes_touched = None

    def __init__(self, solver, iterate):
        self.solver, self.iterate = solver, iterate

    def average_policy(self):
        return self.solver.average_policy()

    def current_policy(self):
        return self.solver.current_policy()


def make_solver(game: pyspiel.Game, solver: dict, implementation: str, seed: int):
    params = {key: value for key, value in solver.items() if key != "type"}
    kind = solver["type"]
    if implementation == "ours":
        if kind == "full_tree":
            return CFRSolver(game, CFRConfig(**params))
        rng = np.random.default_rng(seed)
        if kind == "external_sampling":
            return ExternalSamplingSolver(game, rng)
        return OutcomeSamplingSolver(game, rng, **params)

    if kind == "full_tree":
        reference = os_cfr._CFRSolver(game, **params)
        return _OpenSpielSolver(reference, reference.evaluate_and_update_policy)
    np.random.seed(seed)  # OpenSpiel's MCCFR draws from numpy's global RNG
    if kind == "external_sampling":
        reference = os_es.ExternalSamplingSolver(game, average_type=os_es.AverageType.SIMPLE)
    else:
        reference = os_os.OutcomeSamplingSolver(game)
        reference._expl = params["epsilon"]  # its constructor doesn't take it
    return _OpenSpielSolver(reference, reference.iteration)


@dataclass
class Job:
    cfg: dict
    seed: int
    implementation: str
    out: str

    @property
    def method(self) -> str:
        # In results/, os_ alone means OpenSpiel, and os_cfr is already its C++ solver.
        return self.cfg["method"] if self.implementation == "ours" else "os_py_" + self.cfg["method"]

    @property
    def folder(self) -> Path:
        return Path(self.out) / self.method / self.cfg["game"] / f"seed{self.seed}"

    @property
    def logged(self) -> dict:
        # Without the seeds, so that every seed of a config has the same config_hash.
        cfg = {key: value for key, value in self.cfg.items() if key != "seeds"}
        return cfg | {"implementation": self.implementation}

    @property
    def finished(self) -> bool:
        return (self.folder / "job.json").exists()

    def __str__(self) -> str:
        return f"{self.method} {self.cfg['game']} seed {self.seed}"


def set_cpu_and_priority(cpu: int | None, low_priority: bool) -> tuple[list[int] | None, int]:
    """Pins this process to `cpu` and lowers its priority, if asked; returns the CPUs and priority the OS reports."""
    if sys.platform != "win32":
        if cpu is not None:
            os.sched_setaffinity(0, {cpu})
        if low_priority:
            os.setpriority(os.PRIO_PROCESS, 0, max(os.getpriority(os.PRIO_PROCESS, 0), 10))
        return (sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None), os.nice(0)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    process = ctypes.c_void_p(-1)  # this process
    if cpu is not None and not kernel32.SetProcessAffinityMask(process, ctypes.c_size_t(1 << cpu)):
        raise ctypes.WinError(ctypes.get_last_error())
    if low_priority and not kernel32.SetPriorityClass(process, BELOW_NORMAL_PRIORITY_CLASS):
        raise ctypes.WinError(ctypes.get_last_error())
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    kernel32.GetProcessAffinityMask(process, ctypes.byref(mask), ctypes.byref(system))
    return [i for i in range(mask.value.bit_length()) if mask.value >> i & 1], kernel32.GetPriorityClass(process)


def keep_awake(on: bool) -> None:
    # The display too: on a Modern Standby laptop, the screen turning off slows running programs about 2x.
    if sys.platform == "win32":
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))


def run(job: Job, cpu: int | None = None, low_priority: bool = False) -> None:
    """Trains one job into its run folder. job.json, written last, marks the run as finished."""
    affinity, priority = set_cpu_and_priority(cpu, low_priority)
    cfg, folder = job.cfg, job.folder
    game = pyspiel.load_game(cfg["game"])
    solver = make_solver(game, cfg["solver"], job.implementation, job.seed)
    evals = set(checkpoints(cfg["iterations"], cfg["num_evals"]))
    folder.mkdir(parents=True)
    with open(folder / "extra.csv", "w", newline="") as extra_file:
        extra = csv.writer(extra_file)
        extra.writerow(EXTRA_COLUMNS)
        with RunLogger(job.out, job.method, cfg["game"], job.seed, job.logged) as log:
            for it in range(1, cfg["iterations"] + 1):
                solver.iterate()
                if it in evals:
                    wallclock = log.elapsed  # log.log() inside evaluating() would count this evaluation
                    with log.evaluating():
                        expl = exploitability(game, solver.average_policy())
                        current = None
                        if cfg.get("log_current"):
                            current = f"{exploitability(game, solver.current_policy()):.8g}"
                        log.log(it, expl, wallclock)
                        extra.writerow([it, solver.nodes_touched, current])
                        extra_file.flush()
    # Rows in the order of OpenSpiel's TabularPolicy(game).
    np.save(folder / "average_policy.npy", to_tabular(game, solver.average_policy()).action_probability_array)
    details = {"cpu": cpu, "low_priority": low_priority, "affinity": affinity, "priority": priority,
               "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (folder / "job.json").write_text(json.dumps(details, indent=2))
    print(f"finished {job}: {cfg['iterations']:,} iterations, final exploitability {expl:.6g}, "
          f"{wallclock:.1f} s training", flush=True)


def load_policy(folder: str | Path, game: pyspiel.Game) -> os_policy.TabularPolicy:
    """A finished run's final average policy."""
    policy = os_policy.TabularPolicy(game)
    policy.action_probability_array[:] = np.load(Path(folder) / "average_policy.npy")
    return policy


def attempt(job: Job, cpu: int | None, low_priority: bool) -> str | None:
    """Runs a job; returns its traceback if it failed."""
    try:
        run(job, cpu, low_priority)
    except Exception:
        return traceback.format_exc()


def _worker(send, *args) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the whole console; the parent stops the batch
    send.send(attempt(*args))


def run_parallel(jobs: list[Job], cpus: list[int], low_priority: bool) -> list[Job]:
    """Runs each job in a fresh process pinned to a CPU that no other running job has; returns the failed ones."""
    spawn = get_context("spawn")
    pending, free = list(jobs), list(cpus)
    running, failed = {}, []
    try:
        while pending or running:
            while pending and free:
                job, cpu = pending.pop(0), free.pop(0)
                print(f"start {job} on CPU {cpu}", flush=True)
                receive, send = spawn.Pipe(duplex=False)
                process = spawn.Process(target=_worker, args=(send, job, cpu, low_priority), daemon=True)
                process.start()
                send.close()  # or recv() would never see EOF if the worker dies
                running[receive] = job, cpu, process
            for receive in wait(list(running)):
                job, cpu, process = running.pop(receive)
                try:
                    error = receive.recv()
                except EOFError:
                    process.join()
                    error = f"its process exited with code {process.exitcode}"
                process.join()
                free.append(cpu)
                if error:
                    print(f"{job} failed:\n{error}", file=sys.stderr, flush=True)
                    failed.append(job)
    finally:
        for _, _, process in running.values():
            process.terminate()
            process.join()
    return failed


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, help="override every config's seeds")
    ap.add_argument("--iterations", type=int, help="override every config's budget")
    ap.add_argument("--implementation", choices=list(DEFAULT_OUT), default="ours")
    ap.add_argument("--out", help="default: results/cfr/main, or results/cfr/verification for openspiel")
    ap.add_argument("--cpus", nargs="+", type=int, help="run jobs in parallel, one process pinned to each CPU")
    ap.add_argument("--low-priority", action="store_true", help="for runs whose timing isn't reported")
    args = ap.parse_args(argv)
    if args.cpus and (len(set(args.cpus)) < len(args.cpus) or not all(0 <= c < os.cpu_count() for c in args.cpus)):
        ap.error(f"--cpus must be distinct CPUs between 0 and {os.cpu_count() - 1}")
    out = args.out or DEFAULT_OUT[args.implementation]

    jobs = []
    # PowerShell and cmd pass wildcards through unexpanded.
    for path in [path for pattern in args.config for path in sorted(glob.glob(pattern)) or [pattern]]:
        cfg = load(path)
        if args.iterations:
            cfg["iterations"] = args.iterations
        make_solver(pyspiel.load_game(cfg["game"]), cfg["solver"], args.implementation, 0)  # fails now, not mid-batch
        jobs += [Job(cfg, seed, args.implementation, out) for seed in args.seeds or cfg["seeds"]]
    todo = []
    for job in jobs:
        if not job.finished:
            todo.append(job)
        elif json.loads((job.folder / "meta.json").read_text())["config_hash"] != config_hash(job.logged):
            raise ValueError(f"{job.folder} holds a finished run of a different config; delete it to rerun")
        else:
            print(f"skipped {job}: already finished in {job.folder}", flush=True)

    keep_awake(True)
    try:
        for job in todo:
            shutil.rmtree(job.folder, ignore_errors=True)  # left unfinished by an interrupted batch
        if args.cpus:
            failed = run_parallel(todo, args.cpus, args.low_priority)
        else:
            failed = []
            for job in todo:
                print(f"start {job}", flush=True)
                if error := attempt(job, None, args.low_priority):
                    print(f"{job} failed:\n{error}", file=sys.stderr, flush=True)
                    failed.append(job)
    finally:
        keep_awake(False)
        for job in todo:
            if not job.finished:
                shutil.rmtree(job.folder, ignore_errors=True)
    print(f"{len(todo) - len(failed)} finished, {len(failed)} failed, {len(jobs) - len(todo)} skipped", flush=True)
    if failed:
        print("failed: " + ", ".join(map(str, failed)), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
