# cfr/ (Jonathan)

Vanilla CFR, CFR+ and Monte Carlo CFR (external and outcome sampling), written from scratch.
OpenSpiel's solvers are used only as a reference, in the tests and in verification runs.

- `core.py`: info-state tables, regret matching, policy export and the `TabularSolver` base class.
- `full_tree.py`: `CFRSolver`, with three switches in `CFRConfig`: RM+, alternating updates and
  linear averaging. `VANILLA_CFR` has all three off and `CFR_PLUS` has all three on.
- `mccfr.py`: `ExternalSamplingSolver` and `OutcomeSamplingSolver`. Both take a seeded
  `np.random.Generator`, and outcome sampling also takes `epsilon` (default 0.6).
- `experiments/run_cfr.py` and `configs/`: the experiment runner and one config per method and game.

## Usage

```python
game = pyspiel.load_game("leduc_poker")
solver = CFRSolver(game, CFR_PLUS)
# or ExternalSamplingSolver(game, np.random.default_rng(seed))
# or OutcomeSamplingSolver(game, np.random.default_rng(seed), epsilon=0.6)
for _ in range(iterations):
    solver.iterate()
exploitability(game, solver.average_policy())
```

- **Policies:** `average_policy()` is the policy to evaluate, and `current_policy()` is the
  strategy the next iteration will play. Both return a `TablePolicy`, which `eval` accepts
  directly.
- **Iterations:** one iteration means the same as in OpenSpiel. For CFR it's one pass over the
  tree, or one pass per player with alternating updates. For MCCFR it's one sampled traversal
  per player. The tests check that every solver matches OpenSpiel's Python version exactly.
- **Logging:** runs log with `eval.logger.RunLogger` into
  `results/<experiment>/<method>/<game>/seed<k>/`. The runner below does this.

## Running experiments

```bash
python -m cfr.experiments.run_cfr --config cfr/configs/cfr_plus_leduc.yaml cfr/configs/mccfr_os_leduc.yaml \
    --cpus 2 8
```

- **Configs:** `configs/<method>_<game>.yaml` sets the `method` name, the budget (`iterations`),
  `num_evals`, `seeds` and a `solver:` block: its `type` (`full_tree`, `external_sampling` or
  `outcome_sampling`) and that type's parameters, the three switches or `epsilon`.
  `log_current: true` also logs the current policy. Unknown keys are an error. `--seeds` and
  `--iterations` override every config's.
- **Results:** each config and seed is one job, written to
  `results/cfr/main/<method>/<game>/seed<k>/`: `curve.csv` and `meta.json` from `RunLogger`,
  `extra.csv` with the nodes touched and the current policy's exploitability, and `job.json` with
  the CPU, priority and finish time. `job.json` is written last, so finished runs are skipped (or
  stop the batch, if their config differs) and a folder without it is rerun. Delete a run's
  folder to rerun it, and don't run two batches into the same folder at once.
- **Verification:** `--implementation openspiel` runs OpenSpiel's Python solver on the same config,
  without node counts, as `os_py_<method>` in `results/cfr/verification/`. (`os_cfr` and
  `os_cfr_plus` in `results/reference/` are its C++ solvers.)
- **Parallel:** with `--cpus`, jobs run in parallel, each in its own process pinned to one of those
  CPUs; without it, one after another. `--low-priority` is for batches whose timing doesn't go in
  the report. A failed job doesn't stop the batch, and Ctrl-C stops all of it, leaving no
  unfinished run behind.
- **Keeping awake:** while a batch runs, Windows doesn't sleep and the screen stays on, since on
  this laptop the screen turning off puts it in a standby that slows runs about 2×. Closing the
  lid still sleeps it.
- On this machine the P-cores are logical CPUs 0, 2, …, 10 (1, 3, … are their hyperthreads) and
  the E-cores, 2.6–2.9× slower, are 12–19.

## Nodes touched

`solver.nodes_touched` counts every game state the solver has entered, whether chance,
decision or terminal. It's a cost measure that doesn't depend on hardware. States that neither
player can reach are skipped.

| | Kuhn | Leduc |
|---|---|---|
| One full pass of the tree | 58 | 9,457 |
| One ES iteration, on average | about 15 | about 45 |
| One OS iteration, on average | about 11 | about 16 |

## Adding a solver

Subclass `TabularSolver` and implement `iterate()`. While traversing:
- add 1 to `self.nodes_touched` for each state entered;
- get nodes with `self.table.node(state)`;
- update `node.regrets` and `node.strategy_sum`;
- call `node.update_strategy()` once you're done reading `node.strategy`.

To run it from configs, add its `type` to `PARAMS` and `make_solver` in `experiments/run_cfr.py`.

Nothing outside `cfr/` imports this package.
