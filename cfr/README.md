# cfr/ (Jonathan)

Vanilla CFR, CFR+ and Monte Carlo CFR (external and outcome sampling), written from scratch.
OpenSpiel's solvers are used only in the tests, as a reference.

- `core.py`: info-state tables, regret matching, policy export and the `TabularSolver` base class.
- `full_tree.py`: `CFRSolver`, with three switches in `CFRConfig`: RM+, alternating updates and
  linear averaging. `VANILLA_CFR` has all three off and `CFR_PLUS` has all three on.
- `mccfr.py`: `ExternalSamplingSolver` and `OutcomeSamplingSolver`. Both take a seeded
  `np.random.Generator`, and outcome sampling also takes `epsilon` (default 0.6).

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
  `results/<experiment>/<method>/<game>/seed<k>/`.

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

Nothing outside `cfr/` imports this package.
