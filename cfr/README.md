# cfr/ (Jonathan)

Vanilla CFR and CFR+, written from scratch. Monte Carlo CFR comes next.
OpenSpiel's solvers are used only in the tests, as a reference.

- `core.py`: info-state tables, regret matching, policy export and the `TabularSolver` base class.
- `full_tree.py`: `CFRSolver`, with three switches in `CFRConfig`: RM+, alternating updates and
  linear averaging. `VANILLA_CFR` has all three off and `CFR_PLUS` has all three on.

## Usage

```python
game = pyspiel.load_game("leduc_poker")
solver = CFRSolver(game, CFR_PLUS)
for _ in range(iterations):
    solver.iterate()
exploitability(game, solver.average_policy())
```

- **Policies:** `average_policy()` is the policy to evaluate, and `current_policy()` is the
  strategy the next iteration will play. Both return a `TablePolicy`, which `eval` accepts
  directly.
- **Iterations:** one iteration means the same as in OpenSpiel: one pass over the tree, or one
  pass per player with alternating updates. The tests check that every switch combination
  matches OpenSpiel's Python `_CFRSolver` exactly.
- **Logging:** runs log with `eval.logger.RunLogger` into
  `results/<experiment>/<method>/<game>/seed<k>/`.

## Nodes touched

`solver.nodes_touched` counts every game state the solver has entered, whether chance,
decision or terminal. It's a cost measure that doesn't depend on hardware. States that neither
player can reach are skipped. One full pass of the tree enters 58 states on Kuhn and 9,457 on
Leduc.

## Adding a solver

Subclass `TabularSolver` and implement `iterate()`. While traversing:
- add 1 to `self.nodes_touched` for each state entered;
- get nodes with `self.table.node(state)`;
- update `node.regrets` and `node.strategy_sum`;
- call `node.update_strategy()` once you're done reading `node.strategy`.

Nothing outside `cfr/` imports this package.
