# Poker-Equilibrium-RL

Tabular vs. neural self-play for learning equilibria in Kuhn and Leduc poker. We implement
CFR, CFR+, external- and outcome-sampling MCCFR (`cfr/`) and NFSP and Deep CFR (`nfsp_deepcfr/`),
and compare them by exact exploitability (NashConv / 2, from OpenSpiel's best-response tools),
by wall-clock time, and in head-to-head matches. OpenSpiel's own solvers serve only as a check.

## Results in brief

Final exploitability on Leduc (lower is better; uniform play is 2.37):

| method | exploitability | training |
|---|---|---|
| CFR+ | 1.7e-6 | 32k iterations, ~25 min |
| CFR | 3.0e-3 | 80k iterations, ~25 min |
| ES-MCCFR | 6.4e-3 | 11M iterations, ~25 min |
| OS-MCCFR | 5.6e-2 | 28M iterations, ~25 min |
| Deep CFR | 0.17 | 300 iterations, ~15 min |
| NFSP | 1.09 | 3M episodes, ~44 min |

Tabular CFR+ is far ahead; Deep CFR gets within about 0.2 of equilibrium and NFSP is slower and noisier.
Details are in `report/`: [CFR family](report/cfr_results.md), [neural methods](report/neural_results.md).

## Setup

Python 3.11+ (OpenSpiel 2.0.2 ships a Windows wheel, so WSL is not needed).

```bash
python -m venv /c/venvs/poker-rl     # short path: torch's wheel exceeds Windows MAX_PATH in deep folders
/c/venvs/poker-rl/Scripts/python -m pip install -r requirements.txt
/c/venvs/poker-rl/Scripts/python -m pytest          # about 2.5 minutes
```

## Quick start

```bash
# tabular: CFR+ on Leduc, 1,000 iterations
python -m cfr.experiments.run_cfr --config cfr/configs/cfr_plus_leduc.yaml --seeds 0 --iterations 1000 --out results/scratch

# neural: Deep CFR on Kuhn, shortened
python -m nfsp_deepcfr.experiments.run_deep_cfr --config nfsp_deepcfr/configs/deep_cfr_kuhn.yaml --seeds 0 --set iterations=20 --out results/scratch
```

Runs write `curve.csv` and `meta.json` to `results/<experiment>/<method>/<game>/seed<k>/`.
Figures and tables are built by the `make_figures` and `summarize_results` scripts in each
experiments folder. The full commands for every batch are in `cfr/README.md` and section 5 of
`report/neural_results.md`.

From Python:

```python
import pyspiel
from cfr.full_tree import CFRSolver, CFR_PLUS
from eval.exploitability import exploitability

game = pyspiel.load_game("leduc_poker")
solver = CFRSolver(game, CFR_PLUS)
for _ in range(1000):
    solver.iterate()
print(exploitability(game, solver.average_policy()))
```

A policy is any object with `action_probabilities(state) -> {action: prob}`; a
`{info_state_string: probs}` table can be wrapped with `eval.policy.TabularPolicyAdapter`.

## Layout

| Path | Contents |
|---|---|
| `eval/` | policy interface, exploitability, CSV logging, plotting, head-to-head matches |
| `cfr/` | CFR, CFR+, ES-MCCFR, OS-MCCFR, configs and runners (Jonathan) |
| `nfsp_deepcfr/` | NFSP, Deep CFR, configs and runners (Sebastian) |
| `results/` | one subdirectory per experiment, with figures and summary tables |
| `report/` | methods, results and discussion for both halves |
| `tests/` | unit tests, including exact agreement with OpenSpiel's solvers |
| `docs/` | course instructions and project proposal |

`meta.json` records the commit each run started from. History was rewritten once before
publishing, so `results/commit_map.csv` maps those hashes to the published commits.
