# Poker-Equilibrium-RL

Tabular vs. neural self-play for equilibrium learning in Kuhn and Leduc poker.
All methods are evaluated by exact exploitability (NashConv / 2) using OpenSpiel's
best-response tools.

| Path | Owner | Contents |
|---|---|---|
| `eval/` | shared | policy interface, exploitability, CSV logging, plotting, head-to-head matches |
| `nfsp_deepcfr/` | Sebastian | NFSP, Deep CFR, configs, experiment scripts |
| `cfr/` | Jonathan | CFR, CFR+, ES-MCCFR, OS-MCCFR |
| `results/` | shared | one subdirectory per experiment |
| `tests/` | shared | game facts, eval-module tests |
| `docs/` | shared | course project instructions, project proposal |

## Setup

```bash
python -m venv /c/venvs/poker-rl        # short path: torch's wheel exceeds Windows MAX_PATH in deep folders
/c/venvs/poker-rl/Scripts/python -m pip install -r requirements.txt
/c/venvs/poker-rl/Scripts/python -m pytest
```

`open_spiel` 2.0.2 ships a Windows wheel, so WSL is not required.

## Plugging a method into `eval/`

- A policy is any object with `action_probabilities(state) -> {action: prob}`.
  A `{info_state_string: probs}` table can be wrapped with `eval.policy.TabularPolicyAdapter`.
- `eval.exploitability.exploitability(game, policy)` returns NashConv / 2.
- `eval.logger.RunLogger` writes `results/<exp>/<method>/<game>/seed<k>/curve.csv`
  (`method,game,seed,iteration,wallclock_s,exploitability,config_hash`) and `meta.json`
  (seed, config, git commit, package versions). Wall-clock excludes time inside `logger.evaluating()`.
- `eval.match.head_to_head` reports average chips per hand (seat-swapped) with 95% CIs.

## Run metadata

Each `results/**/meta.json` records the commit the run started from. History was
rewritten once before publishing, so those hashes are pre-rewrite;
`results/commit_map.csv` maps each recorded hash to the published commit.
