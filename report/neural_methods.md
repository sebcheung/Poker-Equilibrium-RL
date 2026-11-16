# Neural self-play: NFSP and Deep CFR (Sebastian)

Sections for the neural half of the report, written to merge with the CFR-family
sections. Numbers come from `results/` and every run's `meta.json` records its seed,
config and commit.

## 1. Evaluation setup (shared)

- **Games.** OpenSpiel `kuhn_poker` (12 information sets) and `leduc_poker`
  (936 information sets). Both counts are asserted in `tests/test_games.py`.
- **Metric.** Exploitability = NashConv / 2, the mean amount a best responder
  gains per player per hand, computed exactly with OpenSpiel's best-response code.
  Every policy is first tabulated at all information states (`eval.policy.to_tabular`),
  so neural and tabular policies are evaluated by identical code.
- **Sanity checks** (`tests/`). The uniform policy has Kuhn exploitability 11/24.
  OpenSpiel's CFR reaches < 2e-3 within 2,000 iterations, and player 1's equilibrium
  value is −1/18. Always-call vs always-call has value exactly 0. Sampled match
  results agree with the exact expected value.
- **Wall-clock.** Training time only: time spent evaluating (and, for Deep CFR,
  fitting the strategy network at checkpoints) is excluded so curves do not depend
  on how often we evaluate. Several runs shared the machine (32-thread laptop CPU,
  CPU-only PyTorch, one thread per run), so absolute times are indicative and are
  most comparable between runs launched together.
- **Seeds.** 5 seeds (0–4) for main runs, 3 (0–2) for ablations. Hyperparameter
  checks used separate tuning seeds (100, 101); those runs are kept in `results/tuning/`.
- **Reference.** OpenSpiel's C++ CFR and CFR+ act as the exact tabular reference
  until the CFR-family results are merged. Their wall-clock is C++ speed and is not
  comparable with our Python implementations; compare them on the iteration axis.
- **Head-to-head.** Average chips per hand (no blinds, so not bb/100), seats
  swapped every hand, 50k hands per seed on Kuhn and 20k on Leduc. 95% CIs are over
  seeds, with the exact expected value from the policies alongside.

## 2. Methods

### 2.1 NFSP (`nfsp_deepcfr/nfsp/`)

Implemented from scratch following Heinrich & Silver (2016). Each player is an agent with:

- **Best response Q(s, a)**: DQN on a 200k circular replay buffer, Huber loss,
  target network synced every 300 updates, ε-greedy with ε decaying linearly from
  0.06 to 0, illegal actions masked in both acting and the TD target.
- **Average policy Π(s)**: a classifier trained with cross-entropy on a reservoir
  buffer (Vitter's Algorithm R, 2M capacity) of the agent's own best-response
  actions, so it estimates the time-average of the best responses.
- **Anticipatory mixing**: at the start of each hand the agent plays its best
  response with probability η = 0.1, otherwise Π. Only best-response actions enter
  the reservoir; transitions from both modes enter the replay buffer.
- Both networks update every 64 agent steps (batch 128, SGD, lr 0.01).
  One iteration = one self-play hand. **Π is the evaluated policy.**

### 2.2 Deep CFR (`nfsp_deepcfr/deep_cfr/`)

Implemented from scratch following Brown et al. (2019):

- Each iteration t, for each traverser p: K external-sampling traversals. At p's
  nodes every legal action is expanded and the instantaneous regrets
  v(a) − Σ σ(a)v(a) are stored in p's advantage reservoir. At the opponent's nodes
  one action is sampled from its current strategy, which is stored in the strategy
  reservoir. Chance is sampled.
- The current strategy is regret matching on the advantage network's predictions,
  playing the best predicted action when no advantage is positive. Before the
  first fit it is uniform.
- p's advantage network is **retrained from scratch** each iteration on its
  reservoir with a t-weighted MSE over legal actions (linear-CFR weighting).
- Both networks put a `LayerNorm` before the output layer (`layer_norm` in the configs).
  It was added after the verification against OpenSpiel; see section 3.2.
- The strategy network (masked softmax) is fitted with t-weighted MSE to the
  stored strategies, approximating the average strategy. **It is the evaluated policy.**
- Implementation note: within an iteration the advantage network is fixed, so
  strategies are memoised per information state during traversals. This only saves
  compute and does not change the algorithm.

### 2.3 Verification against OpenSpiel

OpenSpiel's PyTorch NFSP and Deep CFR were run with the same hyperparameter values
(`run_os_nfsp.py`, `run_os_deep_cfr.py`; 3 seeds) and evaluated by the same code.
They are used only as a sanity check, never as the evaluated method.

The schedules are not identical. OpenSpiel's NFSP advances the counters that drive its
epsilon decay and target-network sync only on best-response steps (about a fraction eta of
all steps), and its learning counter also ticks on terminal steps. On Kuhn with 1M hands
its epsilon therefore ends near 0.047 rather than 0, and its target network syncs about
5x less often than ours. Curves are compared for same-ballpark behaviour, not to match.
Both NFSP implementations show the same late rise in exploitability despite these
differences. OpenSpiel's Deep CFR has a single `memory_capacity`, which we set to
`advantage_capacity` (equal to `strategy_capacity` in our configs).
