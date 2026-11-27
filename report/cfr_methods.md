# CFR family: CFR, CFR+ and Monte Carlo CFR (Jonathan)

Sections for the CFR half of the report, written to merge with the neural sections
(`neural_methods.md`). Numbers come from `results/cfr/`, and every run's `meta.json` records its
seed, config and commit. The shared evaluation setup (games, exploitability, sanity checks) is in
section 1 of `neural_methods.md`; only what differs for the CFR family is below.

## 1. Evaluation setup (CFR family)

- **Cost axes.** Exploitability of the average policy against iterations, training wall-clock and
  game nodes touched. Nodes touched counts every state a solver enters (chance, decision or
  terminal), so it measures work without depending on hardware. One full pass of the tree is 58
  nodes on Kuhn and 9,457 on Leduc. Full-tree CFR skips the subtree below a state that neither
  player reaches, so its count leaves out work that can't change anything.
- **Budgets.** On each game every method trains for about the same wall-clock time on one P-core,
  frozen as an iteration count per method from measured speed, so runs reproduce from their config:
  Kuhn about 4 min (235–251 s measured), Leduc about 25 min (1,436–1,591 s) (`cfr/configs/`). An
  MCCFR iteration is 100× or more cheaper than a full-tree one, so equal iterations would compare
  nothing the proposal claims.
- **Wall-clock.** Training time only; evaluating at the 40 log-spaced checkpoints is excluded. The
  main runs were timed on a laptop (Intel i9-13900H, 6 P-cores and 8 E-cores), two at a time, each
  pinned to its own P-core, with nothing else running. Each batch started after a 6-minute warm-up
  on those cores and kept them loaded to the end, so every run saw the same steady clock rather
  than a fresh turbo budget, and the display was kept on, since screen-off standby throttles
  running programs on this machine. Speed within a run stays flat: time per iteration, over
  stretches of at least 20 s, varies by at most 3.5% in every run, except vanilla CFR on Leduc
  (7%), whose time per node touched is flat, so the drift is its changing work per iteration. The
  two cores differ by 2–4%. Sebastian's runs were timed on a different
  machine, so wall-clock comparisons across the two halves compare machines too.
- **Seeds.** CFR and CFR+ are deterministic, so they run once. MCCFR runs seeds 0–4 for main runs
  and 0–2 for ablations. Over seeds, exploitability is summarized by its geometric mean and its
  spread by the standard deviation of log10 exploitability, at matched wall-clock and matched nodes,
  since it spans several orders of magnitude and the figures are log-log.
- **Head-to-head.** Each main run saves its final average policy, and these agents join NFSP, Deep
  CFR, random and always-call in one round robin with the settings of section 3.3 of
  `neural_results.md`: seats swap every hand, 5 seeds, 50k hands per seed on Kuhn and 20k on Leduc,
  and the exact expected value from the two policies alongside. Seed k of each MCCFR method plays
  seed k of the neural methods; CFR and CFR+ ran once, so that run plays for every seed.

## 2. Methods

All four solvers are written from scratch in Python on OpenSpiel game states (`pyspiel`), the same
engine the neural methods use, so differences in cost come from the algorithms, not the engine.
They share one core (`cfr/core.py`): a table of info-state nodes holding cumulative regrets, the
average-strategy weights and the current strategy, regret matching, and export of the average or
current policy as a table that the shared evaluation code reads.

### 2.1 Full-tree CFR and CFR+ (`cfr/full_tree.py`)

One solver walks the whole tree each iteration, computing counterfactual values and adding each
action's regret, weighted by the opponent's and chance's reach. Three switches set the variant:

- **Regret matching or RM+.** RM+ clips cumulative regrets at zero after every update.
- **Simultaneous or alternating updates.** Simultaneous updates both players from one walk.
  Alternating walks once per player, so the second player's walk already sees the first player's
  new strategy.
- **Uniform or linear averaging.** Linear averaging weights iteration t's strategy by t in the
  average.

Vanilla CFR (Zinkevich et al., 2007) is regret matching, simultaneous updates and uniform averaging.
CFR+ (Tammelin, 2014) is RM+, alternating updates and linear averaging, as in OpenSpiel's
`CFRPlusSolver`. The average policy is the one evaluated; the ablations also log the current one.

### 2.2 Monte Carlo CFR (`cfr/mccfr.py`)

Following Lanctot et al. (2009), one iteration is one sampled traversal per player, and only the
traverser's info states get regret updates.

- **External sampling.** The traverser tries every action; chance and the opponent each sample one
  action, the opponent from its current strategy. Regrets are the sampled counterfactual values
  against the node's expected value, and the average strategy adds the opponent's current strategy
  at each opponent node it passes (OpenSpiel's "simple" averaging).
- **Outcome sampling.** One hand per traversal. The traverser samples from a mix of its current
  strategy and the uniform policy, exploring with probability ε = 0.6 (OpenSpiel's default); chance
  and the opponent sample on-policy. Regrets are importance-weighted by the probability of sampling
  the hand, with unsampled actions estimated at zero, and the average strategy uses stochastically
  weighted averaging.

Both draw each sample with one uniform draw looked up in the cumulative probabilities. That is the
arithmetic of `np.random.choice`, which makes runs match OpenSpiel's draws exactly, at a fifth to
a tenth of `Generator.choice`'s overhead per draw (0.6–1.0 µs against 5.8–7.7 µs).

### 2.3 Verification against OpenSpiel

OpenSpiel's Python solvers are used only to check ours (`tests/test_cfr_*.py`):

- All 8 settings of the full-tree switches match OpenSpiel's `_CFRSolver` bit for bit on Kuhn,
  Leduc and suit-isomorphic Leduc, for both the average and the current policy.
- ES and OS match OpenSpiel's MCCFR bit for bit when the random draws line up (OS at ε 0.1, 0.3,
  0.6 and 0.9).
- The sampled regrets are unbiased: averaged over many traversals they match the exact
  counterfactual regret within its confidence interval, at every info state of Kuhn and
  suit-isomorphic Leduc.
- Verification runs put OpenSpiel's Python solvers through the same runner at shorter budgets
  (`results/cfr/verification/`) and overlay their curves on ours.

Our solvers are faster than OpenSpiel's Python ones (measured 2026-11-18: full-tree about 2×, ES
about 1.5×, OS about 3×). Each method in the report is a reasonably efficient Python
implementation, so wall-clock includes implementation effects as well as the algorithm.

### 2.4 Ablations

- **CFR+ taken apart.** All 8 settings of the three switches, each run to about the same number of
  nodes touched (about 5.5e8 on Leduc, 1e8 on Kuhn), with the current policy logged as well. Each
  switch's effect is the exploitability ratio with the switch on versus off, at matched nodes, at
  each of the four settings of the other two, and their geometric mean; the four are reported too,
  since the switches interact.
- **Outcome-sampling exploration.** ε of 0.1, 0.3, 0.6 and 0.9 at the main OS budgets, seeds 0–2.
  ε = 0.6 is the main configuration, so its runs must reproduce the main runs exactly.
