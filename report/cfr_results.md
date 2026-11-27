# CFR family: results and discussion (Jonathan)

Continues `cfr_methods.md` (sections 1 and 2). All numbers come from `results/cfr/`; the tables are
regenerated with `cfr/experiments/summarize_results.py` and `make_ablation_figures.py`, the figures
with `make_figures.py` and `make_ablation_figures.py` (commands in `cfr/README.md`). Exploitability
is NashConv / 2; for scale, uniform play is 0.458 on Kuhn and 2.37 on Leduc. Over seeds, values are
the geometric mean, with the standard deviation of log10 in brackets.

## 3. Results

### 3.1 Main runs: equal wall-clock per method

| game | method | seeds | iterations | training time | ms / iteration | final |
|---|---|---|---|---|---|---|
| Kuhn | CFR | 1 | 1,500,000 | 247 s | 0.164 | 1.8e-4 |
| Kuhn | CFR+ | 1 | 900,000 | 248 s | 0.276 | 5.7e-7 |
| Kuhn | ES-MCCFR | 5 | 6,500,000 | 242 s | 0.037 | 3.3e-4 (0.18) |
| Kuhn | OS-MCCFR | 5 | 8,500,000 | 246 s | 0.029 | 9.5e-4 (0.10) |
| Leduc | CFR | 1 | 80,000 | 1,591 s | 19.9 | 3.0e-3 |
| Leduc | CFR+ | 1 | 32,000 | 1,472 s | 46 | 1.7e-6 |
| Leduc | ES-MCCFR | 5 | 11,000,000 | 1,539 s | 0.14 | 6.4e-3 (0.04) |
| Leduc | OS-MCCFR | 5 | 28,000,000 | 1,468 s | 0.052 | 5.6e-2 (0.11) |

Curves: `results/cfr/figures/cfr_{kuhn_poker,leduc_poker}_{iters,time,nodes}.png`; with the neural
methods, `all_{kuhn_poker,leduc_poker}_{iters,time}.png`. Full tables at matched wall-clock, matched
nodes and per target: `results/cfr/summary.md`.

- **CFR+ is far ahead of CFR on every axis.** At matched wall-clock on Leduc it is 13 times lower at
  10 s, 200 times at 100 s and 1,800 times at 1,440 s; it passes 1e-3 after 21 s, which CFR never
  reaches in 1,591 s. On Kuhn the gap is 120 times at 1 s and 320 times at 235 s. This holds even
  though a CFR+ iteration costs 2.3 times a CFR one on Leduc (it touches 3.3 times the nodes, with
  one walk per player).
- **MCCFR iterations are much cheaper, but on these games that doesn't buy speed.** On Leduc an ES
  iteration is 140 times cheaper than a CFR one and an OS iteration 380 times. Yet at matched
  wall-clock ES ends about 2 times above vanilla CFR on both games (Leduc 6.6e-3 against 3.2e-3 at
  1,440 s), and OS 17 times above on Leduc and 5 times on Kuhn; matched nodes give the same order.
  ES is ahead of CFR only in CFR's first few iterations (before about 0.15 s on Leduc).
- **Sampling adds seed-to-seed spread, OS more than ES on Leduc.** The spread of log10
  exploitability at matched cost is 0.01–0.04 for ES and 0.02–0.11 for OS on Leduc. On Kuhn the two
  are alike (0.07–0.25 and 0.09–0.21).
- **Why MCCFR loses here.** A full pass is cheap on these games (58 nodes on Kuhn, 9,457 on Leduc),
  so the variance sampling adds costs more than the work it saves. MCCFR is built for games too big
  to walk each iteration; these results say nothing against it there.
- **Against the neural methods.** Every CFR-family method ends far below NFSP and Deep CFR at any
  wall-clock (Leduc: Deep CFR 0.171 after 874 s, NFSP 1.089 after 2,631 s; section 3.1 of
  `neural_results.md`). The neural runs were timed on another machine, sharing it with other runs,
  so the time ratios between the halves are rough; the gaps are orders of magnitude, far beyond
  any machine difference.

### 3.2 Verification against OpenSpiel's Python solvers

OpenSpiel's Python CFR, CFR+, ES- and OS-MCCFR through the same runner and evaluator, same seeds,
at shorter budgets (`results/cfr/verification/`); curves overlaid on ours in
`results/cfr/figures/verification_{kuhn_poker,leduc_poker}_iters.png`.

- **Full-tree CFR and CFR+ are identical to OpenSpiel's.** At every checkpoint the two runs share
  (6–8 per method and game), exploitability is equal in every logged digit, as the unit tests already
  showed at every iteration. Elsewhere the curves differ only because the two runs' checkpoints
  fall at different iterations, which shows on Kuhn, where the CFR+ curve is jagged.
- **ES and OS agree with OpenSpiel's within seed noise.** OpenSpiel's MCCFR draws differently (its
  tables start at 1e-6), so they can match only statistically. Over the last two decades of
  OpenSpiel's runs, the ratio of our geometric-mean curve to OpenSpiel's has a median of 0.92 (ES)
  and 0.96 (OS) on Kuhn, crossing back and forth, and 1.01 (ES) and 1.08 (OS) on Leduc. Our Leduc
  OS stays 2–17% above OpenSpiel's throughout, which is less than the seed-to-seed spread of 5
  seeds (0.11 in log10, a factor of about 1.3 per seed).

| game | method | iterations | OpenSpiel final | ours at that iteration |
|---|---|---|---|---|
| Kuhn | ES-MCCFR | 1,000,000 | 7.3e-4 (0.25) | 6.9e-4 (0.18) |
| Kuhn | OS-MCCFR | 2,000,000 | 1.4e-3 (0.11) | 2.2e-3 (0.14) |
| Leduc | ES-MCCFR | 1,000,000 | 2.3e-2 (0.05) | 2.3e-2 (0.02) |
| Leduc | OS-MCCFR | 2,000,000 | 0.136 (0.11) | 0.138 (0.11) |

"Ours at that iteration" is interpolated in log-log between our checkpoints. The Kuhn OS gap at
the very end is one of the curves' crossings; over the last two decades ours is lower at 7 of 13
checkpoints.

### 3.3 Ablations

Tables: `results/cfr/ablations.md`; curves: `results/cfr/figures/ablation_*`.

**CFR+ taken apart.** All 8 settings of the three switches, average policy at matched nodes (6.1e8
on Leduc, 1.1e8 on Kuhn; one run each, all deterministic), and the current policy at the end:

| RM, updates, averaging | Leduc average | Leduc current | Kuhn average | Kuhn current |
|---|---|---|---|---|
| RM+, alt, linear (CFR+) | 1.4e-6 | 1.1e-3 | 4.2e-7 | 2.7e-3 |
| RM+, alt, uniform | 1.9e-4 | 1.1e-3 | 1.4e-6 | 2.7e-3 |
| RM+, sim, linear | 2.6e-4 | 7.0e-2 | 6.1e-5 | 9.2e-2 |
| RM+, sim, uniform | 6.4e-4 | 7.0e-2 | 8.3e-5 | 9.2e-2 |
| RM, alt, linear | 9.8e-3 | 0.49 | 1.2e-6 | 8.6e-3 |
| RM, alt, uniform | 7.2e-4 | 0.49 | 3.0e-6 | 8.6e-3 |
| RM, sim, linear | 2.0e-2 | 1.16 | 3.9e-4 | 0.25 |
| RM, sim, uniform (CFR) | 2.6e-3 | 1.16 | 1.4e-4 | 0.25 |

- **On Leduc the three switches pay off only together.** Each one alone, from vanilla CFR, gains
  at most 4 times (RM+ 4.1, alternating 3.7) or loses (linear averaging, 7.7 times worse); all
  three together gain 1,900 times. CFR+ is 130 times below the next best setting.
- **On Kuhn alternating updates do most of the work.** They gain 50–330 times in every setting;
  RM+ adds 2–6 times; RM with alternating updates alone ends about 7 times above CFR+.
- **Linear averaging helps only when the current policy is already good.** It helps in all five
  settings whose final current policy is within 0.1 of equilibrium (ratios 0.0075–0.73) and hurts
  in the three where it isn't (2.7–14 times worse: plain RM with simultaneous updates on both
  games, and plain RM with alternating updates on Leduc). Weighting late iterations more pays off
  only if late iterations are good.
- **RM+ makes the current policy converge too.** On Leduc the current policy ends at 1.1e-3 with RM+
  and alternating updates, against 0.49 with plain RM. Averaging doesn't touch the current policy,
  so the linear and uniform rows match there, as they should.

**OS-MCCFR exploration.** Final exploitability, 3 seeds, at the main budgets:

| ε | Kuhn | Leduc |
|---|---|---|
| 0.1 | 1.1e-3 (0.09) | 0.12 (0.05) |
| 0.3 | 9.1e-4 (0.28) | 0.069 (0.08) |
| 0.6 (main) | 1.1e-3 (0.08) | 0.055 (0.01) |
| 0.9 | 1.1e-3 (0.22) | 0.064 (0.11) |

- On Leduc too little exploration hurts: ε = 0.1 ends 2.2 times above ε = 0.6. From 0.3 to 0.9
  the finals are within 1.25 times of each other, about the seed-to-seed spread. On Kuhn ε makes no
  measurable difference.
- The ε = 0.6 runs retrace the main OS runs exactly (same seeds, every checkpoint, both games), so
  ablation and main runs are one experiment.
