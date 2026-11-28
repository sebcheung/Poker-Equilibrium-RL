# CFR family: results and discussion (Jonathan)

Continues `cfr_methods.md` (sections 1 and 2). Our numbers come from `results/cfr/`, and NFSP's
and Deep CFR's exploitability from `neural_results.md`. The tables are regenerated with
`cfr/experiments/summarize_results.py` and `make_ablation_figures.py`, the figures with
`make_figures.py` and `make_ablation_figures.py`, and the head-to-head with `run_headtohead.py`
(commands in `cfr/README.md`). Exploitability is NashConv / 2; for scale, uniform play is 0.458 on
Kuhn and 2.37 on Leduc. Over seeds, values are the geometric mean, with the standard deviation of
log10 in brackets.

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
  (6–8 per method and game), exploitability is equal in every logged digit, as the unit tests
  already showed at every iteration. Elsewhere the curves differ only because the two runs'
  checkpoints fall at different iterations, which shows on Kuhn, where the CFR+ curve is jagged.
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

### 3.3 Head-to-head

Our four main-run agents against Sebastian's NFSP and Deep CFR and the two fixed baselines, all in
one round robin (section 1). Each cell is the row agent's average chips per hand, seats swapped
every hand, with a 95% CI over 5 seeds and the exact expected value from the two policies in
brackets. Kuhn: 50k hands per seed; Leduc: 20k.

| game | agent | vs NFSP | vs Deep CFR | vs random | vs always-call |
|---|---|---|---|---|---|
| Kuhn | CFR | +0.050 ± 0.017 (+0.053) | +0.002 ± 0.007 (+0.004) | +0.146 ± 0.007 (+0.146) | +0.180 ± 0.008 (+0.181) |
| Kuhn | CFR+ | +0.043 ± 0.017 (+0.045) | +0.001 ± 0.007 (+0.004) | +0.154 ± 0.009 (+0.151) | +0.191 ± 0.008 (+0.192) |
| Kuhn | ES-MCCFR | +0.045 ± 0.027 (+0.048) | +0.002 ± 0.005 (+0.004) | +0.150 ± 0.019 (+0.149) | +0.187 ± 0.040 (+0.188) |
| Kuhn | OS-MCCFR | +0.034 ± 0.012 (+0.037) | +0.003 ± 0.007 (+0.004) | +0.161 ± 0.005 (+0.158) | +0.204 ± 0.015 (+0.204) |
| Leduc | CFR | +0.323 ± 0.046 (+0.314) | +0.041 ± 0.040 (+0.047) | +0.714 ± 0.040 (+0.709) | +0.629 ± 0.036 (+0.637) |
| Leduc | CFR+ | +0.294 ± 0.035 (+0.299) | +0.050 ± 0.029 (+0.046) | +0.707 ± 0.034 (+0.707) | +0.628 ± 0.023 (+0.633) |
| Leduc | ES-MCCFR | +0.339 ± 0.066 (+0.328) | +0.046 ± 0.033 (+0.046) | +0.736 ± 0.015 (+0.724) | +0.632 ± 0.039 (+0.647) |
| Leduc | OS-MCCFR | +0.277 ± 0.020 (+0.284) | +0.046 ± 0.034 (+0.043) | +0.711 ± 0.062 (+0.697) | +0.634 ± 0.046 (+0.642) |

Full tables, with every pair: `results/cfr/headtohead/{kuhn_poker,leduc_poker}.md`. Of the 56
sampled results, 55 are within their CI of the exact value (the other is random against
always-call on Kuhn, also in `results/headtohead/`).

- **Our agents beat both neural agents, by about a quarter of what a best response would.**
  Seat-averaged, no agent can win more from an opponent than that opponent's exploitability,
  which is what a best response wins; every pair in both tables respects this. Against NFSP our
  agents win 0.037–0.053 on Kuhn and 0.28–0.33 on Leduc (exact), 17–30% of its exploitability
  (0.214 and 1.09); against Deep CFR 0.004 and 0.043–0.047, 23–27% of its (0.018 and 0.171). On
  Kuhn the edge over Deep CFR shows only in the exact value: every sampled result is within its CI
  of zero.
- **Play doesn't separate our four agents.** Every sampled result among them is within its CI of
  zero. The exact values are at most 3.3e-6 on Kuhn and 2.6e-3 on Leduc, and in all 12 pairs,
  averaged over seeds, the less exploitable agent is the one ahead; on Leduc OS-MCCFR, the most
  exploitable, loses 0.002–0.003 to each of the others. The CIs are 15–125 times the exact values
  on Leduc and over 1,600 times on Kuhn.
- **Against weak opponents, exploitability doesn't order the winnings.** On Kuhn OS-MCCFR, the
  most exploitable of our four, wins the most against random and always-call and the least against
  NFSP. Kuhn's first player has a one-parameter family of equilibrium strategies (Kuhn, 1950): bet
  the jack with probability α from 0 to 1/3, bet the king with 3α, and after check-bet call with
  the queen with α + 1/3. All of them have exploitability zero, but seat-averaged they win
  1/9 + α/6 against random (0.111 to 0.167) and 1/9 + α/3 against always-call. Our agents end at
  different points of the family: α, read from the jack, is 0.21 for CFR, 0.24 for CFR+, 0.13–0.30
  over the ES seeds (mean 0.23) and 0.25–0.31 over the OS seeds (mean 0.28), and the king and queen
  give the same α to within 0.006. Their winnings against random (CFR, ES, CFR+, OS: 0.146, 0.149,
  0.151, 0.158) are within 0.0002 of 1/9 + α/6, and against NFSP they fall in the same order
  (0.053, 0.048, 0.045, 0.037). On Leduc ES-MCCFR wins the most against NFSP, random and
  always-call though it is 3,700 times more exploitable than CFR+; we did not check whether the
  same explanation holds there.
- **The CFR+ stand-in in `neural_results.md`.** Section 3.3 there used OpenSpiel's C++ CFR+ (10,000
  iterations on Kuhn, 2,000 on Leduc) as the tabular opponent. On Leduc our CFR+ (32,000
  iterations) gives the same exact values against NFSP, Deep CFR, random and always-call to three
  decimals. On Kuhn our CFR+ at 10,000 iterations is the stand-in bit for bit, and by 900,000
  iterations it has moved along the family above (α from 0.22 to 0.24), so NFSP loses 0.045 to it
  rather than 0.050.

### 3.4 Ablations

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

## 4. Discussion

**Hypotheses.** (1) CFR+ converges faster than vanilla CFR: supported on both games and every
cost axis, by two to three orders of magnitude at the end of the budget, although a CFR+
iteration costs 2.3 times a CFR one on Leduc. (2) MCCFR iterations are cheaper but noisier, and
outcome sampling more so: cheaper (140 and 380 times on Leduc) and noisier, yes; OS is noisier
than ES on Leduc but not measurably on Kuhn. The cheaper iterations don't make either faster than
vanilla CFR on these games (section 3.1).

**Why CFR+ wins.** Its three switches compound rather than add (section 3.4). On Leduc each alone
gains at most 4 times over vanilla CFR, and all three together 1,900 times. Linear averaging,
which weights late iterations more, helps only where the current policy is already good, and on
Leduc RM+ is what makes it good (current policy 1.1e-3 with alternating updates and 0.07 with
simultaneous, against 0.49 and 1.16 with plain RM). Taking one switch out of CFR+ therefore costs
far more than that switch gains alone.

**Where MCCFR should pay off.** Sampling saves work only when a full pass is expensive. A full
pass is 58 nodes on Kuhn and 9,457 on Leduc, so here the variance sampling adds costs more than
the work it saves, and outcome sampling, which follows one hand per traversal, pays the most.
MCCFR is built for games too large to walk each iteration; we did not test one, so these results
don't speak to that case.

**What head-to-head play adds.** In each pair of trained agents the less exploitable one is
ahead, averaged over seeds: ours beat Deep CFR, which beats NFSP, and among our four by margins far
below what sampled play resolves (section 3.3). What exploitability doesn't predict is how much an
agent wins against a weak opponent. A near-equilibrium strategy guarantees not losing, not winning
much: ours take about a quarter of what a best response would from NFSP and Deep CFR. On Kuhn,
where in the equilibrium family an agent ends (every member has exploitability zero) moves its
winnings against random by 8% across our agents (0.146 to 0.158), and from 1/9 to 1/6 across the
whole family. None of these agents adapts to its opponent, so winning more against a known weak
player would take a best response to it, at the cost of being exploitable.

**Limitations.**
- Two small games. The MCCFR conclusions in particular don't transfer to large games untested.
- Wall-clock is for our Python implementations on one laptop, so implementation speed is part of
  it (ours run 1.5 to 3 times faster than OpenSpiel's Python versions). Nodes touched doesn't
  depend on hardware and gives the same ordering.
- CFR and CFR+ are deterministic and ran once; MCCFR ran 5 seeds in the main runs and 3 in the
  ablations, so differences below about one standard deviation of log10 exploitability shouldn't
  be read as effects.
- The CFR+ grid ran each setting once, to one budget of nodes touched; the epsilon sweep ran only
  at the main OS budgets.
- The neural runs were timed on another machine, which they shared with other runs, so time
  ratios between the two halves are rough.
- Agreement with OpenSpiel's MCCFR is statistical, since its tables start at 1e-6.
- The head-to-head CIs among our four agents (0.004–0.010 on Kuhn, 0.030–0.057 on Leduc) are far
  wider than what they win from each other (at most 2.6e-3 exact), so that comparison rests on
  the exact values, not on play.

## 5. Reproducing

```bash
python -m cfr.experiments.run_cfr --config cfr/configs/*.yaml --cpus 2 8
python -m cfr.experiments.run_cfr --config cfr/configs/verification/*.yaml --implementation openspiel --low-priority --cpus 0 2 4 6 8 10
python -m cfr.experiments.run_cfr --config cfr/configs/ablations/*.yaml --out results/cfr/ablations --low-priority --cpus 0 2 4 6 8 10
python -m cfr.experiments.run_headtohead --game kuhn_poker
python -m cfr.experiments.run_headtohead --game leduc_poker --hands 20000
python -m cfr.experiments.make_figures
python -m cfr.experiments.summarize_results
python -m cfr.experiments.make_ablation_figures
```

The main runs were timed two at a time on CPUs 2 and 8 after a warm-up, on an otherwise idle
machine (section 1); the first command alone doesn't reproduce that. Every run writes its seed,
config and commit to `meta.json`; the runner was simplified after the runs, so
`results/commit_map.csv` maps the recorded commit to the published one. The saved agents
(`average_policy.npy`) come from a rerun of the main configs with the runner that saves them;
its curves equal the recorded runs exactly, so they are the same agents.
