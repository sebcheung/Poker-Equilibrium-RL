# Neural self-play: results and discussion (Sebastian)

Continues `neural_methods.md` (sections 1 and 2). All numbers come from `results/`; the
tables can be regenerated with `nfsp_deepcfr/experiments/summarize_results.py` and the
figures with `make_figures.py` and `make_ablation_figures.py` (commands in section 5).
Exploitability is NashConv / 2; for scale, uniform play is 0.458 on Kuhn and 2.37 on Leduc.

## 3. Results

### 3.1 Exploitability of the final policies (5 seeds)

| game | method | iterations | final (mean ± sd) | best checkpoint | training time |
|---|---|---|---|---|---|
| Kuhn | CFR (OpenSpiel C++, reference) | 10,000 | 0.0001 | 0.0001 | under 1 s |
| Kuhn | CFR+ (OpenSpiel C++, reference) | 10,000 | 0.00001 | 0.00001 | under 1 s |
| Kuhn | Deep CFR (ours) | 300 | 0.018 ± 0.004 | 0.017 | 188 s |
| Kuhn | NFSP (ours) | 1M episodes | 0.214 ± 0.030 | 0.130 | 736 s |
| Leduc | CFR (OpenSpiel C++, reference) | 2,000 | 0.0068 | 0.0068 | 48 s |
| Leduc | CFR+ (OpenSpiel C++, reference) | 2,000 | 0.00009 | 0.00009 | 57 s |
| Leduc | Deep CFR (ours) | 300 | 0.171 ± 0.018 | 0.159 | 874 s |
| Leduc | NFSP (ours) | 3M episodes | 1.089 ± 0.113 | 1.071 | 2,631 s |

"Best checkpoint" is the lowest value any checkpoint reached, averaged over seeds; it is
shown because it differs from the final value for NFSP on Kuhn. The reference rows are one
deterministic run each. Training times are for runs that shared the machine.

Curves: `results/figures/main_{kuhn_poker,leduc_poker}_{iters,time}.png`. An "iteration" is
a different amount of work for each method (one CFR tree traversal; K sampled traversals per
player plus network retraining for Deep CFR; one hand for NFSP), so compare cost on the
wall-clock figures, and remember that the C++ reference is not comparable with our Python
code in time.

- **CFR+ converges faster than CFR per iteration.** On Leduc after 2,000 iterations CFR+ is
  at 8.5e-5 and CFR at 6.8e-3, about 80 times higher; on Kuhn after 10,000 iterations the
  ratio is about 10.
- **Deep CFR gets close quickly, then improves slowly.** On Kuhn it passes 0.05 at a median of
  10 s and reaches 0.018 at 300 iterations; on Leduc it passes 0.5 at a median of 59 s and
  reaches 0.17. Both are still falling slowly at the end. Compared with CFR+ run to its last
  iteration (10,000 and 2,000), that is about 1,800 times higher on Kuhn and 2,000 times
  higher on Leduc.
- **NFSP is slow and noisy.** On Kuhn it first drops below 0.2 at a median of 52 s but then
  bottoms out near 0.13 (around 250k to 400k episodes) and climbs back to 0.21. On Leduc it
  needs a median of 1,350 s to drop below 1.5 and is still decreasing at 3M episodes (1.09),
  so the Leduc result is probably limited by training length and untuned settings.

### 3.2 Verification against OpenSpiel's implementations

Same hyperparameter values and the same evaluator, 3 seeds, with the caveat in section 2.3
that OpenSpiel's NFSP counts epsilon-decay and target-sync steps differently
(`results/figures/verification_*`).

| game | method | OpenSpiel | ours |
|---|---|---|---|
| Kuhn | NFSP, at 240k episodes | 0.128 | 0.132 |
| Kuhn | NFSP, final (1M) | 0.205 to 0.207 | 0.19 to 0.25 |
| Kuhn | Deep CFR, final (300 iterations) | 0.022 to 0.032 | 0.012 to 0.021 |
| Leduc | NFSP, 1M episodes | 1.51 to 1.55 | 1.26 to 1.42 (at 1.07M) |
| Leduc | Deep CFR, final (300 iterations) | 0.155 to 0.182 | 0.15 to 0.20 (0.27 to 0.29 without `LayerNorm`) |

NFSP agrees on both games and Deep CFR agrees on Kuhn: same ballpark and same shape,
including the late rise of NFSP on Kuhn, which suggests that rise is not specific to our
code. **Deep CFR on Leduc did not agree at first:** OpenSpiel's ended about 1.6 times lower,
with a tight spread on both sides.

We compared the two implementations line by line. The traversal, regret targets, iteration
weights, strategy memory and regret matching are the same. The networks differ: OpenSpiel's
have a `LayerNorm` before the output layer and ours did not. We added it as an option
(`layer_norm`, off by default so the main runs stay reproducible) and reran Leduc on seeds 0
to 2 (`results/gap/`):

| Leduc Deep CFR, seeds 0 to 2 | final | best checkpoint | training time |
|---|---|---|---|
| ours without `LayerNorm` (first main runs) | 0.276 ± 0.012 | 0.256 | 843 s |
| ours with `LayerNorm` | 0.170 ± 0.025 | 0.160 | 876 s |
| ours with 4x training steps (1,600) | 0.182 ± 0.037 | 0.157 | 2,430 s |
| OpenSpiel | 0.166 ± 0.014 | 0.160 | 1,662 s |

`LayerNorm` alone closes the gap at no extra cost. Quadrupling the training steps closes most
of it at about three times the cost. So the gap came from how quickly the advantage networks
fit within their training budget, not from the algorithm, which agrees with the Leduc
ablation where training steps had the largest effect. On Kuhn `LayerNorm` also helps a little
(final 0.019 ± 0.003 against 0.032 ± 0.010, best checkpoint about the same).

We then turned `LayerNorm` on in both Deep CFR configs and reran the main runs and the
head-to-head tables, so every Deep CFR number in sections 3.1 and 3.3 uses it. Seeds 0 to 2 of
the rerun reproduce these experiment runs exactly. The first main runs are kept in
`results/archive/deep_cfr_no_layernorm/`. The Deep CFR ablations in section 3.4 were run
before the change, without `LayerNorm`.

### 3.3 Head-to-head (average chips per hand)

Seats alternate every hand; the first agent's result is shown with a 95% CI over seeds, and
the exact expected value computed from the two policies. Kuhn: 5 seeds, 50k hands per seed.
Leduc: 5 seeds, 20k hands per seed, CFR+ reference at 2,000 iterations.

| game | agent | opponent | chips/hand | exact |
|---|---|---|---|---|
| Kuhn | NFSP | CFR+ | -0.047 ± 0.016 | -0.050 |
| Kuhn | Deep CFR | CFR+ | +0.000 ± 0.008 | -0.004 |
| Kuhn | NFSP | Deep CFR | -0.043 ± 0.015 | -0.044 |
| Kuhn | NFSP / Deep CFR / CFR+ | random | +0.212 / +0.151 / +0.149 | +0.212 / +0.150 / +0.148 |
| Leduc | NFSP | CFR+ | -0.293 ± 0.038 | -0.299 |
| Leduc | Deep CFR | CFR+ | -0.053 ± 0.030 | -0.046 |
| Leduc | NFSP | Deep CFR | -0.282 ± 0.022 | -0.285 |
| Leduc | NFSP / Deep CFR / CFR+ | random | +0.838 / +0.691 / +0.708 | +0.850 / +0.698 / +0.707 |

Full tables: `results/headtohead/{kuhn_poker,leduc_poker}.md`. The ordering matches
exploitability: CFR+ is the strongest, Deep CFR is close behind it, NFSP is clearly weaker.
`LayerNorm` cut Deep CFR's Leduc exploitability from 0.28 to 0.17 but barely changed its
result against CFR+ (exact -0.057 before, -0.046 after): exploitability measures the worst
case, not play against one strong opponent.
NFSP wins the most against random, which fits a policy that is further from equilibrium:
it gives up some safety and exploits weak opponents more.

### 3.4 Ablations

Kuhn, 3 seeds per setting, one factor at a time around the main configuration; tables in
`results/figures/ablation_{nfsp,deep_cfr}_kuhn_poker.md` and curves in the matching `.png`
files. The default setting of each factor reproduces the main runs exactly for the same
seeds, so runs are deterministic.

**NFSP (1M episodes).**
- Every setting reaches a best checkpoint of about 0.12 to 0.16 and then rises, so the late
  rise is robust to everything varied here.
- Updating the networks less often is the only change that clearly reduces the rise:
  every 256 steps ends at 0.145 against 0.208 at the default of 64 (every 16 steps: 0.205).
- Anticipatory parameter: final 0.194 (0.05), 0.208 (0.1), 0.232 (0.25), 0.229 (0.5), while
  the best checkpoint goes the other way (0.148, 0.132, 0.123, 0.128). Differences are within
  about one standard deviation (0.016 to 0.038).
- Network size (16, 64, 256 hidden units) and the replay capacity (10k to 200k) make little
  difference. The reservoir levels 200k and 2M give identical runs because the reservoir
  never fills on Kuhn (about 115k best-response samples), so only the 20k level is informative.

**Deep CFR (300 iterations, run without `LayerNorm`).**
- Training steps per iteration matter most: 50 steps gives 0.123, 200 gives 0.032, 800 gives
  0.016, but 800 costs about four times the training time of 200.
- A 16x16 advantage network is capacity limited (0.091); 64x64 and 256x256 reach 0.032 and 0.022.
- Traversals per iteration (25, 100, 400) are within seed noise (0.019, 0.032, 0.018).
- Advantage buffer 100k and 1M are identical runs (about 43k samples are ever stored); only
  the 10k level differs (0.028).

**Leduc (reduced set, 3 seeds).** NFSP at 1M episodes and Deep CFR at 300 iterations; the
default setting again reproduces the main-run seeds exactly (NFSP 1.367, and Deep CFR 0.276
for the first main runs, since these Deep CFR ablations were run without `LayerNorm`).
- NFSP anticipatory parameter 0.05 / 0.1 / 0.25 / 0.5: final 1.40 / 1.37 / 1.32 / 1.34, all
  within the seed spread (0.02 to 0.13), so no effect can be claimed.
- NFSP update frequency: every 256 steps ends at 1.99 against 1.37 at every 64 steps. This is
  the opposite of Kuhn, where updating less often helped. On Leduc NFSP is still improving
  at 1M episodes, so more updates are what it needs; on Kuhn it is past its best point.
- Deep CFR advantage training steps 100 / 200 / 400: final 1.08 / 0.49 / 0.28. This is by far the
  largest effect, and it has not flattened, so the default of 400 is probably not the best
  setting and Leduc Deep CFR is untuned.
- Deep CFR traversals 100 / 200 / 300: 0.29 / 0.31 / 0.28, no effect, and training time barely
  changes (413 to 447 s) because fitting the networks dominates the cost.

Tables: `results/figures/ablation_{nfsp,deep_cfr}_leduc_poker.md` and matching figures.

## 4. Discussion

**Hypotheses.** (1) CFR+ converges faster than vanilla CFR per iteration: supported on both
games. (2) NFSP and Deep CFR approach the tabular solution but plateau at higher
exploitability: supported. Deep CFR ends about 2,000 times above CFR+ at its last
iteration, and NFSP ends 6 to 12 times above Deep CFR (0.214 against 0.018 on Kuhn, 1.09
against 0.17 on Leduc). The MCCFR hypotheses belong to the CFR half of the report.

**NFSP against Deep CFR.** Deep CFR is better on every measure here: lower exploitability,
less wall-clock to get there, and a head-to-head result close to equilibrium play. Part of
the gap may be access, which we did not isolate: Deep CFR clones game states and expands
every action at its own decision points (external sampling), while NFSP only learns from
complete sampled hands.

**The late rise of NFSP on Kuhn.** Our implementation and OpenSpiel's both show it, with
different step schedules, and it appears in every ablation. Only updating less often
reduced it. A plausible explanation is that the best-response or average-policy network
overfits late in training, but we ran 3 seeds and did not test it directly, so this is a
hypothesis. For the same reason a final-checkpoint comparison understates NFSP on Kuhn
(0.214 against a best of 0.130); we report both.

**Limitations.**
- The Leduc settings were not tuned, and Leduc NFSP is still improving at 3M episodes, so its
  Leduc numbers should be read as untuned and possibly undertrained.
- The Deep CFR ablations were run before `LayerNorm` was turned on. Their trends (training
  steps matter most) are what led to the fix, but their absolute values are for the older
  version.
- The Leduc ablations are a reduced set (two factors per method, NFSP at 1M episodes);
  network and buffer sizes were ablated on Kuhn only.
- Main runs use 5 seeds and ablations 3, so differences below about one standard deviation
  should not be read as effects. Two ablation levels per method are identical runs on Kuhn
  because the buffers never fill.
- Wall-clock comes from runs that shared the machine, and the C++ reference is not comparable
  in time. OpenSpiel's NFSP uses different step counters than ours (section 2.3).
- Hyperparameters were checked only for NFSP's optimizer on separate tuning seeds
  (`results/tuning/`); nothing was tuned on the evaluation seeds.

## 5. Reproducing

```bash
python -m nfsp_deepcfr.experiments.run_nfsp     --config nfsp_deepcfr/configs/nfsp_kuhn.yaml
python -m nfsp_deepcfr.experiments.run_deep_cfr --config nfsp_deepcfr/configs/deep_cfr_kuhn.yaml
python -m nfsp_deepcfr.experiments.run_reference
python -m nfsp_deepcfr.experiments.run_os_nfsp     --config nfsp_deepcfr/configs/nfsp_kuhn.yaml      # verification only
python -m nfsp_deepcfr.experiments.run_os_deep_cfr --config nfsp_deepcfr/configs/deep_cfr_kuhn.yaml  # verification only
python -m nfsp_deepcfr.experiments.run_ablations --algo nfsp
python -m nfsp_deepcfr.experiments.run_headtohead --game kuhn_poker
python -m nfsp_deepcfr.experiments.make_figures results/reference results/main --name main
python -m nfsp_deepcfr.experiments.make_ablation_figures --algo nfsp --game kuhn_poker
python -m nfsp_deepcfr.experiments.summarize_results results/reference results/main results/verification
```

Leduc uses the `*_leduc.yaml` configs; its ablations pass `--config`, `--grid` and
`--set episodes=1000000` (see the docstring of `run_ablations.py`). Every run writes its
seed, config and the commit it started from to `meta.json`; history was rewritten once
before publishing, so `results/commit_map.csv` maps recorded hashes to published commits.
