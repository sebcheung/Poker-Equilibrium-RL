# cfr/ (Jonathan)

Vanilla CFR, CFR+, external-sampling and outcome-sampling MCCFR.

To plug into the shared evaluation:

- Expose a policy with `action_probabilities(state) -> {action: prob}`, or hand a
  `{info_state_string: {action: prob}}` table to `eval.policy.TabularPolicyAdapter`.
- Log with `eval.logger.RunLogger` (or write the same CSV columns:
  `method,game,seed,iteration,wallclock_s,exploitability,config_hash`) into
  `results/<experiment>/<method>/<game>/seed<k>/`.
- Exploitability is NashConv / 2 (`eval.exploitability.exploitability`).

Nothing outside `cfr/` imports this package.
