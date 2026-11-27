# CFR family: ablations

## CFR+ taken apart: kuhn_poker

Average policy at 1.13e+08 nodes (the most every setting reached), and the current policy at the end of each run:

| RM, updates, averaging | iterations | average policy | current policy |
|---|---|---|---|
| RM+, alt, linear (CFR+) | 1,100,000 | 4.16e-07 | 0.00267 |
| RM, alt, linear | 1,100,000 | 1.16e-06 | 0.00862 |
| RM+, alt, uniform | 1,100,000 | 1.39e-06 | 0.00267 |
| RM, alt, uniform | 1,100,000 | 2.95e-06 | 0.00862 |
| RM+, sim, linear | 2,100,000 | 6.06e-05 | 0.0921 |
| RM+, sim, uniform | 2,100,000 | 8.28e-05 | 0.0921 |
| RM, sim, uniform (CFR) | 2,300,000 | 0.000144 | 0.245 |
| RM, sim, linear | 2,300,000 | 0.000388 | 0.245 |

Effect of each switch: the geometric mean, over the settings of the other two, of the average policy's exploitability with the switch on divided by off (below 1 means it helps), then that ratio at each setting of the other two, since a switch can help in one and hurt in another:

- RM+: 0.351; alt linear 0.36; alt uniform 0.47; sim linear 0.16; sim uniform 0.57
- alternating: 0.00917; RM linear 0.003; RM uniform 0.02; RM+ linear 0.0069; RM+ uniform 0.017
- linear averaging: 0.693; RM alt 0.39; RM sim 2.7; RM+ alt 0.3; RM+ sim 0.73

## OS-MCCFR exploration: kuhn_poker

Final exploitability, and at 8.95e+07 nodes (the most every run reached); geometric mean over seeds, with the standard deviation of log10 in brackets:

| epsilon | seeds | iterations | nodes / iter | final | at matched nodes |
|---|---|---|---|---|---|
| 0.1 | 3 | 8,500,000 | 10.7 | 0.00111 (0.09) | 0.00113 (0.09) |
| 0.3 | 3 | 8,500,000 | 10.7 | 0.000909 (0.28) | 0.000915 (0.27) |
| 0.6 | 3 | 8,500,000 | 10.6 | 0.00105 (0.08) | 0.00105 (0.08) |
| 0.9 | 3 | 8,500,000 | 10.5 | 0.00113 (0.22) | 0.00113 (0.22) |

Reproducibility: against the main OS-MCCFR runs with the same seeds (3 seeds, 117 checkpoints), epsilon 0.6 runs are identical.

## CFR+ taken apart: leduc_poker

Average policy at 6.08e+08 nodes (the most every setting reached), and the current policy at the end of each run:

| RM, updates, averaging | iterations | average policy | current policy |
|---|---|---|---|
| RM+, alt, linear (CFR+) | 37,000 | 1.42e-06 | 0.00107 |
| RM+, alt, uniform | 37,000 | 0.000189 | 0.00107 |
| RM+, sim, linear | 77,000 | 0.000264 | 0.0697 |
| RM+, sim, uniform | 77,000 | 0.000642 | 0.0697 |
| RM, alt, uniform | 50,000 | 0.000717 | 0.487 |
| RM, sim, uniform (CFR) | 130,000 | 0.00264 | 1.16 |
| RM, alt, linear | 50,000 | 0.00981 | 0.487 |
| RM, sim, linear | 130,000 | 0.0202 | 1.16 |

Effect of each switch: the geometric mean, over the settings of the other two, of the average policy's exploitability with the switch on divided by off (below 1 means it helps), then that ratio at each setting of the other two, since a switch can help in one and hurt in another:

- RM+: 0.0187; alt linear 0.00014; alt uniform 0.26; sim linear 0.013; sim uniform 0.24
- alternating: 0.12; RM linear 0.49; RM uniform 0.27; RM+ linear 0.0054; RM+ uniform 0.29
- linear averaging: 0.754; RM alt 14; RM sim 7.7; RM+ alt 0.0075; RM+ sim 0.41

## OS-MCCFR exploration: leduc_poker

Final exploitability, and at 4.26e+08 nodes (the most every run reached); geometric mean over seeds, with the standard deviation of log10 in brackets:

| epsilon | seeds | iterations | nodes / iter | final | at matched nodes |
|---|---|---|---|---|---|
| 0.1 | 3 | 28,000,000 | 15.2 | 0.12 (0.05) | 0.12 (0.05) |
| 0.3 | 3 | 28,000,000 | 15.4 | 0.0685 (0.08) | 0.0689 (0.08) |
| 0.6 | 3 | 28,000,000 | 15.5 | 0.055 (0.01) | 0.0553 (0.01) |
| 0.9 | 3 | 28,000,000 | 15.6 | 0.0641 (0.11) | 0.0638 (0.10) |

Reproducibility: against the main OS-MCCFR runs with the same seeds (3 seeds, 117 checkpoints), epsilon 0.6 runs are identical.
