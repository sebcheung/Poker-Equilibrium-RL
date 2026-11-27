# CFR family: main runs

Exploitability cells are the geometric mean over seeds, with the standard deviation of log10 over seeds in brackets. Matched costs are chosen so that every run reaches them. A dash in the last tables means the curve never got down to that target.

## kuhn_poker

| method | seeds | iterations | train (s) | ms / iter | nodes / iter | final |
|---|---|---|---|---|---|---|
| CFR (ours) | 1 | 1,500,000 | 247 | 0.164 | 49.2 | 0.000176 |
| CFR+ (ours) | 1 | 900,000 | 248 | 0.276 | 108 | 5.68e-07 |
| ES-MCCFR (ours) | 5 | 6,500,000 | 242 | 0.0372 | 14.6 | 0.000325 (0.18) |
| OS-MCCFR (ours) | 5 | 8,500,000 | 246 | 0.029 | 10.6 | 0.000945 (0.10) |

Exploitability at matched wall-clock seconds:

| method | 1 s | 10 s | 100 s | 235 s |
|---|---|---|---|---|
| CFR (ours) | 0.00285 | 0.000928 | 0.000291 | 0.000181 |
| CFR+ (ours) | 2.4e-05 | 6.65e-06 | 7.68e-07 | 5.68e-07 |
| ES-MCCFR (ours) | 0.00416 (0.11) | 0.0017 (0.21) | 0.000437 (0.25) | 0.000323 (0.19) |
| OS-MCCFR (ours) | 0.0121 (0.16) | 0.00323 (0.21) | 0.00128 (0.16) | 0.000942 (0.09) |

Exploitability at matched nodes touched:

| method | 1e+05 nodes | 1e+06 nodes | 1e+07 nodes | 7.38e+07 nodes |
|---|---|---|---|---|
| CFR (ours) | 0.00521 | 0.00161 | 0.000507 | 0.000176 |
| CFR+ (ours) | 0.000163 | 2.51e-05 | 2.46e-06 | 5.65e-07 |
| ES-MCCFR (ours) | 0.00878 (0.15) | 0.00302 (0.07) | 0.000777 (0.15) | 0.000321 (0.25) |
| OS-MCCFR (ours) | 0.0247 (0.13) | 0.00737 (0.11) | 0.00214 (0.14) | 0.000935 (0.09) |

Iterations to reach a target (geometric-mean curve over seeds):

| method | 0.1 | 0.01 | 0.001 |
|---|---|---|---|
| CFR (ours) | 9 | 539 | 52,353 |
| CFR+ (ours) | 4 | 18 | 67 |
| ES-MCCFR (ours) | 73 | 4,250 | 497,156 |
| OS-MCCFR (ours) | 469 | 67,010 | 4,852,309 |

Wall-clock seconds to reach a target (geometric-mean curve over seeds):

| method | 0.1 | 0.01 | 0.001 |
|---|---|---|---|
| CFR (ours) | 0.00181 | 0.0903 | 8.74 |
| CFR+ (ours) | 0.0015 | 0.00526 | 0.0358 |
| ES-MCCFR (ours) | 0.00317 | 0.159 | 18.8 |
| OS-MCCFR (ours) | 0.0138 | 1.97 | 141 |

Nodes touched to reach a target (geometric-mean curve over seeds):

| method | 0.1 | 0.01 | 0.001 |
|---|---|---|---|
| CFR (ours) | 476 | 2.69e+04 | 2.6e+06 |
| CFR+ (ours) | 454 | 1.94e+03 | 1.41e+04 |
| ES-MCCFR (ours) | 1.08e+03 | 6.29e+04 | 7.38e+06 |
| OS-MCCFR (ours) | 4.97e+03 | 7.23e+05 | 5.24e+07 |

## leduc_poker

| method | seeds | iterations | train (s) | ms / iter | nodes / iter | final |
|---|---|---|---|---|---|---|
| CFR (ours) | 1 | 80,000 | 1591 | 19.9 | 4.98e+03 | 0.00302 |
| CFR+ (ours) | 1 | 32,000 | 1472 | 46 | 1.64e+04 | 1.74e-06 |
| ES-MCCFR (ours) | 5 | 11,000,000 | 1539 | 0.14 | 44.8 | 0.00638 (0.04) |
| OS-MCCFR (ours) | 5 | 28,000,000 | 1468 | 0.0524 | 15.5 | 0.0561 (0.11) |

Exploitability at matched wall-clock seconds:

| method | 10 s | 100 s | 1e+03 s | 1.44e+03 s |
|---|---|---|---|---|
| CFR (ours) | 0.0582 | 0.015 | 0.00418 | 0.00324 |
| CFR+ (ours) | 0.0043 | 7.53e-05 | 3.51e-06 | 1.82e-06 |
| ES-MCCFR (ours) | 0.0862 (0.04) | 0.0275 (0.01) | 0.0081 (0.03) | 0.00664 (0.04) |
| OS-MCCFR (ours) | 0.404 (0.05) | 0.142 (0.11) | 0.0609 (0.05) | 0.0565 (0.11) |

Exploitability at matched nodes touched:

| method | 1e+06 nodes | 1e+07 nodes | 1e+08 nodes | 3.99e+08 nodes |
|---|---|---|---|---|
| CFR (ours) | 0.106 | 0.0246 | 0.00688 | 0.00302 |
| CFR+ (ours) | 0.0249 | 0.000621 | 1.36e-05 | 2.86e-06 |
| ES-MCCFR (ours) | 0.177 (0.02) | 0.0451 (0.02) | 0.015 (0.01) | 0.00718 (0.03) |
| OS-MCCFR (ours) | 0.631 (0.02) | 0.219 (0.06) | 0.0914 (0.10) | 0.0571 (0.10) |

Iterations to reach a target (geometric-mean curve over seeds):

| method | 0.1 | 0.01 | 0.001 |
|---|---|---|---|
| CFR (ours) | 216 | 10,960 | - |
| CFR+ (ours) | 27 | 127 | 463 |
| ES-MCCFR (ours) | 54,816 | 4,336,051 | - |
| OS-MCCFR (ours) | 5,242,022 | - | - |

Wall-clock seconds to reach a target (geometric-mean curve over seeds):

| method | 0.1 | 0.01 | 0.001 |
|---|---|---|---|
| CFR (ours) | 4.24 | 212 | - |
| CFR+ (ours) | 1.22 | 5.81 | 21.4 |
| ES-MCCFR (ours) | 7.87 | 615 | - |
| OS-MCCFR (ours) | 286 | - | - |

Nodes touched to reach a target (geometric-mean curve over seeds):

| method | 0.1 | 0.01 | 0.001 |
|---|---|---|---|
| CFR (ours) | 1.08e+06 | 5.38e+07 | - |
| CFR+ (ours) | 4.32e+05 | 2.06e+06 | 7.57e+06 |
| ES-MCCFR (ours) | 2.5e+06 | 1.97e+08 | - |
| OS-MCCFR (ours) | 8.26e+07 | - | - |
